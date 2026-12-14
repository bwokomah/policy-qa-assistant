"""Hybrid retrieval: BM25 (lexical) + embeddings (semantic), fused with RRF.

Dense retrieval is optional. If no embedding model is configured, or the
embedding call fails, the retriever silently falls back to BM25 only.
"""
import hashlib
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

from .documents import Chunk

log = logging.getLogger("policy_qa.retrieval")

STOPWORDS = set(
    """a an and are as at be but by can could do does for from get got had has have how i if in into is it its
    me my of on or our should so than that the their them then there these they this to was we were what when
    where which who whom why will with would you your am been being did off out over per any much many""".split()
)


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())  # 70,000 -> 70000
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text):
        if word in STOPWORDS:
            continue
        for _ in range(2):  # two passes: approvals -> approval -> approv
            for suffix in ("ing", "ed", "es", "al", "s"):
                if word.endswith(suffix) and len(word) - len(suffix) >= (4 if suffix == "al" else 3):
                    word = word[: -len(suffix)]
                    break
        if word.endswith("e") and len(word) > 3:
            word = word[:-1]  # leave / leaves -> leav
        tokens.append(word)
    return tokens


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in documents]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg_len = sum(self.len) / max(len(self.len), 1)
        df: Counter = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for counts, length in zip(self.tf, self.len):
            s = 0.0
            for t in terms:
                f = counts.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf[t] * f * (self.k1 + 1) / denom
            out.append(s)
        return out


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        embedding_model: str = "",
        cache_dir: Path | None = None,
        top_k: int = 10,
    ):
        self.chunks = chunks
        self.top_k = top_k
        self.bm25 = BM25([c.search_text for c in chunks])
        self.embedder = None
        self.vectors: list[list[float]] = []
        if embedder is not None:
            try:
                self.vectors = self._chunk_vectors(embedder, embedding_model, cache_dir)
                self.embedder = embedder
            except Exception as exc:  # no key, no network, provider without embeddings...
                log.warning("Dense retrieval disabled (%s). Using BM25 only.", exc)

    @property
    def mode(self) -> str:
        return "hybrid (BM25 + embeddings)" if self.embedder else "BM25 only"

    def _chunk_vectors(self, embedder: Embedder, model: str, cache_dir: Path | None):
        texts = [c.search_text for c in self.chunks]
        digest = hashlib.sha256(("\n".join([model] + texts)).encode()).hexdigest()[:16]
        cache_file = cache_dir / f"embeddings-{digest}.json" if cache_dir else None
        if cache_file and cache_file.exists():
            return json.loads(cache_file.read_text())
        vectors = embedder.embed(texts)
        if cache_file:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(vectors))
        return vectors

    def search(self, query: str) -> list[Chunk]:
        lexical = self.bm25.scores(query)
        fused: dict[int, float] = {}
        for rank, i in enumerate(_rank(lexical)):
            if lexical[i] > 0:  # ignore sections that share no word with the question
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        if self.embedder:
            try:
                q = self.embedder.embed([query])[0]
                dense = [_cosine(q, v) for v in self.vectors]
                for rank, i in enumerate(_rank(dense)):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
            except Exception as exc:
                log.warning("Query embedding failed (%s); using BM25 only for this request.", exc)
        best = sorted(fused, key=fused.get, reverse=True)[: self.top_k]
        return [self.chunks[i] for i in best]
