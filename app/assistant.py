"""The RAG pipeline: retrieve -> prompt the model -> validate -> build cited answer."""
import logging
import re
import time
from typing import Protocol

from .documents import Chunk, Unit
from .retrieval import Retriever

log = logging.getLogger("policy_qa.assistant")

REFUSAL_TEXT = "The policy documents do not contain information about this."

SYSTEM_PROMPT = """You are the Kestrel Nova Ltd policy assistant. You answer employee questions using ONLY the policy excerpts given in the user message. Every excerpt line has an id such as [R3].

Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge, guesses, or what is "typical" at other companies.
2. If the excerpts do not state the answer, set "answered" to false. A related topic is not an answer (for example, a rule about working in the office does not answer a question about pets). Never offer a partial guess.
3. If a question has several parts and only some are covered, answer the covered parts, say plainly which part the documents do not cover, and set "answered" to true.
4. When the question describes the employee's own situation (amounts, dates, durations), apply the rule to it explicitly and state the conclusion that applies to this employee. Compare their figures with each threshold and say which side they fall on. Do any arithmetic yourself and write the final amount in full, for example "you must repay NGN 150,000 (50% of NGN 300,000)". Do not only quote the rule or a percentage. If asked who must approve something, name the approvers that apply to the stated amount, not every tier.
5. Mention every condition or exception that changes the answer (for example a value above which something must be declared or approved).
6. If the answer needs more than one document, use all of them.
7. Keep the answer short and in plain language: at most 4 sentences. Do not mention excerpts or ids inside the answer text.
8. "evidence" lists the ids of the lines that directly support the answer. Every fact in your answer must be supported by at least one listed line. Do not list lines you did not rely on. When "answered" is false, "evidence" must be [].

Reply with one JSON object and nothing else:
{"answered": true or false, "answer": "<text>", "evidence": ["R1", "R4"]}"""


class LLM(Protocol):
    def chat_json(self, system: str, user: str) -> dict: ...


def build_context(chunks: list[Chunk]) -> tuple[str, dict[str, Unit]]:
    """Render retrieved sections as numbered, citable lines."""
    lines: list[str] = []
    refs: dict[str, Unit] = {}
    n = 0
    for chunk in chunks:
        lines.append(f"### {chunk.doc_title} ({chunk.doc_id}), section {chunk.section}: {chunk.heading}")
        for unit in chunk.units:
            n += 1
            refs[f"R{n}"] = unit
            lines.append(f"[R{n}] {unit.text}")
        lines.append("")
    return "\n".join(lines).strip(), refs


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return None


def _valid_evidence(raw, refs: dict[str, Unit]) -> list[Unit]:
    units: list[Unit] = []
    seen: set[str] = set()
    for item in raw if isinstance(raw, list) else []:
        m = re.search(r"R?\s*(\d+)", str(item), re.IGNORECASE)
        key = f"R{m.group(1)}" if m else ""
        if key in refs and key not in seen:
            seen.add(key)
            units.append(refs[key])
    return units


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM):
        self.retriever = retriever
        self.llm = llm

    def refusal(self, question: str) -> dict:
        return {"question": question, "answered": False, "answer": REFUSAL_TEXT, "citations": []}

    def ask(self, question: str) -> dict:
        return self.ask_with_trace(question)[0]

    def ask_with_trace(self, question: str) -> tuple[dict, list[str]]:
        """Return (response, keys of the retrieved sections) - the trace is for debugging only."""
        started = time.monotonic()
        chunks = self.retriever.search(question)
        trace = [c.key for c in chunks]
        if not chunks:  # nothing in the documents shares any topic with the question
            return self.refusal(question), trace
        context, refs = build_context(chunks)
        user = f"Policy excerpts:\n\n{context}\n\nQuestion: {question}"

        for attempt in range(2):
            data = self.llm.chat_json(SYSTEM_PROMPT, user)
            answered = _as_bool(data.get("answered"))
            answer = str(data.get("answer") or "").strip()
            if answered is False:
                return self.refusal(question), trace
            evidence = _valid_evidence(data.get("evidence"), refs)
            if answered and answer and evidence:
                return {
                    "question": question,
                    "answered": True,
                    "answer": answer,
                    "citations": [
                        {"doc_id": u.doc_id, "section": u.section, "quote": u.text} for u in evidence
                    ],
                }, trace
            # Malformed or uncited answer: ask once more, unless we are short on time.
            log.warning("Invalid model output on attempt %d: %r", attempt + 1, data)
            if time.monotonic() - started > 20:
                break
            user += (
                "\n\nYour previous reply was invalid. If the excerpts answer the question, "
                'set "answered" to true and list at least one valid id from the excerpts in '
                '"evidence"; otherwise set "answered" to false.'
            )
        # An answer without a valid citation is never returned; refusing is the safe outcome.
        return self.refusal(question), trace
