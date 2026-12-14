import csv
import json

from conftest import ROOT, normalize
from app.documents import load_chunks
from app.retrieval import Retriever

CHUNKS = load_chunks(ROOT / "policies")


def test_every_unit_is_verbatim_from_its_file():
    sources = {p.stem: normalize(p.read_text(encoding="utf-8")) for p in (ROOT / "policies").glob("*.md")}
    assert len(sources) == 10
    for chunk in CHUNKS:
        for unit in chunk.units:
            assert normalize(unit.text) in sources[unit.doc_id], unit


def test_section_numbers_match_headings():
    keys = {c.key for c in CHUNKS}
    assert "04_business_travel_policy#4" in keys
    assert "01_annual_leave_policy#6" in keys


def test_bm25_finds_the_needed_sections_for_every_answerable_question():
    retriever = Retriever(CHUNKS, top_k=10)
    expected = json.loads((ROOT / "eval" / "expected.json").read_text())
    for row in csv.DictReader(open(ROOT / "eval" / "test_questions.csv", encoding="utf-8")):
        found = {c.key for c in retriever.search(row["question"])}
        for needed in expected[row["id"]]["sections"]:
            assert needed in found, f"Q{row['id']}: {needed} not retrieved"


def test_retriever_survives_embedder_failure():
    class Broken:
        def embed(self, texts):
            raise RuntimeError("no network")

    retriever = Retriever(CHUNKS, embedder=Broken(), embedding_model="x")
    assert retriever.mode == "BM25 only"
    assert retriever.search("paternity leave")
