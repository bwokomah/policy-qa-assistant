from fastapi.testclient import TestClient

from conftest import ROOT, normalize
from app.assistant import REFUSAL_TEXT, Assistant
from app.config import load_settings
from app.documents import load_chunks
from app.main import create_app
from app.retrieval import Retriever

CHUNKS = load_chunks(ROOT / "policies")


class FakeLLM:
    """Returns scripted model replies; records the prompts it receives."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat_json(self, system, user):
        self.calls.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client_for(llm, **kw):
    assistant = Assistant(Retriever(CHUNKS, top_k=10), llm)
    return TestClient(create_app(assistant=assistant, settings=load_settings()), **kw)


def ref_for(llm_prompt: str, needle: str) -> str:
    for line in llm_prompt.splitlines():
        if line.startswith("[R") and needle in line:
            return line[1 : line.index("]")]
    raise AssertionError(f"{needle!r} not in prompt")


class Scripted(FakeLLM):
    """Answers by picking the retrieved line that contains `needle`."""

    def __init__(self, needle, answer):
        super().__init__()
        self.needle, self.answer = needle, answer

    def chat_json(self, system, user):
        self.calls.append(user)
        return {"answered": True, "answer": self.answer, "evidence": [ref_for(user, self.needle)]}


def test_health():
    r = client_for(FakeLLM()).get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_answered_response_matches_contract_and_quote_is_verbatim():
    llm = Scripted("Domestic hotels", "Yes. The domestic hotel limit is NGN 80,000 per night.")
    q = "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit?"
    r = client_for(llm).post("/ask", json={"question": q})
    body = r.json()
    assert r.status_code == 200
    assert list(body) == ["question", "answered", "answer", "citations"]
    assert body["question"] == q and body["answered"] is True
    cite = body["citations"][0]
    assert cite["doc_id"] == "04_business_travel_policy" and cite["section"] == "4"
    source = normalize((ROOT / "policies" / "04_business_travel_policy.md").read_text())
    assert normalize(cite["quote"]) in source


def test_refusal_has_fixed_text_and_no_citations():
    llm = FakeLLM({"answered": False, "answer": "I guess dogs are fine?", "evidence": ["R1"]})
    body = client_for(llm).post("/ask", json={"question": "Can I bring my dog to the office?"}).json()
    assert body == {
        "question": "Can I bring my dog to the office?",
        "answered": False,
        "answer": REFUSAL_TEXT,
        "citations": [],
    }


def test_answer_without_valid_citation_is_retried_then_refused():
    llm = FakeLLM(
        {"answered": True, "answer": "Ten days.", "evidence": ["R999"]},
        {"answered": True, "answer": "Ten days.", "evidence": []},
    )
    body = client_for(llm).post("/ask", json={"question": "How much paternity leave do I get?"}).json()
    assert len(llm.calls) == 2
    assert body["answered"] is False and body["citations"] == []


def test_retry_can_recover_a_valid_answer():
    class Recovering(FakeLLM):
        def chat_json(self, system, user):
            self.calls.append(user)
            if len(self.calls) == 1:  # first reply: answer with no evidence
                return {"answered": True, "answer": "10 working days.", "evidence": []}
            return {"answered": True, "answer": "10 working days.", "evidence": [ref_for(user, "Fathers and partners")]}

    llm = Recovering()
    body = client_for(llm).post("/ask", json={"question": "How much paternity leave do I get?"}).json()
    assert len(llm.calls) == 2
    assert body["answered"] is True and body["citations"][0]["doc_id"] == "08_parental_leave_policy"


def test_validation_errors_return_422_with_error_field():
    c = client_for(FakeLLM())
    for payload in [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": 5}]:
        r = c.post("/ask", json=payload)
        assert r.status_code == 422, payload
        assert set(r.json()) == {"error"}
    assert c.post("/ask", content="not json", headers={"content-type": "application/json"}).status_code == 422


def test_max_length_question_is_accepted():
    llm = FakeLLM({"answered": False, "answer": "", "evidence": []})
    assert client_for(llm).post("/ask", json={"question": "leave " * 166 + "ab"}).status_code == 200


def test_provider_failure_returns_500_not_a_refusal():
    c = client_for(FakeLLM(RuntimeError("provider down")))
    r = c.post("/ask", json={"question": "How much paternity leave do I get?"})
    assert r.status_code == 500 and set(r.json()) == {"error"}


def test_unknown_route_returns_json_error():
    r = client_for(FakeLLM()).get("/nope")
    assert r.status_code == 404 and "error" in r.json()
