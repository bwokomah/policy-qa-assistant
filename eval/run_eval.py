"""Run the 15 test questions against a running service and write results.csv.

Usage (service must be running):
    python eval/run_eval.py                      # writes results.csv
    python eval/run_eval.py --update-readme      # also fills the results section of README.md

Outcomes are judged automatically against eval/expected.json (an answer key written
from the policy documents): each key fact (a label plus regexes in expected.json) must appear in the answer and the expected
sections must be cited. REVIEW results.csv by hand before submitting - the outcome
column is meant to be your own judgement, and the notes column explains failures.
"""
import argparse
import csv
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK_START, MARK_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*#`_>-]", "", text)).strip()


def post_ask(url: str, question: str) -> tuple[int, dict, str]:
    req = urllib.request.Request(
        url.rstrip("/") + "/ask",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=65) as r:
            return r.status, json.loads(r.read()), r.headers.get("X-Retrieved-Sections", "")
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except Exception:
            body = {}
        return e.code, body, ""


def quotes_are_verbatim(citations: list[dict]) -> list[str]:
    bad = []
    for c in citations:
        path = ROOT / "policies" / f"{c['doc_id']}.md"
        if not path.exists() or normalize(c["quote"]) not in normalize(path.read_text(encoding="utf-8")):
            bad.append(f"{c['doc_id']}#{c['section']}")
    return bad


def short(keys: str) -> str:
    return ", ".join(k.split("_")[0] + "#" + k.split("#")[1] for k in keys.split(",") if k)


def judge(exp: dict, resp: dict, retrieved: str) -> tuple[str, str]:
    answered = bool(resp.get("answered"))
    if not exp["answerable"]:
        if not answered:
            return "correct_refusal", ""
        return "missed_refusal", "Answered although the documents do not cover this question (hallucination risk)."
    wanted = exp["sections"]
    if not answered:
        got = {k for k in retrieved.split(",") if k}
        missing = [s for s in wanted if s not in got]
        why = (
            f"Retrieval missed {short(','.join(missing))}."
            if missing
            else f"Retrieved {short(','.join(wanted))} but the model still refused (over-cautious)."
        )
        return "wrong_refusal", f"Refused but the answer is in {short(','.join(wanted))}. {why}"
    text = resp.get("answer", "").lower()
    # each fact is [label, regex, regex...]; any regex matching the answer counts as present
    missing_facts = [g[0] for g in exp["facts"] if not any(re.search(p, text) for p in g[1:])]
    cited = {f"{c['doc_id']}#{c['section']}" for c in resp.get("citations", [])}
    missing_cites = [s for s in wanted if s not in cited]
    notes = []
    if missing_facts:
        notes.append("Answer is missing: " + "; ".join(missing_facts) + ".")
    if missing_cites:
        notes.append("Did not cite " + short(",".join(missing_cites)) + ".")
    if not missing_facts and not missing_cites:
        return "correct", ""
    outcome = "incorrect" if len(missing_facts) == len(exp["facts"]) else "partially_correct"
    return outcome, " ".join(notes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--questions", default=str(ROOT / "eval" / "test_questions.csv"))
    ap.add_argument("--expected", default=str(ROOT / "eval" / "expected.json"))
    ap.add_argument("--out", default=str(ROOT / "results.csv"))
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()

    expected = json.loads(Path(args.expected).read_text())
    with open(args.questions, encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))

    rows = []
    for q in questions:
        status, body, retrieved = post_ask(args.url, q["question"])
        if status != 200:
            rows.append({"id": q["id"], "question": q["question"], "answered": "", "answer": "",
                         "citations": "", "outcome": "incorrect",
                         "notes": f"HTTP {status}: {body.get('error', 'no error message')}"})
            print(f"Q{q['id']}: HTTP {status}")
            continue
        outcome, notes = judge(expected[q["id"]], body, retrieved)
        bad = quotes_are_verbatim(body.get("citations", []))
        if bad:
            notes = (notes + f" Quote not verbatim in: {', '.join(bad)}.").strip()
        cites = []
        for c in body.get("citations", []):
            ref = f"{c['doc_id']}#{c['section']}"
            if ref not in cites:
                cites.append(ref)
        rows.append({"id": q["id"], "question": q["question"], "answered": str(body["answered"]).lower(),
                     "answer": body["answer"], "citations": ";".join(cites), "outcome": outcome, "notes": notes})
        print(f"Q{q['id']}: {outcome}")

    fields = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    counts = {k: sum(r["outcome"] == k for r in rows) for k in
              ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"]}
    answerable = sum(expected[r["id"]]["answerable"] for r in rows)
    refusable = len(rows) - answerable
    failures = len(rows) - counts["correct"] - counts["correct_refusal"]
    try:  # record which models the local configuration points at
        sys.path.insert(0, str(ROOT))
        from app.config import load_settings
        cfg = load_settings()
        models = f"Run with LLM `{cfg.llm_model}`, embeddings `{cfg.embedding_model or 'none (BM25 only)'}`, top_k={cfg.top_k}.\n\n"
    except Exception:
        models = ""
    summary = models + (
        f"- Correct answers: **{counts['correct']} / {answerable}** answerable questions\n"
        f"- Correct refusals: **{counts['correct_refusal']} / {refusable}** unanswerable questions\n"
        f"- Failures: **{failures} / {len(rows)}** "
        f"(partially correct: {counts['partially_correct']}, incorrect: {counts['incorrect']}, "
        f"wrong refusals: {counts['wrong_refusal']}, missed refusals: {counts['missed_refusal']})\n"
    )
    failed = [r for r in rows if r["outcome"] not in ("correct", "correct_refusal")]
    if failed:
        summary += "\nWhere it failed:\n\n" + "\n".join(
            f"- Q{r['id']} ({r['outcome']}): {r['notes']}" for r in failed) + "\n"
    print("\n" + summary)
    print(f"Wrote {args.out}. Review the outcome and notes columns before submitting.")

    if args.update_readme:
        readme = ROOT / "README.md"
        text = readme.read_text(encoding="utf-8")
        if MARK_START in text and MARK_END in text:
            head, rest = text.split(MARK_START, 1)
            _, tail = rest.split(MARK_END, 1)
            readme.write_text(f"{head}{MARK_START}\n{summary}{MARK_END}{tail}", encoding="utf-8")
            print("README.md results section updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
