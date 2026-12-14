# Company Policy Q&A Assistant (RAG with citations)

**Live demo:** https://policy-qa-assistant.onrender.com/ (free hosting: the first request after a pause can take up to a minute)

A small retrieval-augmented assistant that answers employee questions **only** from the ten
(fictional) Kestrel Nova Ltd policy documents in `policies/`. Every answer cites the document
section and quotes the supporting text word for word. If the documents do not contain the
answer, it says so instead of guessing.

- `POST /ask` and `GET /health` follow `API_CONTRACT.md` exactly.
- Works with any OpenAI-compatible provider (OpenAI, Groq, Gemini, Ollama, ...).
- Includes a small web page at `/` that uses the same endpoint, so it can be hosted and demoed.

Write-up: see [WRITEUP.md](WRITEUP.md)

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your API key in .env
python -m app                                          # serves on http://localhost:8000
```

Try it:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How much paternity leave do I get?"}'
```

Open http://localhost:8000 for the web page.

## Screenshots

An answered question, with the supporting quote and its source:

![Answered question with citation](docs/web-answered.png)

A question the policies do not cover is refused instead of guessed:

![Refusal when the policies do not cover the question](docs/web-refusal.png)

### Configuration (environment variables or `.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | none (required) | API key for the model provider. Read from the environment only, never committed. |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model name. Change it if your provider no longer offers this one. |
| `LLM_BASE_URL` | OpenAI | Set for any other OpenAI-compatible provider (see `.env.example`). |
| `EMBEDDING_MODEL` | `text-embedding-3-small` (OpenAI only) | Empty = BM25-only retrieval. Off by default when `LLM_BASE_URL` is set. |
| `PORT` | `8000` | Port the service listens on. |
| `TOP_K` | `10` | Sections retrieved per question. |
| `RATE_LIMIT_PER_MINUTE` | `0` (off) | Per-IP limit on `/ask`; set it on any public deployment to protect your API budget. |

## Models used

- **Chat model:** configurable; default `gpt-4o-mini` at temperature 0, JSON output mode.
- **Embedding model:** `text-embedding-3-small` (when using OpenAI). With other providers the
  service falls back to BM25-only retrieval unless you configure an embedding model.
- The exact models used for the reported evaluation run are written into the results section below by the eval script.

## How it works

```
question -> retrieve top sections (BM25 + embeddings, fused) -> prompt model with numbered lines
         -> model returns {answered, answer, evidence ids} -> server validates ids
         -> server builds citations by copying the cited lines from the source -> response
```

## Design choices and reasons

**How documents are split.** One chunk per top-level section (`## 4. Accommodation`). In these
policies a section is one self-contained rule set (about 30-80 words), so a section is big enough
to carry its conditions and exceptions, and small enough to retrieve precisely. It is also the unit
the API contract cites (`section: "4"`). The document title and section heading are added to the
text that is indexed, because questions often use the topic words ("hotel", "sick leave") that appear
there. Inside a section, each bullet or sentence becomes a separate numbered *line*, the smallest
thing that can be cited.

**Embedding model and retrieval.** Retrieval is hybrid: BM25 keyword search (with light stemming,
so *approve* matches *approval*) plus cosine similarity on `text-embedding-3-small` embeddings,
merged with reciprocal rank fusion. Keywords are good at exact terms and numbers; embeddings catch
paraphrases ("lost laptop" vs "Loss or theft"). Chunk embeddings are computed once and cached in
`.cache/`. If embeddings are unavailable, the service logs a warning and continues with BM25 only,
so retrieval never makes a request fail.

**How many chunks are retrieved: 10 sections.** Two of the test questions need facts from two
different documents (hotel limit + expense approval; course repayment + leave payout), so a top-3
cut-off would be risky. In my BM25-only check on the 15 questions, every needed section was found,
but the lowest-ranked one (the expense approvals section for Q11) came in 8th. Ten leaves margin.
The whole corpus is only 48 sections, so this is cheap; on a much larger corpus I would retrieve
fewer and add a re-ranking step.

**How refusal works.** There is deliberately no similarity-score threshold. In this corpus,
off-topic questions still match something (for example "Can I bring my dog to the *office*?"
retrieves the hybrid-work policy because of the word "office"), so a score cut-off cannot reliably
separate "related" from "answers the question". Instead, three layers:
1. If nothing retrieved shares any word with the question and there are no embeddings, the model is not called and the service refuses.
2. The prompt tells the model to answer only from the supplied lines, that a related topic is not an answer, and to return `answered: false` otherwise.
3. Server-side validation: an `answered: true` reply must cite at least one valid line id. If it does not, it is retried once, and if still invalid it becomes a refusal. An uncited answer is never returned.

A refusal always returns the same fixed sentence and `citations: []`, so the model's wording cannot
leak a guess. Provider failures return HTTP 500, never a refusal.

**How citations are guaranteed to be word for word.** The model never writes quotes. It picks line
ids (`R3`, `R7`) and the server copies the text of those lines from the source file. The tests check
that every line is a verbatim substring of its file (ignoring Markdown symbols and extra spaces,
like the grader).

## API

Exactly as in `API_CONTRACT.md`: `GET /health`, `POST /ask` with `{"question": "..."}` (1-1000
characters), `422` with `{"error": ...}` for invalid input, `500` with `{"error": ...}` for
internal or provider failures. Each response also carries an `X-Retrieved-Sections` header listing
the retrieved sections; this is only a debugging aid and the evaluation script uses it to explain failures.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
pytest -q                                   # 13 offline tests (fake model, no API key needed)

python -m app &                             # start the service (or use another terminal)
python eval/run_eval.py --update-readme     # runs the 15 questions, writes results.csv and the section below
```

`eval/test_questions.csv` is the provided question file (replace it with the official copy if they
differ; in the copy I was given, question 12 was cut off at "...what happens to my unused", so I
completed it as "...unused leave?"). `eval/expected.json` is an answer key written from the policy
documents (key facts and the sections that must be cited; 12 questions are answerable, 3 are not).
The script judges each outcome automatically and writes the reason into the `notes` column for every
failure. Treat that as a first pass and review `results.csv` by hand before submitting.

## Results

<!-- RESULTS:START -->
Run with LLM `gemini-3.5-flash-lite`, embeddings `none (BM25 only)`, top_k=10. Every answer in `results.csv` was reviewed by hand against the policy text.

- Correct answers: **12 / 12** answerable questions
- Correct refusals: **3 / 3** unanswerable questions
- Failures: **0 / 15**

How we got here (reported honestly):

- **First run: 11 correct, 3 correct refusals, 1 failure flagged by the script.** Q12 (certification repayment plus leave payout) cited the right sections and stated the right rule ("repay 50%") but never gave the amount owed. On manual review Q11 (hotel limit plus claim approval) was also only partially correct: it listed the approval thresholds without saying which one applies to an NGN 70,000 claim, and the automatic check had passed it.
- **Fix:** one change to rule 4 of the system prompt in `app/assistant.py`, telling the model to apply the rule to the person's own figures, do the arithmetic and state the final amount or approvers. Nothing else changed.
- **Second run: all 15 correct.** Q11 now concludes that line manager and Finance approval are needed, and Q12 states NGN 150,000.

Limitations of this result:

- The prompt change was made after seeing failures on these same 15 questions, so 15/15 is not an unbiased estimate of accuracy on new questions. Treat it as evidence that the pipeline works, not as a guarantee.
- Fifteen questions is a small sample, and model replies can vary slightly between runs.
- This run used keyword (BM25) retrieval only, because the Gemini endpoint was configured without an embedding model, so the hybrid retrieval described above was not exercised. Every needed section was retrieved and cited.
<!-- RESULTS:END -->

## Hosting the web page for free

The service is a normal web app (it needs a server-side API key, so GitHub Pages alone will not work).
Any host that runs Python or Docker works. For example on Render: create a *Web Service* from this
repository, build command `pip install -r requirements.txt`, start command
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, and add `LLM_API_KEY` (plus `LLM_MODEL` and
`RATE_LIMIT_PER_MINUTE=10`) as environment variables in the host's dashboard. Free instances may
sleep when idle, so the first request after a pause can be slow. A `Dockerfile` is included for hosts that prefer containers.

## Known limitations

- The index is built in memory at startup from `policies/`; adding a document means restarting.
- The parser expects the policy format used here (`## N. Heading` sections).
- Questions that need reasoning beyond the text (for example combining several rules and doing arithmetic) depend on the chat model; smaller free models are more likely to miss a condition.
- The service is not hardened against deliberate prompt injection in the question text (citations are still validated server-side, so quotes can only come from the policy files).
- The automatic judge in `eval/run_eval.py` checks key facts and cited sections with simple patterns, so a correct answer worded unusually can be marked down, and a subtly wrong one can pass. Hence the manual review.

## Project layout

```
app/            service code (main.py API, assistant.py pipeline, retrieval.py, documents.py, llm.py, static/index.html)
policies/       the ten policy documents
eval/           test questions, answer key, run_eval.py
tests/          offline tests
.env.example    configuration template (no secrets)
```
