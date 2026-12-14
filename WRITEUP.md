# Write-up: Company Policy Q&A Assistant

Live demo: https://policy-qa-assistant.onrender.com/ · Code and full results: see `README.md` and `results.csv`

## What I built

A retrieval-augmented assistant that answers questions only from the ten Kestrel Nova policy documents. `POST /ask` retrieves the most relevant policy sections, asks the model to answer from them, and returns the answer with citations. The model never writes quotes. It picks numbered lines, and the server copies those lines from the source files, so every quote is word for word. If the documents don't contain the answer, the service returns a fixed refusal with no citations. If the model gives an answer with no valid citation, it is retried once and then refused, so an uncited answer is never returned.

## Results

On the 15 test questions, the final run answered **12 of 12** answerable questions correctly and refused **3 of 3** unanswerable ones (pension, dog, stock options). That run used `gemini-3.5-flash-lite` with keyword (BM25) retrieval and 10 sections per question. I reviewed every answer by hand against the policy text.

## Where it failed

The first run was not 15/15, and I think the failures are the most useful part of this report.

- **Q12 (certification repayment plus unused leave).** The assistant found and cited both documents and stated the right rule, "repay 50%", but never gave the amount owed. The question asked what I owe, and the expected answer is NGN 150,000 (50% of NGN 300,000). My evaluation script caught this.
- **Q11 (hotel limit plus claim approval).** The hotel half was right. For approval, the answer listed both thresholds (up to NGN 50,000: line manager; above: line manager and Finance) but did not say which one applies to an NGN 70,000 claim. My script marked this correct because the right words appeared in the answer, and I only caught it on manual review.

Both failures were in answer wording, not retrieval. The right sections were retrieved and cited each time.

## The fix

I changed one rule in the system prompt: when the question describes the person's own figures, the model must apply the rule to them, do the arithmetic, and state the final amount or the approvers that apply. After that change, Q11 concludes that line manager and Finance approval are needed, and Q12 states NGN 150,000. Nothing else was changed.

Two earlier problems are also worth noting:
- While testing retrieval offline, the question about who must "approve" a claim did not find the "Approvals" section, because my keyword matching treated "approve" and "approvals" as different words. I improved the word-stemming and increased the number of retrieved sections to 10. The needed section was still only 8th at that point, so I wanted the margin.
- Early in deployment, requests to a larger Gemini model timed out. Switching to a lighter Flash-Lite model fixed this, which showed me that model choice affects the contract's 60-second limit as much as the code does.

## What I would improve

1. **Test on new questions.** I tuned the prompt after seeing failures on the same 15 questions, so 15/15 is not an unbiased accuracy figure. I would write a separate set of 30–50 questions, including hard refusals (a topic that sounds covered but isn't, such as sick leave for part-time staff) and questions that need two documents.
2. **Compare retrieval modes.** My reported run used keyword retrieval only. I built hybrid retrieval (keywords plus embeddings), but didn't measure whether it improves anything here. I would run both on the larger question set and keep the simpler one if the results match.
3. **A stricter automatic check.** My judge looks for key facts and cited sections with simple patterns, and it wrongly passed Q11. I would add checks that the answer states a conclusion (for example, an amount or a named approver) and, possibly, a second model to check that every claim in an answer is supported by its citations.
4. **Check numbers in code.** For questions involving amounts, computing the figure outside the model and checking it against the answer would be more reliable than asking a small model to do arithmetic.

## Known limitations

- A small test set and a judge based on patterns mean the accuracy figure is indicative only. Model replies can also vary slightly between runs.
- Question 12 in my copy of the test file was cut off ("...what happens to my unused"), and I completed it as "unused leave". If the official wording differs, the answer may differ.
- The index is built in memory from `policies/` at startup, so adding a document means a restart. The parser expects the `## N. Heading` format used here.
- The service is not hardened against deliberate prompt-injection in the question text. Citations are still validated on the server, so quotes can only come from the policy files.
- The hosted demo runs on a free instance: the first request after a pause can take up to a minute, and a per-IP rate limit protects the free API quota.
