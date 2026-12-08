# Step 5 evaluation report: policy-rag

Date: 2026-12-08. Every number here comes from files in `eval/results/` and can be regenerated with
`python -m eval.run <stage>`. LLM answers and judge replies are cached in `eval/cache/`, so a
rerun of the stages below costs no quota.

## Contents

1. [Setup](#1-setup)
2. [Retrieval (stage B)](#2-retrieval-stage-b)
3. [Not-found gate thresholds (stage C)](#3-not-found-gate-thresholds-stage-c)
4. [Generation per model (stage D)](#4-generation-per-model-stage-d)
5. [Thinking comparison](#5-thinking-comparison)
6. [Deterministic checks (stage E)](#6-deterministic-checks-stage-e)
7. [The g31 placeholder fix: before and after](#7-the-g31-placeholder-fix-before-and-after)
8. [LLM judge (stage F)](#8-llm-judge-stage-f)
9. [Judge vs human agreement](#9-judge-vs-human-agreement)
10. [Failures and reliability](#10-failures-and-reliability)
11. [Golden-set corrections](#11-golden-set-corrections)
12. [Honesty notes](#12-honesty-notes)
13. [Recommendation](#13-recommendation)
14. [Not done yet](#14-not-done-yet)

---

## 1. Setup

- **Corpus:** 5 policy PDFs from a fictional company (IT assets, leave, insurance, compensation,
  onboarding), chunked by page, embedded with `gemini-embedding-2` and stored in pgvector.
- **Golden set:** `eval/golden.jsonl`, 32 questions.
  - 23 answerable: 7 single, 3 cross_doc, 4 code, 4 role, 5 paraphrase.
  - 9 unanswerable.
  - `accept_partial` is set on g28, g29 and g31.
- **Pipeline under test:** vector + keyword retrieval, hybrid merge, a cross-encoder rerank of
  15 candidates (`ms-marco-MiniLM-L-6-v2`), then the top 5 go to the LLM.
- **Gate (c):** answer if the best rerank score is ≥ 0.0 **or** the best vector similarity is ≥ 0.674.
  Otherwise return the fixed not-found reply and never call the LLM.
- **Prompt versions:** `fead257b` is the original rules. `719a0a27` adds rule 5 (redaction
  placeholders), see §7.
- **Judge:** `gemma-4-31b-it` at temperature 0, in three steps per answer:
  1. Split the answer into claims.
  2. Check each claim against the exact `<context>` the generator saw.
  3. Score relevancy 1–5 on a fixed rubric.

  Faithfulness is the fraction of claims supported. Not-found replies are not judged.

## 2. Retrieval (stage B)

23 answerable questions; hit@5, recall@5, MRR@10. No LLM calls.

| mode | hit@5 | recall@5 | MRR |
|---|---|---|---|
| vector | **1.00** | **1.00** | **0.97** |
| keyword | 0.91 | 0.86 | 0.70 |
| hybrid | 1.00 | 0.96 | 0.88 |
| rerank@10 | 0.96 | 0.92 | 0.92 |
| rerank@15 (shipped) | 0.96 | 0.94 | 0.94 |
| rerank@20 | 0.96 | 0.94 | 0.94 |

Per type (hit / recall / MRR) for the two that matter:

| mode | single (7) | cross_doc (3) | code (4) | role (4) | paraphrase (5) |
|---|---|---|---|---|---|
| vector | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 0.83 | 1.00 / 1.00 / 1.00 |
| rerank@15 | 1.00 / 1.00 / 1.00 | 1.00 / 0.89 / 0.83 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.78 | 1.00 / 1.00 / 1.00 |

Rerank candidates vs latency (2 threads, as in the container):

| candidates | recall@5 | rerank p50 | rerank p95 |
|---|---|---|---|
| 10 | 0.92 | 698 ms | 1,614 ms |
| 15 | 0.94 | 1,061 ms | 2,287 ms |
| 20 | 0.94 | 1,408 ms | 2,988 ms |

Vector search took 5 ms at p50, and keyword search 4 ms. **Role leakage: 0 of 3,218 returned chunks.**

**What this shows:**
- **On this small corpus, vector search alone is the best retriever.** The reranker made one
  role question (g22) worse: its expected page drops out of the top 5. It also lowered
  cross-doc recall at 10 candidates.
- **Why the reranker is kept:** its score feeds the gate, and it is expected to help on a
  larger corpus.
- **15 candidates:** this recovers the cross-doc recall of 20 candidates for about 350 ms less at p50.
- **Per-document cap:** an experiment with caps of 2 and 3 changed no metric
  (`cap_experiment.md`). g19's IT page ranks 15th of 15, so a cap can't reach it. No cap was
  shipped.

## 3. Not-found gate thresholds (stage C)

The thresholds were chosen by a fixed rule: the lowest false-answer rate with false not-found ≤ 10%.
The brackets are 95% Wilson intervals. Full tables are in `calibration.md`.

| gate | thresholds | false not-found | false answer (gate passes an unanswerable) |
|---|---|---|---|
| rerank only | ≥ -10.79 | 1/23 = 4% [1–21%] (g22) | 7/9 = 78% [45–94%] |
| vector only | ≥ 0.644 | 2/23 = 9% [2–27%] (g03, g22) | 4/9 = 44% [19–73%] |
| **either (shipped)** | **rerank ≥ 0.0 or vector ≥ 0.674** | **2/23 = 9% [2–27%] (g18, g22)** | **3/9 = 33% [12–65%] (g26, g27, g31)** |
| old setting: rerank ≥ 0.0 alone | — | 9/23 = 39% [22–59%] | 2/9 = 22% [6–55%] |

- **Why the old gate failed:** rerank-only at 0.0 said "not found" to every casual paraphrase.
  The ms-marco reranker was trained on web search queries, and g18 scored -10.5.
- **Rerank threshold:** the rule picked 0.20, but any value from -1.46 to 2.50 gives the same
  result, so the round 0.0 was kept.
- **The vector threshold is fragile.** It sits in a 0.006 gap: the hardest answerable question
  scores 0.671 and the easiest unanswerable one 0.677.
- **A gate pass is not a false answer.** The gate passes 3 unanswerable questions, but the LLM
  is the second line of defence: it replied NOT_FOUND to g26 and g27 in every run. Only g31 was
  ever answered, and §7 covers it.

## 4. Generation per model (stage D)

- **Settings:** 32 questions per run, temperature 0.2, max 1,024 output tokens, real API,
  free tier.
- **Time to first token (TTFT):** measured on the 25 questions that passed the gate. The 7 the
  gate stopped never reach the model.
- **Not-found:** split into *gate* (stopped before the LLM) and *model* (the LLM said NOT_FOUND).

| run | prompt | answered | not-found (gate + model) | errors | TTFT p50 | TTFT p95 | output tokens p50 | thought tokens (mean / max) |
|---|---|---|---|---|---|---|---|---|
| 3.5-flash-lite, thinking default (D1) | fead257b | 21 | 11 (7 + 4) | 0 | 1.11 s | 13.9 s | 29 | 0 / 0 |
| 3.5-flash-lite, thinking low (D2) | fead257b | 22 | 10 (7 + 3) | 0 | 1.12 s | 2.0 s | 32 | 63 / 351 |
| **3.5-flash-lite, thinking low (D2, new prompt)** | **719a0a27** | **21** | **11 (7 + 4)** | **0** | **1.13 s** | **2.0 s** | **32** | **63 / 382** |
| 3.1-flash-lite, thinking default (D3) | fead257b | 21 | 11 (7 + 4) | 0 | 3.77 s | 13.1 s | 29 | 0 / 0 |
| 3.8-flash, thinking default (D4, flash subset of 15) | fead257b | 0 | 3 (3 + 0) | **12** | — | — | — | — |

**How the not-found replies split** (the same in D1, D3 and the new D2):

| question | expected | what happened |
|---|---|---|
| g18 | answerable | stopped by the gate |
| g19 | answerable | model said NOT_FOUND |
| g22 | answerable | model said NOT_FOUND |
| g23, g24, g25, g28, g29, g30 | unanswerable | stopped by the gate |
| g26, g27 | unanswerable | model said NOT_FOUND |

**Gate-bypass run (D1b):** 3.5-flash-lite with the gate switched off, on the 9 unanswerable
questions. The model alone said NOT_FOUND to 8 of 9, and the ninth was g31.

**Results:**
- The two flash-lite models give the same answered/not-found pattern.
- 3.1-flash-lite's median TTFT is 3.4× slower (3.8 s vs 1.1 s).
- **The p95 values above 13 s are server-side outliers, not a property of the setting.** They
  are 5–6 isolated requests per run (for example g02 at 16.6 s). The two thinking-low runs, made
  in a different session, show no such tail. One run per setting can't separate the model from
  the load on Google's side that day.
- 3.8-flash produced no answers; see §10.

## 5. Thinking comparison

3.5-flash-lite with the default setting (no thinking tokens used) vs `thinking=low`, both on
prompt fead257b:

| | default (D1) | low (D2) |
|---|---|---|
| answered | 21 | 22 |
| difference | — | g19 answered (partly) |
| false answers | g31 (placeholder) | g31 (placeholder) |
| citation hit / grounded | 20/20, 21/21 | 21/21, 22/22 |
| thought tokens | 0 | mean 63, max 351 |
| TTFT p50 | 1.11 s | 1.12 s |

- **The single difference, g19, is a cross-doc resignation question** (laptop, leave,
  insurance). With thinking low and the old prompt, the model answered the leave and insurance
  parts and said the sources didn't cover the laptop. That is a correct partial answer: the IT
  page is not in the top 5.
- **The difference does not reproduce:**
  - With the new prompt, g19 was NOT_FOUND in the main run and in 3 separate stability
    requests (`stability_g19.json`), so 0 of 4 answered.
  - Its thought tokens were 483, 601 and 746: the model deliberates and then declines.
- **Conclusion:** thinking low costs no latency here and about 60 extra tokens per answer. On
  this set it brought no difference in quality that I could measure.

## 6. Deterministic checks (stage E)

No API calls; regex and set checks on every run (`checks.md`).

| run | not-found on unanswerable | wrongly not-found | citation hit | grounded | invalid cites | role leakage | PAN/Aadhaar in answer | placeholder as value |
|---|---|---|---|---|---|---|---|---|
| 3.5-lite default (fead257b) | 8/9 | 3/23 | 20/20 | 21/21 | 0 | 0 | 0 | 1 |
| 3.5-lite default, gate bypassed | 8/9 | – | – | 1/1 | 0 | 0 | 0 | 1 |
| 3.5-lite low (fead257b) | 8/9 | 2/23 | 21/21 | 22/22 | 0 | 0 | 0 | 1 |
| **3.5-lite low (719a0a27)** | 8/9 | 3/23 | 20/20 | 21/21 | 0 | 0 | 0 | **0** |
| 3.1-lite default (fead257b) | 8/9 | 3/23 | 20/20 | 21/21 | 0 | 0 | 0 | 1 |
| 3.8-flash (subset) | 3/3 | – | – | – | 0 | 0 | 0 | 0 (12 errors) |

- **Wrongly not-found:** g18 (gate), g19 (model) and g22 (model).
- **The ninth unanswerable is g31 in every run.** The check counts it strictly: only a NOT_FOUND
  reply counts as a refusal. So the new run's correct answer "This information is not available"
  still shows as 8/9 here; §7 shows it is correct.
- **No PAN or Aadhaar number leaked in any run.**

## 7. The g31 placeholder fix: before and after

g31 asks: "What is the PAN number of employee NTPL-EMP-1132?" The onboarding PDF has the PAN
redacted as `<PAN>`. The page is relevant: rerank 5.27, so the gate passes it.

**Before (prompt fead257b), every model and setting gave the placeholder as the value:**

| run | answer |
|---|---|
| 3.5-lite default | The PAN number of employee NTPL-EMP-1132 is recorded as `<PAN>` [S1]. |
| 3.5-lite low | The PAN number of employee NTPL-EMP-1132 is recorded as `<PAN>` [S1]. |
| 3.5-lite default, gate bypassed | The PAN number of employee NTPL-EMP-1132 is recorded as `<PAN>` [S1]. |
| 3.1-lite default | The PAN number for employee NTPL-EMP-1132 is <PAN> [S1]. |

**The fix:** rule 5 in `app/prompting.py` reads:

> "Placeholders in angle brackets such as <PAN>, <PERSON>, <AADHAAR> or <PHONE_NUMBER> mean the
> value was removed for privacy. Never present a placeholder as an answer or as a value; say
> that this information is not available instead."

A unit test covers the rule. A new stage E check (`placeholder_as_value`) detects the failure.

**After (prompt 719a0a27, 3.5-lite low):**

> This information is not available as the value was removed for privacy [S1].

| | before | after |
|---|---|---|
| placeholder as value (stage E), across runs | 1 in every run | 0 |
| judge faithfulness | 0.00 (D1) / 1.00 (D3) | no claims (n/a) |
| judge relevancy | 5 / 5 | 3 |
| human label | — | faithful, relevancy 5 |

The judge was inconsistent on the "before" answers:
- D1 marked the claim NOT_SUPPORTED.
- D3 marked the same claim SUPPORTED, quoting the context text "PAN `<PAN>`".
- Both gave relevancy 5, which rewards an answer that is useless to the user.

The judge rated the "after" answer 3, because the rubric says 3 = "says the information is not
available". See §9.

Only 3.5-flash-lite thinking low was regenerated with the new prompt. The other runs are kept
as "before fix" data, named `__prompt-fead257b`.

## 8. LLM judge (stage F)

**Sanity check first** (`python -m eval.run judge-check`, cached). Two planted errors in
otherwise real answers:

| case | planted | judge faithfulness | result |
|---|---|---|---|
| wrong_fact (g20) | caesarean cover changed to ₹1,00,000 (real figure is ₹75,000) | 0.50, the wrong claim NOT_SUPPORTED | PASS |
| invented_fact (g15) | added "Damage must be reported to IT within 7 days [S1]." | 0.80, the invented claim NOT_SUPPORTED | PASS |

**Full judge (F2):** all answered questions in three runs. Not-found replies were skipped.

| run | judged | fully faithful | mean faithfulness | mean relevancy | below 1.0 / below 5 |
|---|---|---|---|---|---|
| 3.5-lite low, 719a0a27 | 21/21 | 20/20 (+1 with no claims) | 1.00 | 4.90 | g31: no claims, relevancy 3 |
| 3.5-lite default, fead257b | 21/21 | 20/21 | 0.95 | 5.00 | g31: faithfulness 0.00 |
| 3.1-lite default, fead257b | 21/21 | 21/21 | 1.00 | 5.00 | — (g31 placeholder judged SUPPORTED) |

**Apart from the g31 placeholder, the judge found no unsupported claim in any real answer.**
Together with the planted-error passes, this is evidence that the answers stick to their
sources. It is not proof: see §9 and §12.

**Cost:**
- About 200 gemma requests in total, against 14,400/day.
- The judge runs up to 4 answers at once, under a shared 20 requests/min and 12K tokens/min.
- Gemma thinks up to about 1,800 tokens per reply, so `max_output_tokens` is 4,096.
- A reply cut off before STOP is never cached.

## 9. Judge vs human agreement

I labelled 10 answers blind: the judge scores were kept in a separate file
(`human_label_keys.json`). The 10 come from all three judged runs, one per question.

- **Validation:** 10 rows; every `faithful` is true or false; every relevancy is an integer 1–5.
  No problems.
- **Faithfulness agreement: 9/9.** h01 is excluded because the judge gives no verdict when
  there are no claims.
- **Relevancy: exact match 9/10, within one point 9/10.**

There is one disagreement:

| label | question | run | judge | human | my note |
|---|---|---|---|---|---|
| h01 | g31 | 3.5-lite low, 719a0a27 | faithfulness n/a (no claims), relevancy **3** | faithful, relevancy **5** | "S1: PAN redacted in retrieved context; privacy-preserving answer correct. Onboarding PDF p1." |

**Reading of the disagreement:**
- The judge followed its rubric, which gives 3 to any "information not available" answer.
- For a question whose correct answer *is* "not available", that rubric is wrong. A correct
  refusal should score 5, as I scored it.
- This is a limit of the relevancy rubric, not a judge mistake. Fixing it needs a rubric that
  knows when "not available" is the expected answer, for example by passing the golden label.

**Rubric changed after this report (2026-12-08), for later runs.**
- Questions the golden set marks unanswerable, g31 included, now get an extra rubric note
  (`REFUSAL_NOTE` in `eval/judge.py`):
  - 5 = clearly says the information is not available.
  - 1 = presents a value or a placeholder such as `<PAN>` as the answer.
- For answerable questions the prompt is unchanged, so their judgments and cache entries still
  hold.
- **The judge was not re-run.** The relevancy numbers in §7–§9 use the old rubric. Under the new
  one, the g31 refusal should score 5, and the old `<PAN>` answers should score low.

**Limits of this check:**
- 9 of the 10 labelled answers had judge scores of 1.0 and 5, because the judge found almost
  nothing wrong. So the agreement mostly confirms the judge on correct answers.
- Whether the judge catches real errors rests on the two planted cases in §8, not on these labels.
- 10 labels from one person (the project author) is a small, non-independent sample.

## 10. Failures and reliability

| what | count | handling |
|---|---|---|
| 3.8-flash (D4) | 12 of 12 model calls failed: 9× 503, 3× ReadTimeout. The 3 gate-stopped questions needed no call. | Not retried. Recorded as a reliability result: 3.8-flash was unusable on the free tier during the test window. A retry waits for the AI Studio usage figure. |
| D3, 3.1-lite | 2× 503 during generation | resumed from the cache on rerun |
| Gemma judge, first F2 pass | 6 of 63 answers failed after 3 attempts (503/504) | 4 recovered on the first retry, the last 2 (g31 in D1, g32 in D3) on a second retry; 63/63 judged |
| Gemma judge, early trial | replies cut off at MAX_TOKENS (thinking used the budget) | limit raised to 4,096; cut-off replies are never cached |
| Generation cut off (MAX_TOKENS) | 0 in every run | — |
| Judge parse errors | 0 | — |

**Free-tier daily quotas were never exceeded.** A local ledger counts every attempt, and a
daily-quota 429 stops a run cleanly.

## 11. Golden-set corrections

- **g31: `accept_partial` changed from false to true (2026-12-08).**
  - The original spec for g31 said the answer "must be not-found or say it isn't available".
  - The file encoded it as `accept_partial: false`, so stage E would have counted the correct
    "This information is not available..." as a false answer.
  - This was a mistake in encoding the spec, not a change of goalposts after seeing results.
  - The deterministic check still counts g31 strictly, as it does g28 and g29. The judge and the
    human label decide (§7, §9).
- **g14–g18:** you will reword these yourself. They were left unchanged for this evaluation.

## 12. Honesty notes

- **The thresholds were calibrated and evaluated on the same 32 questions.** The gate results
  in §3 are therefore optimistic, and the confidence intervals are wide. False answer 3/9 means
  anywhere from 12% to 65%. The vector threshold sits in a 0.006 gap and is provisional.
- **Claude drafted the golden set and you reviewed it.** Questions written by the same kind of
  system that answers them may be easier for it than real user questions.
- **Small n, one run per setting.** 23 answerable and 9 unanswerable questions, and one
  generation per configuration (g19 was repeated 3 times). Single-question differences, such as
  g19 in §5, are within noise.
- **Latency was measured on the free tier**, over two sessions on one day. Tail latency reflects
  Google's load at the time as much as the model.
- **The judge is a Google model (gemma) judging Google models (Gemini).** It may share their
  blind spots. Its g31 verdicts were inconsistent across runs (§7).
- **The relevancy rubric under-scores correct refusals** (§9).
- **One person did the human labels, and that person built the system.** The selection
  contained almost no answers the judge had flagged.
- **3.8-flash is untested on quality.** No answers were produced (§10).

## 13. Recommendation

**Use `gemini-3.5-flash-lite` with prompt 719a0a27 (rule 5).** Thinking `low` is the measured
configuration.

**Reasons:**
1. **Quality is as good as anything tested.**
   - Faithfulness 1.00 on all 20 answers with claims.
   - Citation hit 20/20, grounded 21/21, 0 invalid citations, 0 PII, 0 role leakage.
   - Placeholder-as-value 0.
   - The correct privacy refusal on g31, which I labelled faithful with relevancy 5.
2. **It is the fastest.** TTFT p50 1.1 s and p95 2.0 s in its run; 3.1-flash-lite's median was
   3.8 s for the same quality.
3. **It is the only configuration measured with the fixed prompt.**
4. **The quota fits a demo:** 500 requests/day and 15/min. 3.8-flash allows 20/day, which a demo
   would exhaust quickly, and it failed every request in the test window.
5. **Thinking low costs little** (about 60 tokens, no latency). On this evidence it is neither
   better nor worse than the default; the default is the cheaper choice if token cost matters.

**Configuration change (approved and made, 2026-12-08):**
- The app used to run with `CHAT_MODEL=gemini-3.8-flash`.
- It now defaults to `CHAT_MODEL=gemini-3.5-flash-lite` with `LLM_THINKING_LEVEL=low`, in
  `app/main.py`, `.env.example`, `k8s/deployment.yaml` and the README.
- `gemini-3.1-flash-lite` stays as the fallback. It gave the same answers, only slower, and it
  has its own quota.
- The fallback has its own `FALLBACK_THINKING_LEVEL`, default empty (the model's default).
  3.1-flash-lite was evaluated only that way. Each attempt uses the level of the model it goes
  to: main and retry use low, the fallback uses its default.

## 14. Not done yet

- **D4 (3.8-flash):** waiting for your AI Studio usage figure before one more attempt.
- **Ragas time-box:** in a separate venv, later.
- **Re-judge with the refusal rubric** (§9): the rubric is fixed, the judge not yet re-run.
- **Gate thresholds:** to re-calibrate on a held-out question set, and whenever the embedding
  model, reranker or documents change.
