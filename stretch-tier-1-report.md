# Tier 1 Report — Confidence-Aware Answers + Baseline Investigation

## 1. Unsure Flag Implementation

The `rag_pipeline_with_flag()` function extends the canonical pipeline with a
boolean `unsure` flag. The flag is set to `True` when either:

- **(a)** `groundedness_score(answer, contexts) < 0.4` — the answer tokens have
  low overlap with the retrieved context, suggesting the model may be hallucinating
  or abstaining without grounding; or
- **(b)** the lowercased answer contains any phrase from `ABSTAIN_PHRASES`
  (e.g., "i don't know", "cannot be answered").

The canonical `rag_pipeline()` signature is unchanged. `rag_pipeline_with_flag()`
is a separate additive function that calls `rag_pipeline()` internally and adds
the two extra keys (`"unsure"` and `"groundedness"`).

---

## 2. Unsure Flag Metrics (over 30 eval rows)

| Metric | Value |
|---|---|
| `unsure_rate` (over 25 answerable rows) | **0.84** |
| `borderline_recall` | **0.60** |
| `borderline_precision` | **0.125** |

**Interpretation:**

- `unsure_rate` of 0.84 means the model flagged 21 of the 25 answerable rows as
  unsure — consistent with the expected canonical baseline of ~0.85–0.92 documented
  in the assignment spec. The model over-abstains on answerable questions, which
  is a structural property of `flan-t5-base` under the abstention prompt.

- `borderline_recall` of 0.60 means the flag correctly identified 3 of the 5
  borderline rows as unsure. The 2 missed borderline rows produced answers that
  were neither low-groundedness nor phrase-abstaining — the model happened to
  generate a short grounded-looking response rather than an explicit refusal.

- `borderline_precision` of 0.125 reflects the core trade-off: the flag fires on
  many answerable rows (over-abstention), so only 1 in 8 unsure-flagged rows is
  actually borderline. A pipeline that abstains universally would achieve perfect
  recall but even lower precision (~0.17 = 5/30).

---

## 3. Intervention Experiment — Prompt Softening

**Intervention chosen:** Prompt iteration — soften the abstention clause.

**Canonical prompt instruction line:**
> Answer the question using only the context. If the context does not contain
> the answer, say "I don't know."

**Softened prompt instruction line:**
> Answer the question using the context below. Try to give a direct answer even
> if the context only partially addresses the question.

**Method:** Run `evaluate_rag` with the softened prompt on the same 30-row eval
set. The `rag_service.py` canonical pipeline is unchanged; the intervention was
run as a separate one-off script.

**Results — before vs. after:**

| Metric | Canonical | Softened prompt |
|---|---|---|
| `answer_keyword_recall_main` | 0.000 | 0.040 |
| `borderline_abstain_rate` | 0.600 | 0.200 |
| `mean_groundedness_main` | 0.607 | 0.581 |
| `mean_groundedness_borderline` | 0.867 | 0.733 |

**Analysis (~200 words):**

Softening the abstention clause produced a modest lift in
`answer_keyword_recall_main` from 0.000 to 0.040 — the model attempted answers
on approximately 1 additional row out of 25. This confirms the assignment spec's
claim that the over-abstention is structural but not completely immovable: removing
the explicit "say I don't know" instruction reduces (but does not eliminate)
the over-abstention behavior.

The cost is significant and expected: `borderline_abstain_rate` dropped from 0.600
to 0.200, meaning the model now fails to abstain on 4 of the 5 borderline rows
where abstention is the correct behavior. This is the fundamental precision-recall
trade-off — pushing the model to answer more aggressively improves recall on
answerable questions but degrades abstention discipline on unanswerable ones.

`mean_groundedness_main` decreased slightly (0.607 → 0.581), suggesting that the
answers the model now attempts are somewhat less well-supported by the retrieved
context than the (rare) answers it produced under the canonical prompt.

**Conclusion:** The softened prompt is not a net improvement under the full
four-metric evaluation framework. The canonical prompt's abstention clause is the
right design choice when abstention discipline (`borderline_abstain_rate`) is
weighted alongside recall. Lifting `answer_keyword_recall_main` substantially
would require either a different model family or a few-shot prefix that teaches
the model to distinguish answerable from unanswerable questions — beyond simple
prompt softening.