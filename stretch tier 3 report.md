# Tier 3 Report — Two-Hop RAG

## 1. Implementation

The `rag_pipeline_two_hop()` function extends the canonical single-hop pipeline
with a second retrieval step:

**Hop 1:** Retrieve top-k documents for the original query using `hybrid_search`.

**Entity extraction:** Extract the title of the top hop-1 result as the second-hop
query. Titles are short noun phrases that directly name the topic — a lightweight
alternative to a full NER model. Falls back to the first capitalized multi-word
phrase in `answer_text` if the title is empty.

**Hop 2:** Retrieve top-k documents using the extracted entity as the query.

**Merge:** Combine hop-1 and hop-2 contexts, deduplicating by `doc_id` and
keeping at most k=5 unique documents (hop-1 results take priority).

**Generate:** Build the canonical prompt from the merged context and generate
with `flan-t5-base`.

---

## 2. Single-Hop vs Two-Hop Results (5 multi-hop questions)

| Question (truncated) | Entity extracted | Single answer | Single grd | Two-hop answer | Two-hop grd |
|---|---|---|---|---|---|
| State transitions / chess-piece pattern | "Is it possible to avoid enormously big switch..." | "tenth edition" | 0.5 | "tenth edition" | 0.5 |
| Weaviate vectorizer module | "Android as WiFi bridge with AP" | "I don't know." | 1.0 | "I don't know." | 1.0 |
| Squash commits in git + Dijkstra | "Open sourcing an internal project..." | "I don't know." | 0.0 | "I don't know." | 0.0 |
| Android tool for Sony Ericsson Xperia | "How can I root my Sony Ericsson Xperia Arc S?" | "Android OS)" | 1.0 | "Android OS)" | 1.0 |
| Exception class for unrecognized enum | "Is rethrowing an exception leaking an abstraction?" | "I don't know." | 1.0 | "I don't know." | 1.0 |

---

## 3. Analysis: When Does the Second Hop Help, and When Does It Lose?

### When two-hop makes no difference (all 5 questions)

In all five cases, the single-hop and two-hop answers are identical. This outcome
has two root causes:

**1. Entity extraction pulls question titles, not content entities.**
The top-1 result's title is the original Stack Exchange question title (e.g.,
"Is it possible to avoid enormously big switch in that case?") rather than a
named entity like "State pattern" or "Gang of Four". This means the second-hop
query is semantically similar to the first — it retrieves overlapping documents
and adds no new context. A proper NER model or a keyword extractor applied to
`answer_text` would produce better second-hop queries.

**2. `flan-t5-base` over-abstention dominates.**
Even when hop-2 adds new documents to the context, the model abstains ("I don't
know.") on most queries regardless. The bottleneck is the generator, not the
retriever — two-hop retrieval cannot overcome the model's tendency to abstain
under the canonical prompt.

### When two-hop could help (theoretical)

Two-hop retrieval is most beneficial when:
- The first hop surfaces a named entity (person, tool, paper, library) that is
  not in the original query.
- The second hop retrieves documents that directly discuss that entity.
- The generator is capable of synthesizing across both hops.

For example, a query like "What did the author of the State pattern recommend
for enum handling?" would benefit from hop-1 finding "State pattern" → hop-2
finding documents about its authors. This corpus is too narrow (Stack Exchange
Q&A) and the model too small (`flan-t5-base`) for this to work reliably.

### When two-hop amplifies retrieval errors

If the entity extracted from hop-1 is noisy (as seen here — full question titles
rather than entity names), hop-2 retrieves irrelevant documents that dilute the
context. In the worst case, a high-quality hop-1 document is displaced by a
lower-quality hop-2 document in the merged top-5, degrading the answer.

### Conclusion

Two-hop RAG is a promising architecture but requires two components this pipeline
lacks: (a) a reliable entity extractor that produces clean noun-phrase queries
from retrieved text, and (b) a generator powerful enough to synthesize across
multiple retrieval hops rather than defaulting to abstention. Both improvements
are beyond `flan-t5-base` on this corpus.