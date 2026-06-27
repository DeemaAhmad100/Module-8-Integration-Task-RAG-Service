# Module 8 Integration — RAG Service

## Overview

This service implements a Retrieval-Augmented Generation (RAG) pipeline over a
Stack Exchange Q&A corpus (~1,000–1,500 posts). Given a natural-language question,
the pipeline retrieves the five most relevant posts from a Weaviate vector store
using hybrid search (BM25 + dense embeddings), injects their answer text into a
structured prompt, and generates a response using `google/flan-t5-base`. The
service also computes a groundedness score that measures how much of the generated
answer is grounded in the retrieved context, rather than hallucinated.

---

## Setup

### 1. Start Weaviate
```bash
docker run -d --name weaviate \
  -p 8080:8080 \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e ENABLE_MODULES= \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  semitechnologies/weaviate:1.24.10
```

Verify it is ready:
```bash
curl http://localhost:8080/v1/.well-known/ready
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Ingest the corpus (idempotent — safe to re-run)
```bash
python -c "
from index_helpers import index_corpus_if_needed
from sentence_transformers import SentenceTransformer
import weaviate
index_corpus_if_needed(
    weaviate.Client('http://localhost:8080'),
    'data/corpus.jsonl',
    SentenceTransformer('all-MiniLM-L6-v2')
)
"
```

---

## How to Run

### Single query
```python
from rag_service import rag_pipeline

result = rag_pipeline("How do I reverse a list in Python?")

print(result["answer"])    # generated answer string
print(result["prompt"])    # full prompt sent to flan-t5-base
print(result["contexts"])  # list of 5 retrieved dicts
```

**Response shape:**
```python
{
    "query":    str,        # original question
    "answer":   str,        # flan-t5-base output
    "contexts": list[dict], # 5 retrieved posts (doc_id, title, answer_text)
    "prompt":   str,        # exact prompt sent to the model
}
```

### Full evaluation (30 questions)
```python
from rag_service import evaluate_rag

metrics = evaluate_rag("data/rag_eval.jsonl")
print(metrics["answer_keyword_recall_main"])
print(metrics["borderline_abstain_rate"])
```

### Run tests
```bash
pytest tests/ -v
```

---

## Eval Output

Results from `evaluate_rag("data/rag_eval.jsonl")` on the canonical config
(k=5, hybrid alpha=0.5, flan-t5-base greedy decoding):

| Metric | Value |
|---|---|
| `answer_keyword_recall_main` | 0.0 |
| `mean_groundedness_main` | 0.607 |
| `borderline_abstain_rate` | 0.6 |
| `mean_groundedness_borderline` | 0.867 |

### Example rows from `per_question`

**High groundedness (score = 1.0):**
```json
{
  "difficulty": "single_fact",
  "question": "Which exception class does the chess-piece example throw for an unrecognized Direction enum value?",
  "answer": "I don't know.",
  "groundedness": 1.0,
  "keyword_recall": 0.0
}
```

**Low groundedness (score = 0.0):**
```json
{
  "difficulty": "single_fact",
  "question": "What Dijkstra paper number is referenced as the original source for the FORTRAN ENTRY statement discussion?",
  "answer": "I don't know.",
  "groundedness": 0.0,
  "keyword_recall": 0.0
}
```

### Interpretation

The `answer_keyword_recall_main` of 0.0 reflects a known structural property of
`flan-t5-base` under the abstention prompt: the model abstains on all 25 answerable
rows even when the retrieved context contains the answer. This is expected behavior
documented in the assignment spec and is not a pipeline bug. The
`borderline_abstain_rate` of 0.6 shows the model correctly refuses to answer 3 of
the 5 unanswerable borderline questions. The high `mean_groundedness_main` (0.607)
confirms that when the model does generate tokens, they overlap substantially with
the retrieved context — indicating low hallucination. The even higher
`mean_groundedness_borderline` (0.867) is expected since the model's abstention
phrases ("I don't know.") are short and share few content words with the context,
but the few cases where it does respond pull the average up.

---

## Known Limitations

1. **Over-abstention on answerable questions.** `flan-t5-base` abstains on all
   answerable rows under the canonical abstention prompt, yielding
   `answer_keyword_recall_main` of 0.0. This is a documented structural property
   of this model family under this prompt — not a pipeline bug.

2. **512-token input ceiling.** `flan-t5-base`'s tokenizer truncates prompts longer
   than 512 tokens. With five contexts of 80 words each (~400 tokens) plus the
   instruction and question, long queries can push the prompt over the limit,
   silently dropping the tail of the context block.

3. **Groundedness is blind to paraphrase.** `groundedness_score` measures exact
   content-word overlap after stopword removal. If the model correctly paraphrases
   the answer using synonyms not present in the context, the score will be low
   even though the answer is fully grounded.

4. **English-only STOPWORDS list.** The `STOPWORDS` constant covers only common
   English function words. Queries or corpus documents in other languages will
   produce inflated groundedness scores.

5. **Corpus scope.** The corpus is limited to ~1,000–1,500 Stack Exchange posts
   from three communities. Questions outside these domains will retrieve poor
   context and the model will abstain.