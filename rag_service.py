"""Module 8 — Integration Task: RAG Service.

Implement a complete RAG mini-service: retrieve top-k context from Weaviate,
construct a context-injected prompt, call flan-t5-base, return the answer with
the retrieved context, and evaluate end-to-end on a 30-question eval set.

Methodology (canonical — autograder enforces; do not deviate):
- Top-k: k=5. Hybrid retrieval with alpha=0.5.
- Prompt template (exact, byte-for-byte):

      Answer the question using only the context. If the context does not contain the answer, say "I don't know."

      Context:
      [1] {title_1}: {answer_text_1}
      [2] {title_2}: {answer_text_2}
      [3] {title_3}: {answer_text_3}
      [4] {title_4}: {answer_text_4}
      [5] {title_5}: {answer_text_5}

      Question: {query}
      Answer:

  Each {answer_text_i} is the retrieved post's `answer_text` field truncated
  to its first 80 whitespace-split tokens.

- Generator: google/flan-t5-base, greedy decoding (num_beams=1, max_new_tokens=128),
  loaded ONCE at module level (not per call).

- Row-class definitions (in data/rag_eval.jsonl):
    answerable: difficulty in {single_fact, single_doc_synthesis} — 25 rows
    borderline: difficulty == "borderline" — 5 rows (supporting doc does NOT
                contain the answer; correct behavior is to abstain)

- answer_keyword_recall_main: over 25 answerable rows. For each row,
    (# expected_answer_keywords matched in answer, case-insensitive WHOLE-WORD)
    / (# total expected_answer_keywords).
  Average across rows. **Expected canonical baseline ~ 0.00–0.10.**

- borderline_abstain_rate: over 5 borderline rows. Correctly abstained iff
    (a) lowercased answer contains any phrase in ABSTAIN_PHRASES, OR
    (b) len(answer.strip()) <= 20 chars AND groundedness_score(answer, contexts) <= 0.2.

- mean_groundedness_main / mean_groundedness_borderline: groundedness_score
  averaged over the respective row classes.

- groundedness_score: lowercase both sides; tokenize on whitespace + punctuation;
  remove stopwords (the STOPWORDS constant below); compute
    |answer_tokens ∩ context_tokens| / |answer_tokens|.
  Empty answer -> 0.0. Score in [0, 1].
"""

import json
import os
import re
import string
from typing import List

import weaviate
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from index_helpers import bm25_search, dense_search, hybrid_search  # noqa: F401

# ---------------------------------------------------------------------------
# Constants — DO NOT MODIFY (autograder depends on these values)
# ---------------------------------------------------------------------------

CLASS_NAME = "Post"
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
GENERATOR_MODEL = "google/flan-t5-base"
EMBEDDER_MODEL = "all-MiniLM-L6-v2"

ABSTAIN_PHRASES = [
    "i don't know",
    "i do not know",
    "not in the context",
    "the context does not",
    "cannot be answered",
    "no information",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "him", "his", "i", "if", "in", "into", "is",
    "it", "its", "just", "may", "me", "might", "my", "no", "nor", "not",
    "of", "on", "or", "our", "out", "over", "she", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "too", "under", "until", "up", "was",
    "we", "were", "what", "when", "where", "which", "while", "who",
    "will", "with", "would", "you", "your",
}

# ---------------------------------------------------------------------------
# Module-level model loading (loaded ONCE per process; do not reload per call)
# ---------------------------------------------------------------------------

_tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
_model = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL)
_embedder = SentenceTransformer(EMBEDDER_MODEL)

# Weaviate client is created lazily so importing this module does not crash
# when the Weaviate container is not yet running.
_client: weaviate.Client | None = None


def _get_client() -> weaviate.Client:
    global _client
    if _client is None:
        _client = weaviate.Client(WEAVIATE_URL)
    return _client


# ---------------------------------------------------------------------------
# Helpers (provided)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize_for_groundedness(text: str) -> set[str]:
    """Lowercase + whitespace+punctuation tokenize + stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if t and t not in STOPWORDS}


def _whole_word_match(keyword: str, answer: str) -> bool:
    """Case-insensitive whole-word match used by answer_keyword_recall_main."""
    pattern = r"\b" + re.escape(keyword) + r"\b"
    return re.search(pattern, answer, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# Functions — implemented
# ---------------------------------------------------------------------------

def retrieve(query: str, k: int = 5) -> List[dict]:
    """Retrieve top-k contexts using hybrid_search with alpha=0.5.

    Steps:
    1. Call hybrid_search to get an ordered list of doc_ids.
    2. For each doc_id, fetch the full record (title + answer_text) from Weaviate.
    3. Return a list of dicts with keys: doc_id, title, answer_text.
    """
    client = _get_client()

    # Step 1: get ranked doc_ids from hybrid retriever
    doc_ids = hybrid_search(client, query, k, _embedder, alpha=0.5)

    # Step 2: resolve each doc_id to its full Weaviate record
    results = []
    for doc_id in doc_ids:
        # Query Weaviate for the specific document by its doc_id field
        response = (
            client.query
            .get(CLASS_NAME, ["doc_id", "title", "answer_text"])
            .with_where({
                "path": ["doc_id"],
                "operator": "Equal",
                "valueText": doc_id,
            })
            .with_limit(1)
            .do()
        )
        items = (
            response.get("data", {})
            .get("Get", {})
            .get(CLASS_NAME, []) or []
        )
        if items:
            item = items[0]
            results.append({
                "doc_id":      item["doc_id"],
                "title":       item["title"],
                "answer_text": item["answer_text"],
            })

    return results


def build_prompt(query: str, contexts: List[dict]) -> str:
    """Build the canonical prompt (exact template — autograder checks byte-for-byte).

    Each context's answer_text is truncated to its first 80 whitespace-split
    tokens before insertion.
    """
    # Build each numbered context line
    context_lines = []
    for i, ctx in enumerate(contexts, start=1):
        # Truncate answer_text to first 80 whitespace-split tokens
        tokens = ctx["answer_text"].split()
        truncated = " ".join(tokens[:80])
        context_lines.append(f"[{i}] {ctx['title']}: {truncated}")

    context_block = "\n".join(context_lines)

    # Assemble the exact template (byte-for-byte as specified in the docstring)
    prompt = (
        'Answer the question using only the context. '
        'If the context does not contain the answer, say "I don\'t know."\n'
        "\n"
        "Context:\n"
        f"{context_block}\n"
        "\n"
        f"Question: {query}\n"
        "Answer:"
    )
    return prompt


def generate(prompt: str) -> str:
    """Call flan-t5-base with greedy decoding and return the decoded answer."""
    inputs = _tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    outputs = _model.generate(
        **inputs,
        max_new_tokens=128,
        num_beams=1,        # greedy decoding
    )
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)


def rag_pipeline(query: str, k: int = 5) -> dict:
    """Compose retrieve -> build_prompt -> generate.

    Returns a dict with four keys:
      query, answer, contexts, prompt
    """
    contexts = retrieve(query, k)
    prompt   = build_prompt(query, contexts)
    answer   = generate(prompt)

    return {
        "query":    query,
        "answer":   answer,
        "contexts": contexts,
        "prompt":   prompt,
    }


def groundedness_score(answer: str, contexts: List[dict]) -> float:
    """Content-word overlap: |answer_tokens ∩ context_tokens| / |answer_tokens|.

    - Tokenize with _tokenize_for_groundedness (lowercases + removes stopwords).
    - Empty answer → 0.0.
    """
    # Edge case: empty answer
    if not answer.strip():
        return 0.0

    answer_tokens = _tokenize_for_groundedness(answer)

    # Empty token set after stopword removal → 0.0
    if not answer_tokens:
        return 0.0

    # Concatenate all context answer_texts
    all_context_text = " ".join(ctx["answer_text"] for ctx in contexts)
    context_tokens = _tokenize_for_groundedness(all_context_text)

    overlap = answer_tokens & context_tokens
    return len(overlap) / len(answer_tokens)


def evaluate_rag(eval_path: str) -> dict:
    """Run the pipeline on all 30 eval rows and compute the five metrics.

    Partitions:
      answerable: difficulty in {"single_fact", "single_doc_synthesis"} — 25 rows
      borderline: difficulty == "borderline" — 5 rows

    Returns dict with keys:
      answer_keyword_recall_main   (float)
      mean_groundedness_main       (float)
      borderline_abstain_rate      (float)
      mean_groundedness_borderline (float)
      per_question                 (list of per-row diagnostic dicts)
    """
    # Load all eval rows
    rows = []
    with open(eval_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    answerable_recalls      = []
    answerable_groundedness = []
    borderline_abstains     = []
    borderline_groundedness = []
    per_question            = []

    for row in rows:
        question   = row["question"]
        keywords   = row["expected_answer_keywords"]
        difficulty = row["difficulty"]

        # Run the full RAG pipeline
        result  = rag_pipeline(question)
        answer  = result["answer"]
        contexts = result["contexts"]

        # Groundedness for this row
        grd = groundedness_score(answer, contexts)

        if difficulty in {"single_fact", "single_doc_synthesis"}:
            # ── Answerable rows ──────────────────────────────────────────
            if keywords:
                matched = sum(1 for kw in keywords if _whole_word_match(kw, answer))
                recall  = matched / len(keywords)
            else:
                recall = 0.0

            answerable_recalls.append(recall)
            answerable_groundedness.append(grd)

            per_question.append({
                "question":   question,
                "difficulty": difficulty,
                "answer":     answer,
                "keyword_recall": recall,
                "groundedness":   grd,
            })

        elif difficulty == "borderline":
            # ── Borderline rows — correct behaviour is to abstain ─────────
            answer_lower = answer.lower().strip()

            # Abstain condition (a): answer contains a known abstain phrase
            abstained_by_phrase = any(
                phrase in answer_lower for phrase in ABSTAIN_PHRASES
            )

            # Abstain condition (b): very short answer AND low groundedness
            abstained_by_length = (
                len(answer.strip()) <= 20 and grd <= 0.2
            )

            abstained = abstained_by_phrase or abstained_by_length

            borderline_abstains.append(1.0 if abstained else 0.0)
            borderline_groundedness.append(grd)

            per_question.append({
                "question":   question,
                "difficulty": difficulty,
                "answer":     answer,
                "abstained":  abstained,
                "groundedness": grd,
            })

    # ── Aggregate metrics ────────────────────────────────────────────────
    def _mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    return {
        "answer_keyword_recall_main":   _mean(answerable_recalls),
        "mean_groundedness_main":       _mean(answerable_groundedness),
        "borderline_abstain_rate":      _mean(borderline_abstains),
        "mean_groundedness_borderline": _mean(borderline_groundedness),
        "per_question":                 per_question,
    }