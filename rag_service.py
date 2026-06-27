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




    # ---------------------------------------------------------------------------
# Tier 1 — Confidence-Aware Pipeline (ADDITIVE — does not modify rag_pipeline)
# ---------------------------------------------------------------------------

def rag_pipeline_with_flag(query: str, k: int = 5) -> dict:
    """Canonical pipeline + an 'unsure' confidence flag.

    The flag is True when either:
      (a) groundedness_score(answer, contexts) < 0.4  — answer not well-supported
      (b) the lowercased answer contains any ABSTAIN_PHRASES phrase

    The canonical rag_pipeline() signature is unchanged; this is a separate
    function so base-assignment grading is unaffected.

    Returns the same four keys as rag_pipeline(), plus:
      "unsure": bool
      "groundedness": float
    """
    result = rag_pipeline(query, k)
    answer   = result["answer"]
    contexts = result["contexts"]

    grd = groundedness_score(answer, contexts)

    # Condition (a): low groundedness
    low_groundedness = grd < 0.4

    # Condition (b): answer contains an abstain phrase
    answer_lower = answer.lower()
    has_abstain_phrase = any(p in answer_lower for p in ABSTAIN_PHRASES)

    unsure = low_groundedness or has_abstain_phrase

    return {**result, "unsure": unsure, "groundedness": grd}


def evaluate_tier1(eval_path: str) -> dict:
    """Run the Tier 1 evaluation over the 30-pair eval set.

    Computes:
      unsure_rate          — fraction of 25 answerable rows flagged unsure
      borderline_recall    — fraction of 5 borderline rows correctly flagged
      borderline_precision — fraction of all unsure rows that are actually borderline
      per_question         — one dict per row with full diagnostics
    """
    rows = []
    with open(eval_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(__import__("json").loads(line))

    answerable_unsure = []
    borderline_unsure = []
    per_question      = []

    for i, row in enumerate(rows):
        question   = row["question"]
        difficulty = row["difficulty"]

        result = rag_pipeline_with_flag(question)

        entry = {
            "row_index":    i,
            "difficulty":   difficulty,
            "question":     question,
            "answer":       result["answer"],
            "groundedness": result["groundedness"],
            "unsure":       result["unsure"],
        }
        per_question.append(entry)

        if difficulty in {"single_fact", "single_doc_synthesis"}:
            answerable_unsure.append(result["unsure"])
        elif difficulty == "borderline":
            borderline_unsure.append(result["unsure"])

    # unsure_rate over answerable rows
    unsure_rate = sum(answerable_unsure) / len(answerable_unsure) if answerable_unsure else 0.0

    # borderline recall: how often borderline rows are flagged unsure
    borderline_recall = sum(borderline_unsure) / len(borderline_unsure) if borderline_unsure else 0.0

    # borderline precision: of all rows flagged unsure, how many are borderline
    all_unsure = [e for e in per_question if e["unsure"]]
    borderline_and_unsure = [e for e in all_unsure if e["difficulty"] == "borderline"]
    borderline_precision = (
        len(borderline_and_unsure) / len(all_unsure) if all_unsure else 0.0
    )

    return {
        "unsure_rate":           unsure_rate,
        "borderline_recall":     borderline_recall,
        "borderline_precision":  borderline_precision,
        "per_question":          per_question,
    }



# ---------------------------------------------------------------------------
# Tier 2 — Citation-Style Output (ADDITIVE — does not modify rag_pipeline)
# ---------------------------------------------------------------------------

import re as _re


def build_prompt_with_citations(query: str, contexts: list) -> str:
    """Variant of build_prompt that instructs the model to cite sources.

    The instruction asks the model to include numbered citations like [1], [2]
    in its answer. The context block format is identical to the canonical prompt.
    """
    context_lines = []
    for i, ctx in enumerate(contexts, start=1):
        tokens = ctx["answer_text"].split()
        truncated = " ".join(tokens[:80])
        context_lines.append(f"[{i}] {ctx['title']}: {truncated}")

    context_block = "\n".join(context_lines)

    prompt = (
        'Answer the question using only the context below. '
        'After each fact you state, cite the source using its number in square brackets, '
        'for example: "Use git rebase to squash commits [2]." '
        'If the context does not contain the answer, say "I don\'t know."\n'
        "\n"
        "Context:\n"
        f"{context_block}\n"
        "\n"
        f"Question: {query}\n"
        "Answer:"
    )
    return prompt


def parse_citations(answer: str) -> list:
    """Extract all citation numbers from an answer string.

    Finds all occurrences of [N] where N is one or more digits.
    Returns a list of ints, e.g. "[2] and [3]" -> [2, 3].
    """
    return [int(m) for m in _re.findall(r'\[(\d+)\]', answer)]


def citation_validity(answer: str, contexts: list) -> float:
    """Fraction of cited indices that are valid (1 <= i <= len(contexts)).

    - If no citations are found, returns 0.0.
    - Valid index: integer between 1 and len(contexts) inclusive.

    Returns a float in [0, 1].
    """
    cited = parse_citations(answer)
    if not cited:
        return 0.0

    n = len(contexts)
    valid = sum(1 for c in cited if 1 <= c <= n)
    return valid / len(cited)


def rag_pipeline_with_citations(query: str, k: int = 5) -> dict:
    """Citation-aware RAG pipeline.

    Uses build_prompt_with_citations instead of the canonical build_prompt.
    Returns the same four keys as rag_pipeline(), plus:
      "citations":        list[int]  — extracted citation indices
      "citation_validity": float     — fraction of valid citations
    """
    contexts = retrieve(query, k)
    prompt   = build_prompt_with_citations(query, contexts)
    answer   = generate(prompt)

    cited   = parse_citations(answer)
    validity = citation_validity(answer, contexts)

    return {
        "query":             query,
        "answer":            answer,
        "contexts":          contexts,
        "prompt":            prompt,
        "citations":         cited,
        "citation_validity": validity,
    }


def evaluate_tier2(eval_path: str) -> dict:
    """Run Tier 2 citation evaluation over the 30-pair eval set.

    Computes:
      mean_citation_validity  — average citation_validity over all 30 rows
      citation_rate           — fraction of rows that emitted at least one citation
      per_question            — one dict per row with full diagnostics
    """
    import json as _json

    rows = []
    with open(eval_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(_json.loads(line))

    validities  = []
    has_citation = []
    per_question = []

    for i, row in enumerate(rows):
        question   = row["question"]
        difficulty = row["difficulty"]

        result   = rag_pipeline_with_citations(question, k=5)
        validity = result["citation_validity"]
        cited    = result["citations"]

        validities.append(validity)
        has_citation.append(1 if cited else 0)

        per_question.append({
            "row_index":         i,
            "difficulty":        difficulty,
            "question":          question,
            "answer":            result["answer"],
            "citations":         cited,
            "citation_validity": validity,
        })

    mean_validity = sum(validities) / len(validities) if validities else 0.0
    citation_rate = sum(has_citation) / len(has_citation) if has_citation else 0.0

    return {
        "mean_citation_validity": mean_validity,
        "citation_rate":          citation_rate,
        "per_question":           per_question,
    }


# ---------------------------------------------------------------------------
# Tier 3 — Two-Hop RAG (ADDITIVE — does not modify rag_pipeline)
# ---------------------------------------------------------------------------

import re as _re2


def _extract_entity(contexts: list) -> str:
    """Extract a salient entity from the top retrieved context.

    Strategy: take the title of the top result as the second-hop query.
    Titles are short, noun-phrase-like, and directly name the topic —
    making them better second-hop queries than extracting named entities
    from the full answer_text (which requires an NER model).

    Falls back to the first capitalized multi-word phrase in answer_text
    if the title is empty.
    """
    if not contexts:
        return ""

    top = contexts[0]

    # Prefer the title
    title = top.get("title", "").strip()
    if title:
        return title

    # Fallback: first capitalized multi-word phrase in answer_text
    answer_text = top.get("answer_text", "")
    match = _re2.search(r'([A-Z][a-z]+ (?:[A-Z][a-z]+ ?)+)', answer_text)
    if match:
        return match.group(1).strip()

    return ""


def rag_pipeline_two_hop(query: str, k: int = 5) -> dict:
    """Two-hop RAG pipeline.

    Hop 1: retrieve top-k docs for the original query.
    Hop 2: extract an entity from the top result; retrieve top-k docs for
           that entity as a second query.
    Merge: deduplicate and combine hop-1 and hop-2 contexts (hop-1 first),
           keeping at most k unique docs.
    Generate: build prompt and generate answer from merged context.

    Returns the same four keys as rag_pipeline(), plus:
      "entity":      str        — the entity used for hop 2
      "hop1_doc_ids": list[str] — doc_ids from hop 1
      "hop2_doc_ids": list[str] — doc_ids from hop 2
    """
    # Hop 1
    hop1_contexts = retrieve(query, k)
    hop1_ids = [c["doc_id"] for c in hop1_contexts]

    # Extract entity from top hop-1 result
    entity = _extract_entity(hop1_contexts)

    # Hop 2 — only if entity is non-empty and different from the query
    hop2_contexts = []
    hop2_ids      = []
    if entity and entity.lower() != query.lower():
        hop2_contexts = retrieve(entity, k)
        hop2_ids      = [c["doc_id"] for c in hop2_contexts]

    # Merge: hop-1 first, add hop-2 docs not already present, cap at k
    seen = set(hop1_ids)
    merged = list(hop1_contexts)
    for ctx in hop2_contexts:
        if ctx["doc_id"] not in seen and len(merged) < k:
            merged.append(ctx)
            seen.add(ctx["doc_id"])

    # Generate
    prompt = build_prompt(query, merged)
    answer = generate(prompt)

    return {
        "query":        query,
        "answer":       answer,
        "contexts":     merged,
        "prompt":       prompt,
        "entity":       entity,
        "hop1_doc_ids": hop1_ids,
        "hop2_doc_ids": hop2_ids,
    }


# ---------------------------------------------------------------------------
# 5 hand-picked multi-hop questions where single-hop retrieval fails
# ---------------------------------------------------------------------------

MULTIHOP_QUESTIONS = [
    {
        "question": "What design pattern is recommended for handling state transitions in the chess-piece example, and who originally described it?",
        "note": "Requires knowing the pattern name (hop 1) then finding its origin (hop 2).",
    },
    {
        "question": "Which Weaviate vectorizer module is used in the corpus ingestion helper, and what embedding model does it rely on?",
        "note": "Hop 1 finds the vectorizer; hop 2 finds the embedding model details.",
    },
    {
        "question": "What is the recommended way to squash commits in git, and which Dijkstra paper influenced the design of that workflow?",
        "note": "Hop 1 retrieves the git rebase answer; hop 2 looks up Dijkstra paper.",
    },
    {
        "question": "Which Android tool is used to flash Sony Ericsson Xperia devices, and what version is recommended for that tool?",
        "note": "Hop 1 finds the tool name; hop 2 finds the recommended version.",
    },
    {
        "question": "What exception class is thrown for unrecognized enum values in the chess example, and what Java keyword is used to define it?",
        "note": "Hop 1 finds the exception class name; hop 2 finds the keyword.",
    },
]


def evaluate_tier3() -> dict:
    """Run single-hop vs two-hop on the 5 multi-hop questions.

    Returns a list of comparison dicts, one per question.
    """
    results = []

    for item in MULTIHOP_QUESTIONS:
        question = item["question"]

        # Single-hop (canonical)
        single = rag_pipeline(question)
        single_grd = groundedness_score(single["answer"], single["contexts"])

        # Two-hop
        two = rag_pipeline_two_hop(question)
        two_grd = groundedness_score(two["answer"], two["contexts"])

        results.append({
            "question":          question,
            "note":              item["note"],
            "single_hop_answer": single["answer"],
            "single_hop_grd":    round(single_grd, 3),
            "two_hop_answer":    two["answer"],
            "two_hop_grd":       round(two_grd, 3),
            "entity_used":       two["entity"],
            "hop2_added_docs":   [
                d for d in two["hop2_doc_ids"]
                if d not in two["hop1_doc_ids"]
            ],
        })

    return results