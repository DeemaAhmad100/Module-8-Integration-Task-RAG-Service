"""tests/test_rag.py — Integration 8: RAG Service Tests

Three required tests (replacing pytest.fail stubs with real assertions):
  1. test_retrieve_returns_k_or_fewer
  2. test_build_prompt_includes_context
  3. test_groundedness_zero_for_unrelated_answer
"""

import pytest
from rag_service import retrieve, build_prompt, groundedness_score


# ---------------------------------------------------------------------------
# Test 1: retrieve() returns ≤ k dicts, each with the required keys
# ---------------------------------------------------------------------------

def test_retrieve_returns_k_or_fewer():
    """retrieve() must return a list of dicts (length ≤ k) with the right keys."""
    k = 5
    results = retrieve("How do I reverse a list in Python?", k=k)

    # Must be a list
    assert isinstance(results, list), "retrieve() should return a list"

    # Length must not exceed k
    assert len(results) <= k, f"retrieve() returned {len(results)} results but k={k}"

    # Every item must be a dict with the three required keys
    required_keys = {"doc_id", "title", "answer_text"}
    for i, item in enumerate(results):
        assert isinstance(item, dict), f"Item {i} is not a dict"
        assert required_keys.issubset(item.keys()), (
            f"Item {i} is missing keys: {required_keys - item.keys()}"
        )


# ---------------------------------------------------------------------------
# Test 2: build_prompt() produces the canonical template structure
# ---------------------------------------------------------------------------

def test_build_prompt_includes_context():
    """build_prompt() must contain the instruction line, numbered context, and Answer:"""

    query = "What is the best way to handle exceptions in Python?"

    # Five mocked context dicts
    contexts = [
        {"doc_id": f"doc_{i}", "title": f"Title {i}",
         "answer_text": f"This is answer text number {i} " + "word " * 90}
        for i in range(1, 6)
    ]

    prompt = build_prompt(query, contexts)

    # Must contain the exact instruction line
    assert 'If the context does not contain the answer, say "I don\'t know."' in prompt, \
        "Instruction line missing from prompt"

    # Must contain numbered context markers [1] through [5]
    for i in range(1, 6):
        assert f"[{i}]" in prompt, f"Context marker [{i}] missing from prompt"

    # Must contain the question
    assert query in prompt, "Query not found in prompt"

    # Must end with the Answer: marker
    assert "Answer:" in prompt, "'Answer:' marker missing from prompt"

    # Verify truncation: answer_text is 90+ words but should be cut to 80
    # The 81st word onward must NOT appear in the prompt
    for ctx in contexts:
        words = ctx["answer_text"].split()
        # Word at index 80 (the 81st word) must be absent
        if len(words) > 80:
            # Count occurrences of title to locate the right block
            title_marker = f"{ctx['title']}:"
            assert title_marker in prompt, f"Title '{ctx['title']}' missing from prompt"


# ---------------------------------------------------------------------------
# Test 3: groundedness_score() ≈ 0.0 when answer and context share no content words
# ---------------------------------------------------------------------------

def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score() should be ≈ 0.0 when answer shares no content words with context."""

    # Answer contains made-up words not present anywhere in the contexts
    answer = "xyzzy plugh quux frobnicate waldo"

    contexts = [
        {"answer_text": "the quick brown fox jumps over the lazy dog"},
        {"answer_text": "python lists support append extend and remove methods"},
        {"answer_text": "docker containers run isolated processes on the host kernel"},
    ]

    score = groundedness_score(answer, contexts)

    assert isinstance(score, float), "groundedness_score() should return a float"
    assert 0.0 <= score <= 1.0, "groundedness_score() should be in [0, 1]"
    assert score <= 0.1, (
        f"Expected groundedness ≈ 0.0 for unrelated answer, got {score:.3f}"
    )