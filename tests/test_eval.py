"""Grading logic for AIME24/AIME25/HMMT25 - pure functions, no GPU needed."""
from __future__ import annotations

from tropic.eval import extract_boxed_answer, grade, load_benchmark, score_generations


def test_extract_boxed_answer_basic():
    assert extract_boxed_answer("blah \\boxed{42} blah") == "42"


def test_extract_boxed_answer_takes_last_occurrence():
    text = "First I think \\boxed{17}, no wait, the answer is \\boxed{204}."
    assert extract_boxed_answer(text) == "204"


def test_extract_boxed_answer_handles_nested_braces():
    assert extract_boxed_answer("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"


def test_extract_boxed_answer_none_when_missing():
    assert extract_boxed_answer("no boxed answer here") is None


def test_extract_boxed_answer_none_when_unbalanced():
    assert extract_boxed_answer("\\boxed{42") is None


def test_grade_matches_normalized_forms():
    assert grade("the answer is \\boxed{204}", "204")
    assert grade("the answer is \\boxed{ 204 }", "204")
    assert grade("the answer is \\boxed{$204$}", "204")
    assert grade("the answer is \\boxed{070}", "70")
    assert not grade("the answer is \\boxed{205}", "204")
    assert not grade("no boxed answer", "204")


def test_score_generations_matches_definitions():
    generations = [
        ["\\boxed{1}", "\\boxed{2}", "\\boxed{1}"],  # gold=1 -> 2/3 correct
        ["\\boxed{9}", "\\boxed{9}", "\\boxed{9}"],  # gold=5 -> 0/3 correct
    ]
    golds = ["1", "5"]
    result = score_generations("toy", generations, golds)
    assert result.k == 3
    assert result.num_problems == 2
    assert abs(result.avg_at_k - (2 + 0) / 6) < 1e-9
    assert abs(result.pass_at_k - 0.5) < 1e-9  # only problem 0 has >=1 correct


# --- live dataset smoke checks (network required; skip gracefully if offline) ---


def _load_or_skip(name):
    try:
        return load_benchmark(name, num_problems=3)
    except Exception as e:  # pragma: no cover - environment dependent
        import pytest

        pytest.skip(f"could not load {name} (offline?): {e}")


def test_aime24_schema_and_grading_against_real_answer():
    problems = _load_or_skip("aime24")
    assert len(problems) == 3
    p = problems[0]
    assert p.answer.isdigit() or p.answer.lstrip("-").isdigit()
    assert grade(f"reasoning... \\boxed{{{p.answer}}}", p.answer)


def test_aime25_schema():
    problems = _load_or_skip("aime25")
    assert len(problems) == 3
    assert all(p.problem for p in problems)


def test_hmmt25_schema():
    problems = _load_or_skip("hmmt25")
    assert len(problems) == 3
    assert all(p.problem for p in problems)
