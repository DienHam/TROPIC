"""Benchmarks and grading: avg@k and pass@k on AIME 2025, AIME 2026 and HMMT February 2025 (30 problems each).

The last \\boxed{} answer of a response is compared with the reference answer by Math-Verify, with an exact
string/integer comparison as fallback. Set TROPIC_EVAL_DATA_DIR to read the benchmarks from local copies
(one sub-folder per benchmark name).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from datasets import load_dataset

try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
    from math_verify.errors import TimeoutException as _MathVerifyTimeoutException
    _HAS_MATH_VERIFY = True
except ImportError:
    _HAS_MATH_VERIFY = False

    class _MathVerifyTimeoutException(BaseException):
        pass

BENCHMARKS = {
    "aime24": ("HuggingFaceH4/aime_2024", "train"),
    "aime25": ("yentinglin/aime_2025", "train"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train"),
    "aime26": ("MathArena/aime_2026", "train"),
}


@dataclass
class EvalProblem:
    """One benchmark problem."""

    benchmark: str
    problem_id: str
    problem: str
    answer: str


def load_benchmark(name: str, num_problems: int | None = None) -> list[EvalProblem]:
    """The first `num_problems` problems of a benchmark."""
    if name not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {name!r}, expected one of {list(BENCHMARKS)}")
    path, split = BENCHMARKS[name]
    eval_data_dir = os.environ.get("TROPIC_EVAL_DATA_DIR")
    if eval_data_dir:
        path = f"{eval_data_dir}/{name}"
    ds = load_dataset(path, split=split)
    if num_problems is not None:
        ds = ds.select(range(min(num_problems, len(ds))))
    problems = []
    for i, row in enumerate(ds):
        pid = str(row.get("id") or row.get("problem_idx") or i)
        problems.append(EvalProblem(benchmark=name, problem_id=pid, problem=row["problem"], answer=str(row["answer"])))
    return problems


_BOXED_RE = re.compile(r"\\boxed\{")


def extract_boxed_answer(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces; None if there is none."""
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _normalize_answer(ans: str) -> str:
    return ans.replace("$", "").replace(" ", "").replace("\\!", "").replace(",", "").strip().lstrip("+")


def _string_fallback_grade(pred: str, gold: str) -> bool:
    pred_norm = pred.replace("$", "").replace(" ", "").lower().strip()
    gold_norm = gold.replace("$", "").replace(" ", "").lower().strip()
    if pred_norm == gold_norm:
        return True
    try:
        return int(_normalize_answer(pred)) == int(_normalize_answer(gold))
    except ValueError:
        return False


def grade(predicted_text: str, gold_answer: str) -> bool:
    """Whether the last boxed answer of a response equals the reference answer."""
    predicted = extract_boxed_answer(predicted_text)
    if predicted is None:
        return False

    if _HAS_MATH_VERIFY:
        try:
            pred_wrapped = predicted if "$" in predicted else f"${predicted}$"
            gold_wrapped = gold_answer if "$" in gold_answer else f"${gold_answer}$"
            pred_parsed = _mv_parse(pred_wrapped, fallback_mode="no_fallback")
            gold_parsed = _mv_parse(gold_wrapped, fallback_mode="no_fallback")
            return bool(_mv_verify(gold_parsed, pred_parsed, timeout_seconds=5, raise_on_error=True))
        except (Exception, _MathVerifyTimeoutException):
            return _string_fallback_grade(predicted, gold_answer)
    return _string_fallback_grade(predicted, gold_answer)


@dataclass
class BenchmarkResult:
    """avg@k: fraction of correct samples; pass@k: fraction of problems with at least one correct sample."""

    benchmark: str
    num_problems: int
    k: int
    avg_at_k: float
    pass_at_k: float
    per_problem_correct_fraction: list[float] = field(default_factory=list)


def score_generations(benchmark: str, generations: list[list[str]], golds: list[str]) -> BenchmarkResult:
    """Grade k samples per problem."""
    assert len(generations) == len(golds)
    k = len(generations[0]) if generations else 0
    total_correct = 0
    total_gen = 0
    pass_count = 0
    per_problem = []
    for gens, gold in zip(generations, golds):
        correct_flags = [grade(g, gold) for g in gens]
        n_correct = sum(correct_flags)
        total_correct += n_correct
        total_gen += len(gens)
        pass_count += int(n_correct > 0)
        per_problem.append(n_correct / len(gens) if gens else 0.0)
    return BenchmarkResult(
        benchmark=benchmark,
        num_problems=len(generations),
        k=k,
        avg_at_k=total_correct / total_gen if total_gen else 0.0,
        pass_at_k=pass_count / len(generations) if generations else 0.0,
        per_problem_correct_fraction=per_problem,
    )
