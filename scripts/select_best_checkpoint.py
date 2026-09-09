"""Picks the best-scoring checkpoint PER BENCHMARK, matching OPSD's own
reported evaluation protocol: "we evaluate checkpoints every 20 steps up to
100 steps and report the best score" (per user's citation of OPSD's own
paper/README - note this differs from their public train script's
--save_steps 25 default; run_full_experiment.py now saves checkpoints at the
union of both cadences, 20/25/40/50/60/75/80/100, so nothing needed
retraining to support this).

Scans <output-dir>/<tag>_step<N>[_<benchmarks>]_eval_results.json for every
step N (produced by run_full_experiment.py --skip-train --checkpoint-path
.../checkpoint_step<N>, after scripts/combine_shards.py has merged that
checkpoint's shards, if it was sharded) and, independently per benchmark,
takes the checkpoint with the highest avg_at_k. Files from different
--eval-benchmarks subsets at the SAME step (e.g. one run per benchmark, per
the 4-GPU-per-benchmark workflow) are merged together automatically - each
file's own JSON keys say which benchmark(s) it covers, so the benchmark
name(s) baked into the filename don't need to be re-parsed here.

NOTE: since there's no held-out validation split in this setup, "best" is
selected on the SAME eval set being reported - this is optimistic relative to
a true train/val split, but mirrors the OPSD language literally as requested.

Usage:
    python scripts/select_best_checkpoint.py --output-dir results_tropic_seed0 --tag tropic_p
"""
import argparse
import json
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", required=True)
parser.add_argument("--tag", required=True, choices=["tropic_p", "tropic_g", "opsd"])
parser.add_argument("--steps", type=int, nargs="+", default=[20, 40, 60, 80, 100],
                     help="Checkpoint steps to consider (defaults to OPSD's reported eval cadence).")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / args.output_dir

FILE_RE = re.compile(rf"^{re.escape(args.tag)}_step(\d+)(?:_.+)?_eval_results\.json$")

# step -> {benchmark: {avg_at_k, pass_at_k, k}} - merged across however many
# separate benchmark-subset files exist for that step.
per_step = {}
for path in RESULTS_DIR.glob(f"{args.tag}_step*_eval_results.json"):
    m = FILE_RE.match(path.name)
    if not m:
        continue
    step = int(m.group(1))
    if step not in args.steps:
        continue
    data = json.loads(path.read_text())
    per_step.setdefault(step, {}).update(data)

if not per_step:
    raise SystemExit(
        f"no {args.tag}_step*_eval_results.json files found under {RESULTS_DIR} - "
        f"did you run eval (+ scripts/combine_shards.py, if sharded) for each checkpoint yet?"
    )

missing_steps = sorted(set(args.steps) - set(per_step))
if missing_steps:
    print(f"WARNING: no results found yet for steps {missing_steps} - "
          f"best-score selection below only covers steps {sorted(per_step)}.")

all_benchmarks = sorted({b for scores in per_step.values() for b in scores})
best = {}
for bench in all_benchmarks:
    candidates = [(step, scores[bench]["avg_at_k"]) for step, scores in per_step.items() if bench in scores]
    best_step, best_score = max(candidates, key=lambda x: x[1])
    best[bench] = {
        "best_step": best_step,
        "avg_at_k": best_score,
        "all_steps": {str(step): score for step, score in sorted(candidates)},
    }
    steps_str = ", ".join(f"{s}:{v:.3f}" for s, v in sorted(candidates))
    print(f"{bench}: best avg@k={best_score:.3f} at step={best_step}  (all steps: {steps_str})")

(RESULTS_DIR / f"{args.tag}_best_eval_results.json").write_text(json.dumps(best, indent=2))
print(f"\nSaved -> {RESULTS_DIR}/{args.tag}_best_eval_results.json")
