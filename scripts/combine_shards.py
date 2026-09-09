"""Combines eval SHARDS (scripts/run_full_experiment.py --num-shards N, each
with a different --shard-index) - produced when splitting one checkpoint's
eval across several GPUs/processes - into the same `<tag>_eval_results.json`
/ `<tag>_generations.json` format the non-sharded path writes, so
scripts/select_best_checkpoint.py (or scripts/combine_results.py, for the
plain single-checkpoint/all-3-benchmark case) can be used unchanged afterwards.

--checkpoint-step and --benchmarks must match exactly what the shards were
run with (run_full_experiment.py's --checkpoint-path .../checkpoint_step<N>
and --eval-benchmarks): those two values are folded into the shard filenames
by infer_step_suffix/bench_suffix_for there, and must be reconstructed
identically here to find the right files.

Usage (matches run_full_experiment.py's best-of-N-checkpoint docstring
example - one benchmark at a time, one checkpoint step at a time):
    python scripts/combine_shards.py --output-dir results_tropic_seed0 --tag tropic_p \\
        --num-shards 4 --checkpoint-step 40 --benchmarks hmmt25

Or, for the older all-3-benchmarks-at-once / step-100-only case (no
--checkpoint-step, no --benchmarks needed - both default to "no suffix"):
    python scripts/combine_shards.py --output-dir results_tropic_seed0 --tag tropic_p --num-shards 4
"""
import argparse
import json
from pathlib import Path

ALL_BENCHMARKS = {"aime24", "aime25", "hmmt25"}

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", required=True, help="Same --output-dir the shards were run with.")
parser.add_argument("--tag", required=True, choices=["tropic_p", "tropic_g", "opsd"])
parser.add_argument("--num-shards", type=int, required=True)
parser.add_argument("--checkpoint-step", type=int, default=None,
                     help="Checkpoint step these shards evaluated (e.g. 20/40/60/80/100) - must "
                          "match the step in the --checkpoint-path the shards were run with. Omit "
                          "only for the legacy no---skip-train path.")
parser.add_argument("--benchmarks", nargs="+", default=["aime24", "aime25", "hmmt25"],
                     choices=["aime24", "aime25", "hmmt25"],
                     help="Must match the --eval-benchmarks the shards were run with. Defaults to "
                          "all 3 (no filename suffix); pass the same subset the shards used "
                          "otherwise (e.g. a single benchmark, for the per-benchmark 4-GPU workflow).")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / args.output_dir

step_suffix = f"_step{args.checkpoint_step}" if args.checkpoint_step is not None else ""
bench_suffix = "" if set(args.benchmarks) == ALL_BENCHMARKS else "_" + "-".join(sorted(args.benchmarks))
base_tag = f"{args.tag}{step_suffix}{bench_suffix}"


def load_shard(i):
    path = RESULTS_DIR / f"{base_tag}_shard{i}of{args.num_shards}_generations.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - has shard {i} finished yet?")
    return json.loads(path.read_text())


shards = [load_shard(i) for i in range(args.num_shards)]

# All shards share the same benchmark set - merge per-benchmark problem
# lists/golds/generations back together (order doesn't matter for scoring).
benchmarks = shards[0].keys()
merged_generations = {}
for bench in benchmarks:
    problem_ids, golds, generations = [], [], []
    for shard in shards:
        problem_ids.extend(shard[bench]["problem_ids"])
        golds.extend(shard[bench]["golds"])
        generations.extend(shard[bench]["generations"])
    merged_generations[bench] = {"problem_ids": problem_ids, "golds": golds, "generations": generations}

(RESULTS_DIR / f"{base_tag}_generations.json").write_text(json.dumps(merged_generations, indent=2))

# Now score the merged set exactly like the non-sharded path does.
import sys
sys.path.insert(0, str(ROOT))
from tropic.eval import score_generations

results = {}
for bench, data in merged_generations.items():
    res = score_generations(bench, data["generations"], data["golds"])
    results[bench] = {"avg_at_k": res.avg_at_k, "pass_at_k": res.pass_at_k, "k": res.k}
    print(f"{bench}: avg@{res.k}={res.avg_at_k:.3f} pass@{res.k}={res.pass_at_k:.3f} "
          f"({len(data['problem_ids'])} problems total across {args.num_shards} shards)")

(RESULTS_DIR / f"{base_tag}_eval_results.json").write_text(json.dumps(results, indent=2))
print(f"\nMerged {args.num_shards} shards -> {RESULTS_DIR}/{base_tag}_eval_results.json "
      f"and {RESULTS_DIR}/{base_tag}_generations.json")
