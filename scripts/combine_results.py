"""Combines TROPIC-P and OPSD eval results from separate parallel runs
(scripts/run_full_experiment.py --loss_kind tropic_p/opsd --seed N --output-dir DIR)
into the final comparison table - averaged across seeds (mean +/- std) when
more than one result directory is given per method.

Usage (single seed each):
    python scripts/combine_results.py --tropic-dir results_tropic_seed0 --opsd-dir results_opsd_seed0

Usage (2 seeds each, e.g. 4-GPU parallel run):
    python scripts/combine_results.py \\
        --tropic-dir results_tropic_seed0 results_tropic_seed1 \\
        --opsd-dir results_opsd_seed0 results_opsd_seed1
"""
import argparse
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--tropic-dir", nargs="+", default=["results"])
parser.add_argument("--opsd-dir", nargs="+", default=["results_opsd"])
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent.parent
BENCH_LABELS = {"aime24": "AIME24", "aime25": "AIME25", "hmmt25": "HMMT25"}


def load_eval(dir_name, tag):
    path = ROOT / dir_name / f"{tag}_eval_results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - has that run finished evaluation yet?")
    return json.loads(path.read_text())


def method_row(method, dirs, tag):
    """Averages avg@k across one or more seed directories for this method."""
    per_seed_bench_vals = {}  # bench -> list of values across seeds
    for d in dirs:
        results = load_eval(d, tag)
        for bench, res in results.items():
            per_seed_bench_vals.setdefault(bench, []).append(res["avg_at_k"] * 100.0)

    row = {"Method": method, "n_seeds": len(dirs)}
    bench_means = []
    for bench, vals in per_seed_bench_vals.items():
        label = BENCH_LABELS.get(bench, bench)
        mean = statistics.mean(vals)
        row[label] = mean
        if len(vals) > 1:
            row[f"{label}_std"] = statistics.stdev(vals)
        bench_means.append(mean)
    row["Average"] = sum(bench_means) / len(bench_means)
    return row


rows = [
    method_row("TROPIC-P", args.tropic_dir, "tropic_p"),
    method_row("OPSD", args.opsd_dir, "opsd"),
]

try:
    import pandas as pd
    df = pd.DataFrame(rows).set_index("Method")
    print(df.to_string(float_format=lambda x: f"{x:.2f}"))
    out_csv = ROOT / "results" / "tropic_vs_opsd_combined.csv"
    out_csv.parent.mkdir(exist_ok=True)
    df.to_csv(out_csv)
    print(f"\nSaved to {out_csv}")
except ImportError:
    print(json.dumps(rows, indent=2))
