#!/usr/bin/env python3
"""Summarize paired HIAGA runs and separately trained no-IAGA checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path.home() / "checkpoint-HIAGA-20-21" / "iaga_decomposition_eval_500"
CONDITIONS = ("hiaga_on", "hiaga_off", "no_iaga_trained")
SOLVED = "eval_env_metrics/solved_mean"
RETURN = "eval_env_metrics/return_mean"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))[0]


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return values.mean(), values.std(ddof=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Directory containing evaluation JSON files and receiving both reports")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--parallel-envs", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=20261008)
    args = parser.parse_args()
    root = args.root.expanduser()

    if not root.is_dir():
        parser.error(f"Evaluation directory not found: {root}. Set --root to the JSON directory.")
    rows = []
    for path in sorted(root.glob("*.json")):
        name = path.stem
        for condition in CONDITIONS:
            suffix = f"__{condition}"
            if name.endswith(suffix):
                checkpoint = name.removesuffix(suffix)
                data = load(path)
                rows.append({
                    "condition": condition,
                    "checkpoint": checkpoint,
                    "solved_mean": data[SOLVED],
                    "return_mean": data[RETURN],
                })
                break

    by_condition = {condition: [r for r in rows if r["condition"] == condition]
                    for condition in CONDITIONS}
    for condition, entries in by_condition.items():
        if not entries:
            parser.error(f"Missing *__{condition}.json in {root}")
    on = {r["checkpoint"]: r for r in by_condition["hiaga_on"]}
    off = {r["checkpoint"]: r for r in by_condition["hiaga_off"]}
    if on.keys() != off.keys():
        parser.error(f"Unpaired checkpoints in {root}: {sorted(on.keys() ^ off.keys())}")
    paired_solved = [on[k]["solved_mean"] - off[k]["solved_mean"] for k in sorted(on)]
    paired_return = [on[k]["return_mean"] - off[k]["return_mean"] for k in sorted(on)]

    counts = {key: len(entries) for key, entries in by_condition.items()}
    checkpoint_count = (str(len(on)) if len(set(counts.values())) == 1 else
                        ", ".join(f"{key}={count}" for key, count in counts.items()))
    lines = [
        "# IAGA contribution decomposition (20–21)", "",
        f"- Episodes per checkpoint and condition: {args.episodes}",
        f"- Seeds/checkpoints per condition: {checkpoint_count}",
        f"- Parallel environments per checkpoint: {args.parallel_envs}",
        f"- Evaluation seed: {args.eval_seed}", "",
        "| Condition | Solved mean ± SD | Return mean ± SD |", "|---|---:|---:|",
    ]
    stats = {}
    for condition, condition_rows in by_condition.items():
        solved = mean_sd([r["solved_mean"] for r in condition_rows])
        returns = mean_sd([r["return_mean"] for r in condition_rows])
        stats[condition] = (solved, returns)
        lines.append(f"| {condition} | {solved[0]:.6f} ± {solved[1]:.6f} | {returns[0]:.6f} ± {returns[1]:.6f} |")

    delta_solved = mean_sd(paired_solved)
    delta_return = mean_sd(paired_return)
    lines += ["", "## Same-checkpoint inference contribution (on − off)", "",
              f"- Solved: {delta_solved[0]:+.6f} ± {delta_solved[1]:.6f}",
              f"- Return: {delta_return[0]:+.6f} ± {delta_return[1]:.6f}", "",
              "## Descriptive differences of condition means", "",
              f"- HIAGA-off minus separately trained no-IAGA, solved: {stats['hiaga_off'][0][0] - stats['no_iaga_trained'][0][0]:+.6f}",
              f"- HIAGA-on minus separately trained no-IAGA, solved: {stats['hiaga_on'][0][0] - stats['no_iaga_trained'][0][0]:+.6f}", ""]
    with (root / "decomposition_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (root / "decomposition_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
