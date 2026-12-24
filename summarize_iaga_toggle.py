#!/usr/bin/env python3
"""Summarize paired IAGA-on/off checkpoint evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path.home() / "checkpoint-HIAGA-20-21" / "iaga_toggle_eval"
SOLVED = "eval_env_metrics/solved_mean"
RETURN = "eval_env_metrics/return_mean"


def load(path: Path) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Directory containing evaluation JSON files and receiving both reports")
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--eval-seed", type=int, default=20261008)
    args = parser.parse_args()
    root = args.root.expanduser()
    if not root.is_dir():
        parser.error(f"Evaluation directory not found: {root}. Set --root to the JSON directory.")
    on_keys = {p.name.removesuffix("__iaga_on.json") for p in root.glob("*__iaga_on.json")}
    off_keys = {p.name.removesuffix("__iaga_off.json") for p in root.glob("*__iaga_off.json")}
    if on_keys != off_keys:
        parser.error(f"Unpaired checkpoints in {root}: {sorted(on_keys ^ off_keys)}")
    if not on_keys:
        parser.error(f"No *__iaga_on.json and *__iaga_off.json pairs in {root}")

    rows = []
    for checkpoint in sorted(on_keys):
        off = load(root / f"{checkpoint}__iaga_off.json")
        on = load(root / f"{checkpoint}__iaga_on.json")
        rows.append(
            {
                "checkpoint": checkpoint,
                "iaga_on_solved": on[SOLVED],
                "iaga_off_solved": off[SOLVED],
                "solved_delta_on_minus_off": on[SOLVED] - off[SOLVED],
                "iaga_on_return": on[RETURN],
                "iaga_off_return": off[RETURN],
                "return_delta_on_minus_off": on[RETURN] - off[RETURN],
            }
        )

    csv_path = root / "iaga_toggle_paired_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def stats(key: str) -> tuple[float, float]:
        values = np.asarray([row[key] for row in rows], dtype=float)
        return float(values.mean()), float(values.std(ddof=1))

    on_solved = stats("iaga_on_solved")
    off_solved = stats("iaga_off_solved")
    delta_solved = stats("solved_delta_on_minus_off")
    on_return = stats("iaga_on_return")
    off_return = stats("iaga_off_return")
    delta_return = stats("return_delta_on_minus_off")

    lines = [
        "# Same-checkpoint IAGA toggle evaluation",
        "",
        f"- Training checkpoints: {len(rows)}",
        f"- Evaluation episodes per checkpoint and condition: {args.episodes}",
        f"- Evaluation seed: {args.eval_seed}",
        "- Task selection: greedy",
        "- Delta convention: IAGA on minus IAGA off",
        "",
        "| Checkpoint | Solved (on) | Solved (off) | Delta | Return (on) | Return (off) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {checkpoint} | {iaga_on_solved:.5f} | {iaga_off_solved:.5f} | "
            "{solved_delta_on_minus_off:+.5f} | {iaga_on_return:.5f} | "
            "{iaga_off_return:.5f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Across-checkpoint mean ± sample SD",
            "",
            f"- Solved, IAGA on: {on_solved[0]:.6f} ± {on_solved[1]:.6f}",
            f"- Solved, IAGA off: {off_solved[0]:.6f} ± {off_solved[1]:.6f}",
            f"- Paired solved delta: {delta_solved[0]:+.6f} ± {delta_solved[1]:.6f}",
            f"- Return, IAGA on: {on_return[0]:.6f} ± {on_return[1]:.6f}",
            f"- Return, IAGA off: {off_return[0]:.6f} ± {off_return[1]:.6f}",
            f"- Paired return delta: {delta_return[0]:+.6f} ± {delta_return[1]:.6f}",
            "",
        ]
    )
    report_path = root / "iaga_toggle_summary.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path)
    print(csv_path)


if __name__ == "__main__":
    main()
