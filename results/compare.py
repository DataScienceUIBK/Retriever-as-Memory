"""Accuracy of every run, or two runs question by question, from the released decisions of the judges.

python results/compare.py                                              # all runs
python results/compare.py qwen-32k_ram_pair2 qwen-32k_plain_pair2      # one run against another
python results/compare.py --judge qwen3.5-27b ...                      # the judge of CLM; default: the leaderboard's
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def decisions(judge: str = "qwen3-32b") -> dict[str, dict[str, bool]]:
    """{run: {query id: judged correct}} on BrowseComp-Plus."""
    with (HERE / f"browsecomp_plus_per_question_{judge}.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {run: {r["query_id"]: r[run] == "1" for r in rows} for run in rows[0] if run != "query_id"}


def accuracy(correct: dict[str, bool]) -> float:
    return 100 * sum(correct.values()) / len(correct)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="none, or two run names")
    p.add_argument("--judge", choices=("qwen3-32b", "qwen3.5-27b"), default="qwen3-32b")
    args = p.parse_args()
    data = decisions(args.judge)
    if len(args.runs) != 2:
        for run, correct in data.items():
            print(f"{run:<42} {accuracy(correct):6.2f}")
        return
    a, b = (data[run] for run in args.runs)
    only_a, only_b = (sum(x[q] and not y[q] for q in x) for x, y in ((a, b), (b, a)))
    print(f"{args.runs[0]}: {accuracy(a):.2f}   {args.runs[1]}: {accuracy(b):.2f}   ({len(a)} questions)")
    print(f"only {args.runs[0]} is right: {only_a};  only {args.runs[1]} is right: {only_b}")


if __name__ == "__main__":
    main()
