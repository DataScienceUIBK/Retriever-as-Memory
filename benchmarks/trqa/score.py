"""Score run files on Total Recall QA with the benchmark's own metrics.

    python benchmarks/trqa/score.py work/runs/trqa-ram/runs --answers work/data/trqa/answers.json

An answer is the "Exact Answer:" line of the last text of a run. Exact match compares the first number in it with
the gold number, both rounded to 3 decimals; soft match accepts a relative error. Entity recall is the share of the
relevant articles that any search of the run returned. A question without a run counts as wrong.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TOLERANCES = (1, 5, 10, 20, 50, 90)  # percent
EXACT_ANSWER = re.compile(r"Exact Answer\s*[:：]\s*\**\s*(.+)", re.I)
# the number pattern and the rounding of c5_task_evaluation/metrics/generation_eval_metrics.py (MIT, Mahta Rafiee)
NUMBER = re.compile(r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\d*\.\d+)")


def number(text) -> float | None:
    match = NUMBER.search(str(text if text is not None else ""))
    try:
        return round(float(match.group(0).replace(",", "")), 3) if match else None
    except ValueError:
        return None


def final_answer(run: dict) -> str | None:
    texts = [s["output"] for s in run.get("result", []) if s.get("type") == "output_text" and s.get("output")]
    found = EXACT_ANSWER.findall(str(texts[-1])) if texts else []
    return found[-1].strip().strip("*").strip() if found else None


def matches(prediction: str | None, gold, tolerance: float = 0) -> bool:
    p, g = number(prediction), number(gold)
    return p is not None and g is not None and abs(p - g) <= tolerance / 100 * abs(g)


def score(runs: Path, answers: dict) -> tuple[dict, dict]:
    """(means in percent, the values of every question)."""
    by_question = {}
    for path in runs.glob("*.json"):
        run = json.loads(path.read_text())
        by_question[str(run["query_id"])] = run
    rows = {}
    for qid, gold in answers.items():
        run = by_question.get(qid, {})
        answer, found = final_answer(run), set(map(str, run.get("retrieved_docids", [])))
        rows[qid] = {
            "exact_match": matches(answer, gold["answer"]),
            **{f"soft_match_{t}": matches(answer, gold["answer"], t) for t in TOLERANCES},
            "entity_recall": len(found & set(gold["entities"])) / len(gold["entities"]),
        }
    keys = next(iter(rows.values()))
    means = {k: round(100 * sum(r[k] for r in rows.values()) / len(rows), 2) for k in keys}
    return {"questions": len(rows), "runs": len(by_question), **means}, rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, help="folder of the run files")
    p.add_argument("--answers", type=Path, required=True, help="answers.json of prepare.py")
    p.add_argument("--out", type=Path, help="write the values of every question to this file")
    args = p.parse_args()
    summary, rows = score(args.runs, json.loads(args.answers.read_text()))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "questions": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
