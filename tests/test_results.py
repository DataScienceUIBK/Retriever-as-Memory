"""The released tables agree with the released decisions of the judges."""

import csv
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "results"))

from compare import accuracy, decisions


def table(name: str) -> dict[str, dict]:
    with (ROOT / "results" / name).open() as f:
        return {r["run"]: r for r in csv.DictReader(f)}


@pytest.mark.parametrize("judge", ["qwen3-32b", "qwen3.5-27b"])
def test_accuracies(judge):
    rows, column = table("browsecomp_plus.csv"), f"accuracy_{judge.replace('-', '_').replace('.', '_')}"
    judged = decisions(judge)
    assert set(judged) == {run for run, row in rows.items() if row[column]}
    for run, correct in judged.items():
        assert len(correct) == 830
        assert accuracy(correct) == pytest.approx(float(rows[run][column]), abs=0.006), run


def test_total_recall_qa():
    rows = table("total_recall_qa.csv")
    with (ROOT / "results" / "total_recall_qa_per_question.csv").open() as f:
        questions = list(csv.DictReader(f))
    assert len(questions) == 169
    for run, row in rows.items():
        assert 100 * sum(q[run] == "1" for q in questions) / 169 == pytest.approx(float(row["exact_match"]), abs=0.006)


def test_every_run_names_an_existing_configuration():
    for row in table("browsecomp_plus.csv").values():
        config = row["config"]
        assert (ROOT / config if "/" in config else ROOT / "configs" / f"{config}.yaml").exists(), config
        assert re.fullmatch(r"(\w+=\w+( |$))*", row["set"])
