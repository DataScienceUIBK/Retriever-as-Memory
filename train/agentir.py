"""The training split `agentir`: the public data of AgentIR (arXiv 2603.04384, Apache-2.0) in the layout of
train/data.py.

    python -m train.agentir --out work/data/my-data/agentir

5,238 searches of a deep-research agent on 250 questions. Each one has the agent's reasoning and query, one positive
and seven hard negatives, chosen by an LLM from the top 50 results of a first retriever.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    source = hf_hub_download(
        "Tevatron/AgentIR-data",
        "webshaper_train.jsonl",
        repo_type="dataset",
        revision="49de17cf11ba1ea4c5ae7699e2d146ca5d4ab6f2",
    )
    rows = [json.loads(line) for line in open(source)]
    data = {"query": [r["query"] for r in rows], "positive": [r["positive_passages"][0]["text"] for r in rows]}
    for i in range(7):
        data[f"negative_{i}"] = [r["negative_passages"][i]["text"] for r in rows]
    args.out.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict(data).to_parquet(args.out / "train-00000-of-00001.parquet")
    print(f"[agentir] {len(rows):,} examples -> {args.out}")


if __name__ == "__main__":
    main()
