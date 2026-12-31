"""The closed-book baseline: the LLM answers every question from its own knowledge, without tools.

    python benchmarks/trqa/closed_book.py --questions work/data/trqa/questions.tsv \\
        --out work/runs/trqa-closed-book/runs --model MiniMaxAI/MiniMax-M2.5 --llm http://127.0.0.1:8000/v1

Same question file, answer format and sampling as the agent, so score.py reads both.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = """
You are a research assistant. Answer the given question from your own knowledge; you have no search engine or other tools.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()  # noqa: E501
THINK = re.compile(r"<think>.*?(</think>|$)", re.S)


def main() -> None:
    from openai import OpenAI

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="MiniMaxAI/MiniMax-M2.5")
    p.add_argument("--llm", default="http://127.0.0.1:8000/v1")
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key="EMPTY", base_url=args.llm, timeout=3600)
    rows = [line.rstrip("\n").split("\t", 1) for line in args.questions.open(encoding="utf-8")]

    def answer(row: list[str]) -> None:
        qid, question = row
        reply = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": PROMPT.format(Question=question)}],
            max_tokens=32768,
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 40},
        )
        text = THINK.sub("", reply.choices[0].message.content or "").strip()
        step = {"type": "output_text", "tool_name": None, "arguments": None, "output": text}
        run = {"query_id": qid, "status": "completed", "retrieved_docids": [], "result": [step]}
        (args.out / f"run_{qid}.json").write_text(json.dumps(run, indent=1))

    todo = [row for row in rows if not (args.out / f"run_{row[0]}.json").exists()]
    with ThreadPoolExecutor(args.threads) as pool:
        list(pool.map(answer, todo))
    print(f"[closed-book] {len(rows)} questions answered -> {args.out}")


if __name__ == "__main__":
    main()
