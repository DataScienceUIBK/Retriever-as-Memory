"""BrowseComp-Plus's standard test of a retriever: gpt-oss-120b (high reasoning) with a search tool as the only tool.

This is the benchmark's own agent (search_agent/oss_client.py, MIT) on the Responses API: its prompt, its tool, 5
results per search, snippets of 512 tokens and at most 100 rounds. Two things are ours, as in the row of RaM-BERT in the
paper's table of retrievers:

  * the search carries the agent's reasoning ("Reasoning: ... Query: ..."), the input of AgentIR and RaM-BERT;
    --plain_query turns it off for other retrievers;
  * three repairs of tool calls that gpt-oss writes in a wrong form under vLLM: a call that comes back as message text,
    a tool name with a trailing control token, and a reply that ends in its reasoning.

    python -m harness.gpt_oss --questions queries.tsv --out work/runs/gpt-oss \
        --llm http://127.0.0.1:8000/v1 --search http://127.0.0.1:8100
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from harness import prompts
from harness.run import read_questions
from harness.tools import RemoteBackend, Tools, qwen_snippets

SEARCH = "local_knowledge_base_retrieval"
CALL_IN_TEXT = re.compile(r"to=functions\.([A-Za-z_]+)")


def tool_definition(k: int) -> dict:
    return {
        "type": "function",
        "name": SEARCH,
        "description": prompts.SEARCH_DESCRIPTION.format(k=k),
        "strict": True,
        "parameters": {
            "type": "object",
            "required": ["user_query"],
            "additionalProperties": False,
            "properties": {
                "user_query": {
                    "type": "string",
                    "description": "Query to search the local knowledge base for relevant information",
                }
            },
        },
    }


def repair_call(item: dict) -> dict:
    """A message that is really a tool call, as a tool call; every other item unchanged."""
    if item.get("type") != "message":
        return item
    text = "".join(str(p.get("text", "")) for p in item.get("content") or [] if isinstance(p, dict))
    if not text or "Exact Answer" in text:
        return item
    match = CALL_IN_TEXT.search(text)
    named = bool(match and match.group(1) == SEARCH)
    if not named and not text.lstrip().startswith("{"):
        return item
    start, arguments = text.find("{", match.end() if named else 0), None
    if start >= 0:
        try:
            arguments, _ = json.JSONDecoder(strict=False).raw_decode(text[start:])
        except ValueError:
            pass
    if isinstance(arguments, dict):
        if not named and "user_query" not in arguments:
            return item
        written = json.dumps(arguments)
    elif named:  # the agent gets the usual error for arguments that are not valid JSON, and goes on
        written = text[start:] if start >= 0 else ""
    else:
        return item
    call_id = uuid.uuid4().hex
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": f"call_{call_id}",
        "name": SEARCH,
        "arguments": written,
        "status": "completed",
    }


def answer(
    client: Any, tools: Tools, model: str, question: str, max_rounds: int = 100, max_output_tokens: int = 10_000
) -> tuple[list, str]:
    """(all items of the conversation, "completed" or "incomplete")."""
    items: list[dict] = [{"role": "user", "content": prompts.QUESTION_SEARCH_ONLY.format(Question=question)}]
    request = {
        "model": model,
        "max_output_tokens": max_output_tokens,
        "tools": [tool_definition(tools.k)],
        "truncation": "auto",
        "reasoning": {"effort": "high", "summary": "detailed"},
    }
    for _ in range(max_rounds):
        try:
            reply = client.responses.create(**request, input=items)
        except Exception as e:
            print(f"[gpt-oss] {str(e)[:200]}", flush=True)
            continue
        output = [repair_call(item) for item in reply.model_dump(mode="python")["output"]]
        items += output
        if output and output[-1]["type"] == "reasoning":
            items.pop()
            continue
        calls = [item for item in output if item["type"] == "function_call"]
        if not calls:
            return items, "completed"
        reasoning = "\n".join(
            " ".join(str(c.get("text", "")) for c in item.get("content") or [])
            for item in output
            if item["type"] == "reasoning"
        )
        for i, call in enumerate(calls):
            call["name"] = call["name"].split("<|")[0].strip().removeprefix("functions.")
            try:
                arguments = json.loads(call["arguments"])
                if call["name"] != SEARCH:
                    raise ValueError(f"Unknown tool: {call['name']}")
                result = tools.run("search", {"query": arguments["user_query"]}, reasoning, first_call=i == 0)
            except Exception as e:
                result = f"Error executing {call['name']}: {e}"
            items.append({"type": "function_call_output", "call_id": call["call_id"], "output": result})
    return items, "incomplete"


def record(items: list[dict], status: str, question_id: str, model: str) -> dict:
    """The run file of BrowseComp-Plus for one conversation."""
    outputs = {i["call_id"]: i["output"] for i in items if i.get("type") == "function_call_output"}
    steps, searches, docids = [], 0, {}
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            output = outputs.get(item["call_id"])
            steps.append(
                {"type": "tool_call", "tool_name": item["name"], "arguments": item["arguments"], "output": output}
            )
            if output and output.startswith("["):
                searches += 1
                docids.update({h["docid"]: None for h in json.loads(output)})
        elif kind == "reasoning":
            texts = item.get("summary") or [
                t for t in (str(p.get("text", "")).strip() for p in item.get("content") or []) if t
            ]
            steps.append({"type": "reasoning", "tool_name": None, "arguments": None, "output": texts})
        elif kind == "message":
            text = "\n".join(
                str(p.get("text", ""))
                for p in item.get("content") or []
                if p.get("type") == "output_text" and p.get("text")
            ).strip()
            if text:
                steps.append({"type": "output_text", "tool_name": None, "arguments": None, "output": text})
    return {
        "metadata": {"model": model, "reasoning": {"effort": "high"}},
        "query_id": question_id,
        "tool_call_counts": {"search": searches},
        "status": status,
        "retrieved_docids": list(docids),
        "result": steps,
    }


def main() -> None:
    from openai import OpenAI

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", required=True, help="a file with `id <TAB> question` lines")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("--llm", default="http://127.0.0.1:8000/v1")
    p.add_argument("--search", default="http://127.0.0.1:8100", help="start the server with --plain_snippets")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--plain_query", action="store_true", help="send the query without the agent's reasoning")
    p.add_argument("--threads", type=int, default=32)
    args = p.parse_args()
    out, client = Path(args.out), OpenAI(base_url=args.llm, api_key="EMPTY", timeout=3600)
    out.mkdir(parents=True, exist_ok=True)
    tools = Tools(
        RemoteBackend(args.search),
        k=args.k,
        get_document=False,
        reasoning_in_query=not args.plain_query,
        snippet=qwen_snippets(),
    )
    todo = [(qid, text) for qid, text in read_questions(args.questions) if not (out / f"run_{qid}.json").exists()]
    print(f"[gpt-oss] {len(todo)} open questions -> {out}", flush=True)

    def one(row: tuple[str, str]) -> None:
        items, status = answer(client, tools, args.model, row[1])
        (out / f"run_{row[0]}.json").write_text(
            json.dumps(record(items, status, row[0], args.model), indent=2, ensure_ascii=False)
        )

    with ThreadPoolExecutor(args.threads) as pool:
        for n, _ in enumerate(pool.map(one, todo), 1):
            if n % 10 == 0:
                print(f"[gpt-oss] {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
