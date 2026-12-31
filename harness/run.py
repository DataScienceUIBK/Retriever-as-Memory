"""Run the agent on one question, or on a file of questions.

    python -m harness.run --config configs/qwen3.6-27b_32k.yaml \
        --llm http://127.0.0.1:8000/v1 --search http://127.0.0.1:8100 "Which museum was founded in the year of ...?"

    python -m harness.run --config configs/qwen3.6-27b_32k.yaml --questions questions.tsv --out work/runs/my-run

A question file has one question per line, `id <TAB> question`. Every question becomes one file OUT/run_<id>.json in the
format of BrowseComp-Plus's run files, so the benchmark's judge reads them as they are. Questions that have a file are
skipped, so an interrupted run goes on where it stopped. `--llm` and `--search` take several servers, separated by
commas; questions and searches are spread over them. `--set policy=plain recall=false` changes single settings.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from harness.agent import AgentConfig, Run, SearchAgent
from harness.tools import RemoteBackend, Tools, qwen_snippets


def load_config(path: str | Path, changes: list[str] = ()) -> tuple[dict, dict]:
    """(agent settings, tool settings) of a YAML file, with `name=value` changes."""
    config = yaml.safe_load(Path(path).read_text())
    agent, tools = dict(config["agent"]), dict(config.get("tools") or {})
    names = {f.name for f in dataclasses.fields(AgentConfig)}
    for change in changes:
        name, _, value = change.partition("=")
        (agent if name in names else tools)[name] = yaml.safe_load(value)
    return agent, tools


def build_agents(agent: dict, tools: dict, llm_urls: list[str], search_urls: str, listener=None) -> list[SearchAgent]:
    """One agent per LLM server; all of them share the tools."""
    from openai import OpenAI

    tools = dict(tools)
    snippet_tokens = tools.pop("snippet_tokens", 512)
    toolbox = Tools(RemoteBackend(search_urls), snippet=qwen_snippets(snippet_tokens), **tools)
    key = os.environ.get("OPENAI_API_KEY", "EMPTY")
    return [
        SearchAgent(OpenAI(base_url=url, api_key=key, timeout=3600), toolbox, AgentConfig(**agent), listener)
        for url in llm_urls
    ]


def record(run: Run, question_id: str, config: AgentConfig) -> dict[str, Any]:
    """The run file: BrowseComp-Plus's fields, and `events` with the resets and what they restored."""
    counts: dict[str, int] = {}
    docids: dict[str, None] = {}
    for call in run.tool_calls:
        counts[call["tool_name"]] = counts.get(call["tool_name"], 0) + 1
        if call["tool_name"] == "search" and call["output"].startswith("["):
            docids.update({h["docid"]: None for h in json.loads(call["output"])})
    usage = {
        "input_tokens": run.usage["prompt_tokens"],
        "output_tokens": run.usage["completion_tokens"],
        "total_tokens": run.usage["total_tokens"],
        "llm_calls": run.usage["llm_calls"],
    }
    return {
        "metadata": {"model": config.model, "config": dataclasses.asdict(config)},
        "query_id": question_id,
        "tool_call_counts": counts,
        "usage": usage,
        "status": run.status,
        "retrieved_docids": list(docids),
        "result": run.steps,
        "events": run.events,
    }


def read_questions(path: str | Path) -> list[tuple[str, str]]:
    rows = [line.rstrip("\n").split("\t", 1) for line in Path(path).open(encoding="utf-8") if "\t" in line]
    return [(qid.strip(), text.strip()) for qid, text in rows]


def run_file(agents: list[SearchAgent], questions: list[tuple[str, str]], out: Path, threads: int) -> int:
    """Answers all open questions; returns the number of failed ones."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [(qid, text) for qid, text in questions if not (out / f"run_{qid}.json").exists()]
    print(f"[run] {len(todo)} questions, {len(questions) - len(todo)} done before -> {out}", flush=True)

    def answer(i: int, qid: str, text: str) -> str:
        agent = agents[i % len(agents)]
        run = agent.run(text)
        path = out / f"run_{qid}.json"
        path.with_suffix(".part").write_text(json.dumps(record(run, qid, agent.config), indent=2, ensure_ascii=False))
        path.with_suffix(".part").rename(path)
        return run.status

    start, done, failed, completed = time.time(), 0, 0, 0
    with ThreadPoolExecutor(threads) as pool:
        futures = {pool.submit(answer, i, qid, text): qid for i, (qid, text) in enumerate(todo)}
        for future in as_completed(futures):
            done += 1
            try:
                completed += future.result() == "completed"
            except Exception as e:
                failed += 1
                print(f"[run] question {futures[future]} failed: {e!r}", flush=True)
            if done % 10 == 0 or done == len(todo):
                print(
                    f"[run] {done}/{len(todo)}, {completed} completed, {failed} failed, "
                    f"{(time.time() - start) / 60:.0f} min",
                    flush=True,
                )
    return failed


def show(kind: str, data: dict) -> None:
    """Prints one step of a conversation while it runs."""
    short = lambda text, n=160: " ".join(str(text).split())[:n]  # noqa: E731
    if kind == "reasoning":
        print(f"\033[2m  {short(data['output'][0], 220)} ...\033[0m")
    elif kind == "tool_call":
        print(f"  \033[36m{data['tool_name']}\033[0m {short(data['arguments'])}")
    elif kind == "reset":
        print(
            f"\n  \033[33m[context reset]\033[0m {data['dropped_tool_results']} tool results dropped, "
            f"{len(data['restored'])} items restored:"
        )
        for item in data["restored"]:
            print(f"    step {item['step']:>3}  {item['kind']:<17} {short(item['text'], 100)}")
        print()
    elif kind != "output_text":
        print(f"  \033[33m[{kind}]\033[0m")
    sys.stdout.flush()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="?", help="one question; its steps are printed while it runs")
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="changes to the configuration")
    p.add_argument("--questions", help="a file with `id <TAB> question` lines")
    p.add_argument("--out", help="folder of the run files")
    p.add_argument("--threads", type=int, default=16, help="questions at the same time")
    p.add_argument("--llm", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible server(s)")
    p.add_argument("--search", default="http://127.0.0.1:8100", help="retrieval server(s), see harness/server.py")
    args = p.parse_args()
    agent, tools = load_config(args.config, args.set)
    llms = [u.strip() for u in args.llm.split(",") if u.strip()]
    if args.question:
        run = build_agents(agent, tools, llms, args.search, listener=show)[0].run(args.question)
        print(
            f"\n{run.answer}\n\n[{run.status}: {len(run.tool_calls)} tool calls, {run.usage['llm_calls']} LLM calls, "
            f"{sum(e['event'] == 'reset' for e in run.events)} resets]"
        )
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "run_question.json").write_text(
                json.dumps(record(run, "question", AgentConfig(**agent)), indent=2, ensure_ascii=False)
            )
    elif args.questions and args.out:
        sys.exit(
            1
            if run_file(
                build_agents(agent, tools, llms, args.search),
                read_questions(args.questions),
                Path(args.out),
                args.threads,
            )
            else 0
        )
    else:
        p.error("give a question, or --questions and --out")


if __name__ == "__main__":
    main()
