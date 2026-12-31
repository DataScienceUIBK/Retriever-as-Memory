"""Build training examples from the searches of an LLM agent, with an LLM as the judge.

The input is OpenResearcher (MIT licence): 97,630 search trajectories of gpt-oss-120b on 6,102 questions, with the
agent's reasoning before every search. The output is the split `openresearcher` of DataScience-UIBK/RaM-BERT-Data.

    step         runs on   what it does
    searches     CPU       every search of the trajectories that end with the correct answer, written as the agent
                           sends it to the retriever ("Reasoning: ... Query: ..."), at most 96 per question; questions
                           whose answer is also a BrowseComp-Plus answer are dropped
    documents    CPU       the texts of all documents on the result pages of these questions
    candidates   GPU       for every search, the 30 best documents of a retriever among the documents of its question
    prompts      CPU       two grading prompts per search: `top` = the retriever's 20 best documents, `page` = the
                           documents that the agent's own search engine returned and that are not among these 20
    grade        GPU       an LLM grades every shown document 0 (not useful), 1 (related) or 2 (what this search needs);
                           it sees the question, its gold answer, the agent's reasoning and the query
    assemble     CPU       positives = documents graded 2, those from the page first, because the retriever missed them
                           (hard positives), at most 2 per search; negatives = the 7 best-ranked documents graded 0
                           that do not contain the answer

Every step reads and writes one folder (--out) and skips what is already there. `labels/` of the dataset is such a
folder, so

    python -m train.label_searches assemble --out work/data/RaM-BERT-Data/labels

rebuilds the released split without a GPU. scripts/label_data.sh runs all steps.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

NEGATIVES = 7
WORD = re.compile(r"[a-z0-9]+")
PAGE = re.compile(r"^\[(\d+)\]")  # header of a tool output of the gpt-oss browser
RESULT = re.compile(r"【(\d+)†Doc (\d+)†")  # one result of a search page: 【rank†Doc id†domain】
PROMPT = """You are labelling search results to train the search engine of a research agent.

Research question: {question}
Correct final answer: {answer}
The agent's reasoning just before this search (may be cut): {reasoning}
The agent's search query: {query}

Grade each of the {n} documents below for THIS search step:
2 = provides the information this search is looking for (a fact, entity or piece of evidence the agent needs here, or
    evidence for the final answer)
1 = related or partially useful, but not what this search needs
0 = not useful
Judge the content, not the wording overlap. Several documents may deserve 2, or none.

{docs}

Reply with only JSON, exactly {n} integers in document order: {{"grades": [...]}}"""


def log(message: str) -> None:
    print(f"[label] {message}", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    """The records of a JSON-lines file; a line that a killed job left unfinished is skipped."""
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def words(text: str) -> str:
    return " ".join(WORD.findall((text or "").lower()))


def unlatex(text: str) -> str:
    text = re.sub(r"\\boxed\{(.*)\}", r"\1", str(text or ""))
    return re.sub(r"\\text\{([^}]*)\}", r"\1", text).strip()


# -------------------- step 1: searches


def message_text(message: dict) -> str:
    content = message.get("content") or []
    if isinstance(content, str):
        return content
    return "".join(str(c.get("text") or "") if isinstance(c, dict) else str(c) for c in content)


def searches_of(messages: list[dict]) -> list[dict]:
    """Every search of one trajectory: its query, the retriever input (reasoning + query) and the documents of its
    result page.
    """
    found, reasoning, pending = [], [], None
    for m in messages:
        if m["role"] == "assistant" and not m.get("recipient") and m.get("channel") == "analysis":
            reasoning.append(message_text(m).strip())
        elif m["role"] == "assistant" and m.get("recipient"):  # a tool call
            try:
                arguments = json.loads(message_text(m))
            except ValueError:
                arguments = {}
            pending = (
                m["recipient"],
                arguments if isinstance(arguments, dict) else {},
                "\n".join(r for r in reasoning if r),
            )
            reasoning = []
        elif m["role"] == "tool" and pending:
            recipient, arguments, why = pending
            page = message_text(m)
            if recipient == "browser.search" and isinstance(arguments.get("query"), str) and PAGE.match(page):
                docids = [docid for _, docid in RESULT.findall(page)]
                if docids:
                    query = arguments["query"]
                    found.append(
                        {"query": query, "input": f"Reasoning: {why or 'Empty'}\n\nQuery: {query}", "page": docids}
                    )
            pending = None
    return found


def correct_trajectories(path: str) -> list[dict]:
    """The question, answer and searches of every trajectory in one file whose final answer contains the gold
    answer.
    """
    import pyarrow.parquet as pq

    out = []
    for row in pq.read_table(path, columns=["question", "answer", "messages", "status"]).to_pylist():
        answer = words(unlatex(row["answer"]))
        final = " ".join(
            message_text(m) for m in row["messages"] if m["role"] == "assistant" and m.get("channel") == "final"
        )
        if row["status"] == "success" and answer and answer in words(unlatex(final)):
            question = re.sub(
                r"\s*You should follow the format instruction.*\Z", "", row["question"] or "", flags=re.S
            ).strip()
            out.append(
                {"question": question, "answer": unlatex(row["answer"]), "searches": searches_of(row["messages"])}
            )
    return out


def step_searches(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "searches.jsonl").exists():
        return log("searches: already there")
    blocked = {words(unlatex(json.loads(line)["answer"])) for line in open(args.browsecomp_plus)}
    questions: dict[str, dict] = {}
    files = sorted(map(str, Path(args.trajectories).glob("seed_*/*.parquet")))
    with ProcessPoolExecutor(args.workers) as pool:
        for found in pool.map(correct_trajectories, files):
            for t in found:
                entry = questions.setdefault(t["question"], {"answer": t["answer"], "searches": [], "pool": set()})
                entry["searches"] += t["searches"]
                entry["pool"].update(d for s in t["searches"] for d in s["page"])
    kept = sorted(q for q, e in questions.items() if words(unlatex(e["answer"])) not in blocked)
    rng, rows, pools = random.Random(0), [], {}
    for qi, question in enumerate(kept):
        entry, distinct = questions[question], {}
        for s in entry["searches"]:
            distinct.setdefault(" ".join(s["query"].lower().split()), s)
        picked = list(distinct.values())
        rng.shuffle(picked)
        rows += [
            {"id": f"{qi}_{k}", "qi": qi, "question": question, "answer": entry["answer"], **s}
            for k, s in enumerate(picked[: args.per_question])
        ]
        pools[qi] = sorted(entry["pool"])
    (out / "pools.json").write_text(json.dumps(pools))
    (out / "searches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    log(
        f"searches: {len(rows):,} of {len(kept):,} questions "
        f"({len(questions) - len(kept)} dropped: a BrowseComp-Plus answer)"
    )


# -------------------- steps 2 and 3: documents, candidates


def step_documents(args) -> None:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = Path(args.out)
    if (out / "documents.parquet").exists():
        return log("documents: already there")
    need = pa.array(sorted({d for pool in json.loads((out / "pools.json").read_text()).values() for d in pool}))
    parts = []
    for path in sorted(Path(args.corpus).glob("*.parquet")):
        table = pq.read_table(path, columns=["docid", "text"])
        table = table.filter(pc.is_in(table["docid"], value_set=need))
        parts.append(
            pa.table({"docid": table["docid"], "text": pc.utf8_slice_codeunits(table["text"], 0, args.max_chars)})
        )
    table = pa.concat_tables(parts)
    pq.write_table(table, out / "documents.parquet")
    log(f"documents: {table.num_rows:,} of {len(need):,}")


def load_documents(out: Path, need: set[str]) -> dict[str, str]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    text, wanted = {}, pa.array(sorted(need))
    for batch in pq.ParquetFile(out / "documents.parquet").iter_batches(batch_size=20000):
        batch = batch.filter(pc.is_in(batch["docid"], value_set=wanted))
        text.update(zip(batch["docid"].to_pylist(), batch["text"].to_pylist()))
    return text


def step_candidates(args) -> None:
    from ram.rankers import LateInteraction

    out = Path(args.out)
    (out / "candidates").mkdir(exist_ok=True)
    path = out / "candidates" / f"shard{args.shard}.jsonl"
    if path.exists():
        return log(f"candidates: {path.name} is already there")
    pools = json.loads((out / "pools.json").read_text())
    groups: dict[int, list[dict]] = {}
    for r in read_jsonl(out / "searches.jsonl"):
        if r["qi"] % args.num_shards == args.shard:
            groups.setdefault(r["qi"], []).append(r)
    text = load_documents(out, {d for qi in groups for d in pools[str(qi)]})
    ranker = LateInteraction(args.model, document_length=args.document_length, batch_size=32)
    start, done = time.time(), 0
    with open(f"{path}.part", "w") as f:
        for qi, group in groups.items():
            pool = [d for d in pools[str(qi)] if d in text]
            if not pool:
                continue
            documents = [v.to(ranker.model.device) for v in ranker.encode([text[d] for d in pool])]
            for r in group:
                scores = ranker.score(r["input"], documents)
                best = [pool[i] for i in sorted(range(len(pool)), key=lambda i: -scores[i])[: args.top]]
                found = list(dict.fromkeys(best + [d for d in r["page"] if d in text]))
                f.write(json.dumps({"id": r["id"], "candidates": found}) + "\n")
            done += len(group)
            if done % 1000 < len(group):
                log(f"candidates, shard {args.shard}: {done:,} searches, {(time.time() - start) / 60:.0f} min")
    os.replace(f"{path}.part", path)


# -------------------- steps 4 and 5: prompts, grades


def best_window(text: str, terms: set[str], size: int) -> str:
    """The window, among the first 8, that shares the most words with the query and the answer. A later window is
    shown after the first line of the document, usually its title.
    """
    windows = [text[i : i + size] for i in range(0, max(len(text), 1), size)][:8] or [""]
    k = max(range(len(windows)), key=lambda i: len(terms & set(WORD.findall(windows[i].lower()))))
    return windows[0] if k == 0 else f"{text.strip().split(chr(10), 1)[0][:120]} ... {windows[k]}"


def step_prompts(args) -> None:
    out = Path(args.out)
    (out / "prompts").mkdir(exist_ok=True)
    rows = {r["id"]: r for r in read_jsonl(out / "searches.jsonl")}
    candidates = [c for path in sorted((out / "candidates").glob("shard*.jsonl")) for c in read_jsonl(path)]
    for kind in ("top", "page"):
        if (out / "prompts" / f"{kind}.jsonl").exists():
            log(f"prompts: {kind} is already there")
            continue
        shown = {}
        for c in candidates:
            top = c["candidates"][: args.top]
            shown[c["id"]] = (
                top if kind == "top" else [d for d in rows[c["id"]]["page"] if d not in set(top)][: args.max_page]
            )
        text = load_documents(out, {d for docids in shown.values() for d in docids})
        with open(out / "prompts" / f"{kind}.jsonl", "w") as f:
            for i, docids in shown.items():
                r, docids = rows[i], [d for d in docids if d in text]
                if not docids:
                    continue
                terms = set(WORD.findall((r["query"] + " " + r["answer"]).lower()))
                reasoning = r["input"].split("\n\nQuery: ")[0].removeprefix("Reasoning: ")[-args.reasoning_chars :]
                docs = "\n\n".join(
                    f"[{j}] {' '.join(best_window(text[d], terms, args.window_chars).split())}"
                    for j, d in enumerate(docids)
                )
                prompt = PROMPT.format(
                    question=r["question"],
                    answer=r["answer"],
                    reasoning=" ".join(reasoning.split()),
                    query=r["query"],
                    n=len(docids),
                    docs=docs,
                )
                f.write(json.dumps({"id": i, "docids": docids, "prompt": prompt}) + "\n")
        log(f"prompts: {kind} written")


def parse_grades(reply: str, n: int) -> list[int] | None:
    """The `n` grades of a reply, or None when the reply is not the requested JSON."""
    match = re.search(r"\{.*\}", reply or "", re.S)
    try:
        grades = json.loads(match.group(0))["grades"]
        return [max(0, min(2, int(g))) for g in grades] if len(grades) == n else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def read_grades(out: Path, kind: str) -> dict[str, dict]:
    return {
        r["id"]: r for path in sorted((out / "grades").glob(f"{kind}.*jsonl")) for r in read_jsonl(path) if r["grades"]
    }


def step_grade(args) -> None:
    (Path(args.out) / "grades").mkdir(exist_ok=True)
    for kind in ("top", "page"):
        grade_prompts(args, kind)


def grade_prompts(args, kind: str) -> None:
    """Sends the open prompts of one kind to the LLM, `--threads` at a time, and appends the grades to a file."""
    from openai import OpenAI

    out, lock, start = Path(args.out), threading.Lock(), time.time()
    client = OpenAI(base_url=args.llm_url, api_key="EMPTY", timeout=1800)
    done, path = read_grades(out, kind), out / "grades" / f"{kind}.shard{args.shard}.jsonl"
    prompts = read_jsonl(out / "prompts" / f"{kind}.jsonl")[args.shard :: args.num_shards]
    rows, count = [r for r in prompts if r["id"] not in done], {"graded": 0, "failed": 0}

    def ask(prompt: str, n: int) -> list[int] | None:
        try:
            reply = client.responses.create(
                model=args.llm,
                input=[{"role": "user", "content": prompt}],
                reasoning={"effort": args.reasoning_effort},
                max_output_tokens=8192,
            )
        except Exception as e:
            log(f"grade: {str(e)[:200]}")
            return None
        return parse_grades(reply.output_text, n)

    def grade(row: dict) -> None:
        grades = ask(row["prompt"], len(row["docids"])) or ask(row["prompt"], len(row["docids"]))
        with lock:
            count["graded" if grades else "failed"] += 1
            if grades:
                with open(path, "a") as f:
                    f.write(json.dumps({"id": row["id"], "docids": row["docids"], "grades": grades}) + "\n")
            if sum(count.values()) % 500 == 0:
                log(
                    f"grade, {kind}, shard {args.shard}: {sum(count.values()):,}/{len(rows):,}, "
                    f"{(time.time() - start) / 60:.0f} min"
                )

    with ThreadPoolExecutor(args.threads) as pool:
        list(pool.map(grade, rows))
    log(f"grade, {kind}, shard {args.shard}: {count}")


# -------------------- step 6: assemble


def step_assemble(args) -> None:
    from datasets import Dataset

    out = Path(args.out)
    rows = {r["id"]: r for r in read_jsonl(out / "searches.jsonl")}
    candidates = {
        c["id"]: c["candidates"] for path in (out / "candidates").glob("shard*.jsonl") for c in read_jsonl(path)
    }
    top, page = read_grades(out, "top"), read_grades(out, "page")
    ids = sorted(top)[: args.limit or None]
    missed = {i: [d for d, g in zip(page[i]["docids"], page[i]["grades"]) if g == 2] for i in ids if i in page}
    useful = {i: {d for d, g in zip(page[i]["docids"], page[i]["grades"]) if g > 0} for i in ids if i in page}
    text = load_documents(out, {d for i in ids for d in candidates[i] + missed.get(i, [])})
    data = {"query": [], "positive": [], **{f"negative_{k}": [] for k in range(NEGATIVES)}}
    stats = {
        "searches": len(ids),
        "searches_without_positive": 0,
        "searches_without_7_negatives": 0,
        "examples": 0,
        "examples_with_hard_positive": 0,
    }
    for i in ids:
        answer, docids, grades = words(rows[i]["answer"]), top[i]["docids"], top[i]["grades"]
        hard = [d for d in missed.get(i, []) if d in text]
        positives = (hard + [d for d, g in zip(docids, grades) if g == 2])[: args.max_positives]
        negatives = [d for d, g in zip(docids, grades) if g == 0]
        negatives += [
            d for d in candidates[i] if d not in docids and d not in useful.get(i, ())
        ]  # ranks 21 to 30, then the page
        negatives = [d for d in negatives if d in text and answer not in words(text[d])][
            :NEGATIVES
        ]  # none with the answer
        if not positives:
            stats["searches_without_positive"] += 1
            continue
        if len(negatives) < NEGATIVES:
            stats["searches_without_7_negatives"] += 1
            continue
        for d in positives:
            data["query"].append(rows[i]["input"])
            data["positive"].append(text[d])
            for k in range(NEGATIVES):
                data[f"negative_{k}"].append(text[negatives[k]])
            stats["examples"] += 1
            stats["examples_with_hard_positive"] += d in hard
    split = Path(args.split_dir or out.parent / "train" / "openresearcher")
    split.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_dict(data)
    shards = max(1, len(dataset) // 12000)
    for s in range(shards):
        dataset.shard(shards, s, contiguous=True).to_parquet(split / f"train-{s:05d}-of-{shards:05d}.parquet")
    (split.parent / "openresearcher_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    log(f"assemble: {stats} -> {split}")


def main() -> None:
    root = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parent.parent / "work"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    steps = {
        name: sub.add_parser(name) for name in ("searches", "documents", "candidates", "prompts", "grade", "assemble")
    }
    for s in steps.values():
        s.add_argument("--out", required=True, help="the working folder of all steps")
    s = steps["searches"]
    s.add_argument(
        "--trajectories", default=f"{root}/data/openresearcher/dataset", help="OpenResearcher/OpenResearcher-Dataset"
    )
    s.add_argument("--browsecomp_plus", default=f"{root}/data/browsecomp_plus/browsecomp_plus_decrypted.jsonl")
    s.add_argument("--per_question", type=int, default=96)
    s.add_argument("--workers", type=int, default=24)
    s = steps["documents"]
    s.add_argument(
        "--corpus", default=f"{root}/data/openresearcher/corpus/data", help="OpenResearcher/OpenResearcher-Corpus"
    )
    s.add_argument("--max_chars", type=int, default=12000)
    s = steps["candidates"]
    s.add_argument("--model", default="DataScience-UIBK/RaM-BERT")
    s.add_argument("--document_length", type=int, default=1024)
    s.add_argument("--top", type=int, default=30)
    s = steps["prompts"]
    s.add_argument("--top", type=int, default=20, help="documents of the retriever in a `top` prompt")
    s.add_argument("--max_page", type=int, default=10, help="documents of the result page in a `page` prompt")
    s.add_argument("--window_chars", type=int, default=1500)
    s.add_argument("--reasoning_chars", type=int, default=1200)
    s = steps["grade"]
    s.add_argument("--llm", default="openai/gpt-oss-120b")
    s.add_argument(
        "--llm_url", default="http://127.0.0.1:8000/v1", help="an OpenAI-compatible server with the Responses API"
    )
    s.add_argument("--reasoning_effort", default="medium")
    s.add_argument("--threads", type=int, default=64)
    for name in ("candidates", "grade"):
        steps[name].add_argument("--shard", type=int, default=0)
        steps[name].add_argument("--num_shards", type=int, default=1)
    s = steps["assemble"]
    s.add_argument("--max_positives", type=int, default=2, help="examples per search")
    s.add_argument("--split_dir", default="", help="default: train/openresearcher next to --out")
    s.add_argument("--limit", type=int, default=0, help="only the first searches (for a test)")
    args = p.parse_args()
    globals()[f"step_{args.step}"](args)


if __name__ == "__main__":
    main()
