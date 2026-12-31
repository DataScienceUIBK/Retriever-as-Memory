"""Index a collection with RaM-BERT and evaluate the search on BrowseComp-Plus.

A collection is a Parquet file with the columns `docid` and `text`, or a Hub dataset with these columns (default:
the corpus of BrowseComp-Plus, 100,195 documents). Three commands:

    CUDA_VISIBLE_DEVICES=0 python -m harness.index encode --out DIR --shard 0 --num_shards 4      # one process per GPU
    python -m harness.index build    --out DIR            # a PLAID index from the encodings, with PyLate's defaults
    python -m harness.index evaluate --out DIR            # nDCG@10 and Recall@k over the 830 questions

scripts/build_index.sh runs all of them. Then start the search with `python -m harness.server --index DIR`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent.parent / "work"))
BROWSECOMP_PLUS = ROOT / "apps" / "BrowseComp-Plus"
QUESTIONS = ROOT / "data" / "browsecomp_plus" / "queries.tsv"
CORPUS = "Tevatron/browsecomp-plus-corpus"
INDEX_NAME = "bcp"
FAST_PLAID_HELP = (
    "The index needs FastPlaid 1.7, but PyLate installs an older version. Run: bash scripts/install_fast_plaid.sh"
)


def log(message: str) -> None:
    print(f"[index] {message}", flush=True)


def load_corpus(source: str = CORPUS):
    """A dataset with `docid` and `text`."""
    if source.endswith(".parquet"):
        import datasets
        import pyarrow.parquet as pq

        return datasets.Dataset(pq.read_table(source, columns=["docid", "text"]))
    from datasets import load_dataset

    return load_dataset(source, split="train")


def open_index(directory: str | Path, override: bool = False, gpu_memory: str | None = None):
    """The PLAID index in DIR/index. `gpu_memory`: "medium" keeps only the codes on the GPU and the residuals in
    main memory, for collections whose index does not fit next to an LLM; the results do not change.
    """
    if tuple(map(int, version("fast-plaid").split(".")[:2])) < (1, 7):
        raise SystemExit(f"{FAST_PLAID_HELP} (found {version('fast-plaid')})")
    from fast_plaid import search
    from pylate import indexes

    if gpu_memory and not getattr(search.FastPlaid, "_ram_tier", None):
        init = search.FastPlaid.__init__

        def with_tier(self, *args, **kwargs):
            kwargs.pop("low_memory", None)
            init(self, *args, **{**kwargs, "index_gpu_memory": gpu_memory})

        search.FastPlaid.__init__, search.FastPlaid._ram_tier = with_tier, gpu_memory
    return indexes.PLAID(
        index_folder=str(Path(directory) / "index"),
        index_name=INDEX_NAME,
        override=override,
        batch_size="auto",
        use_triton=False,
    )


def encode(args) -> None:
    import torch

    from ram.rankers import LateInteraction

    corpus = load_corpus(args.corpus)
    rows = list(range(args.shard, len(corpus), args.num_shards))[: args.limit or None]
    ids, texts = corpus.select(rows)["docid"], corpus.select(rows)["text"]
    ranker = LateInteraction(args.model, document_length=args.document_length, batch_size=args.batch_size)
    start, vectors = time.time(), []
    for i in range(0, len(texts), 2000):
        vectors += ranker.encode(texts[i : i + 2000])
        log(f"shard {args.shard}: {len(vectors):,}/{len(texts):,} documents, {(time.time() - start) / 60:.1f} min")
    out = Path(args.out) / "encodings"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"ids": list(ids), "lengths": torch.tensor([len(v) for v in vectors]), "vectors": torch.cat(vectors)},
        out / f"shard{args.shard}.pt",
    )


def build(args) -> None:
    import torch

    ids, documents, out = [], [], Path(args.out)
    for path in sorted((out / "encodings").glob("shard*.pt")):
        part = torch.load(path)
        ids += part["ids"]
        documents += [d if args.fp16 else d.float() for d in torch.split(part["vectors"], part["lengths"].tolist())]
    start = time.time()
    open_index(out, override=True).add_documents(documents_ids=ids, documents_embeddings=documents)
    log(
        f"{len(ids):,} documents, {sum(map(len, documents)):,} vectors, {(time.time() - start) / 60:.1f} min "
        f"-> {out / 'index'}"
    )
    if not args.keep_encodings:
        shutil.rmtree(out / "encodings")


def read_questions(path: Path = QUESTIONS) -> list[tuple[str, str]]:
    rows = [line.rstrip("\n").split("\t", 1) for line in path.open(encoding="utf-8")]
    return [(qid.strip(), text.strip()) for qid, text in rows]


def metrics(run: dict[str, dict[str, float]], qrels_path: Path) -> dict[str, float]:
    """Means over all questions of the qrels, as `trec_eval -c`: a question without results counts as 0."""
    import pytrec_eval

    qrels: dict[str, dict[str, int]] = {}
    for line in qrels_path.open():
        qid, _, docid, relevance = line.split()
        qrels.setdefault(qid, {})[docid] = int(relevance)
    names = {"ndcg_cut_10": "nDCG@10", "recall_5": "Recall@5", "recall_100": "Recall@100", "recall_1000": "Recall@1000"}
    scores = pytrec_eval.RelevanceEvaluator(qrels, set(names)).evaluate({q: run.get(q, {}) for q in qrels})
    return {name: 100 * sum(scores.get(q, {}).get(key, 0.0) for q in qrels) / len(qrels) for key, name in names.items()}


def report(run: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """The leaderboard's retrieval metrics on the evidence and on the gold documents."""
    qrels = {"evidence": "qrel_evidence.txt", "gold": "qrel_golds.txt"}
    result = {kind: metrics(run, BROWSECOMP_PLUS / "topics-qrels" / name) for kind, name in qrels.items()}
    for kind, values in result.items():
        log(f"{kind}: " + "  ".join(f"{name} {value:.2f}" for name, value in values.items()))
    return result


def evaluate(args) -> None:
    from pylate import retrieve

    from ram.rankers import LateInteraction

    questions = read_questions()
    ranker = LateInteraction(args.model, document_length=args.document_length)
    vectors = ranker.encode_queries([text for _, text in questions])
    hits = retrieve.ColBERT(index=open_index(args.out)).retrieve(queries_embeddings=vectors, k=1000)
    run = {qid: {str(h["id"]): float(h["score"]) for h in found} for (qid, _), found in zip(questions, hits)}
    with (Path(args.out) / "run.trec").open("w") as f:
        for qid, scores in run.items():
            for rank, (docid, score) in enumerate(sorted(scores.items(), key=lambda x: -x[1]), 1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {Path(args.model).name}\n")
    (Path(args.out) / "retrieval_results.json").write_text(json.dumps(report(run), indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {f.__name__: (sub.add_parser(f.__name__), f) for f in (encode, build, evaluate)}
    for s, _ in commands.values():
        s.add_argument("--out", required=True, help="folder of the index")
    for name in ("encode", "evaluate"):
        s = commands[name][0]
        s.add_argument("--model", default=os.environ.get("RAM_BERT", "DataScience-UIBK/RaM-BERT"))
        s.add_argument("--document_length", type=int, default=2048)
    s = commands["encode"][0]
    s.add_argument("--corpus", default=CORPUS, help="a Parquet file or a Hub dataset with `docid` and `text`")
    s.add_argument("--batch_size", type=int, default=16)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--num_shards", type=int, default=1)
    s.add_argument("--limit", type=int, default=0, help="only this many documents per shard (for a test)")
    s = commands["build"][0]
    s.add_argument(
        "--fp16", action="store_true", help="half of the memory, for millions of documents; the index is the same"
    )
    s.add_argument("--keep_encodings", action="store_true")
    args = p.parse_args()
    commands[args.command][1](args)


if __name__ == "__main__":
    main()
