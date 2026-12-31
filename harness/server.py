"""The retrieval server: search, document reader and memory of the agent, with one retriever on one GPU.

    python -m harness.server --index work/indexes/browsecomp-plus     # RaM-BERT, the setting of the paper
    python -m harness.server --engine dense                           # Qwen3-Embedding-8B, the setting of CLM

    POST /search     {"query", "k"}                              -> {"results": [{"docid", "score", "text"}, ...]}
    POST /document   {"docid"}                                   -> {"docid", "text"}, or {} for an unknown id
                     {"docid", "query"}                          -> a focused view when the document is long
    POST /memory     {"op": "add", "sid", "items"}               -> {"n": size of the memory}
                     {"op": "search", "sid", "query", "k", "skip_steps"} -> {"items": [...]}
                     {"op": "clear", "sid"}                      -> {}
    GET  /health                                                 -> {"status": "ok"}, once the server is ready

`sid` names the memory of one question. Requests take turns on the GPU; start several servers for more throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ram import Item, Memory, Ranker


class MemoryStore:
    """The memories of the questions that are running. The least recently used one goes beyond `limit`."""

    def __init__(self, ranker: Ranker, limit: int = 256) -> None:
        self.ranker, self.limit, self.memories = ranker, limit, OrderedDict()

    def handle(self, body: dict) -> dict:
        sid, op = str(body["sid"]), body["op"]
        if op == "clear":
            self.memories.pop(sid, None)
            return {}
        memory = self.memories.setdefault(sid, Memory(self.ranker))
        self.memories.move_to_end(sid)
        while len(self.memories) > self.limit:
            self.memories.popitem(last=False)
        if op == "add":
            memory.add(Item(**i) for i in body["items"])
            return {"n": len(memory)}
        if op == "search":
            return {
                "items": [
                    vars(i)
                    for i in memory.search(body["query"], int(body.get("k", 5)), set(body.get("skip_steps", ())))
                ]
            }
        raise ValueError(f"unknown op {op!r}")


class RetrievalServer:
    """An engine (harness/engines.py, or any object with `search`, `document` and `ranker`) behind the HTTP
    interface above.
    """

    def __init__(self, engine, log_path: str = "") -> None:
        self.engine, self.memories, self.lock = engine, MemoryStore(engine.ranker), threading.Lock()
        self.searches, self.seconds = 0, 0.0
        self.log = open(log_path, "a") if log_path else None

    def handle(self, path: str, body: dict) -> dict:
        with self.lock:
            if path == "/search":
                start = time.time()
                results = self.engine.search(body["query"], int(body.get("k", 5)))
                self.searches, self.seconds = self.searches + 1, self.seconds + time.time() - start
                if self.searches % 500 == 0:
                    print(
                        f"[server] {self.searches} searches, {1000 * self.seconds / self.searches:.0f} ms each",
                        flush=True,
                    )
                if self.log:
                    self.log.write(json.dumps({"query": body["query"], "docids": [r["docid"] for r in results]}) + "\n")
                    self.log.flush()
                return {"results": results}
            if path == "/document":
                text = self.engine.document(str(body["docid"]), body.get("query"))
                return {} if text is None else {"docid": str(body["docid"]), "text": text}
            if path == "/memory":
                return self.memories.handle(body)
        raise LookupError(path)

    def serve(self, port: int, host: str = "127.0.0.1") -> None:
        """Blocks until the process ends."""
        self.http(port, host).serve_forever()

    def http(self, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self, code: int, data: dict) -> None:
                payload = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                self.answer(
                    200, {"status": "ok", "searches": server.searches}
                ) if self.path == "/health" else self.answer(404, {"error": self.path})

            def do_POST(self) -> None:
                try:
                    self.answer(
                        200, server.handle(self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                    )
                except LookupError as e:
                    self.answer(404 if e.args == (self.path,) else 400, {"error": repr(e)})
                except (TypeError, ValueError) as e:
                    self.answer(400, {"error": repr(e)})

            def log_message(self, *args) -> None:  # no line per request
                pass

        return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    from harness.index import CORPUS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=("ram-bert", "dense"), default="ram-bert")
    p.add_argument("--index", default="", help="ram-bert: a folder of harness/index.py")
    p.add_argument(
        "--model",
        default="",
        help="default: DataScience-UIBK/RaM-BERT, or Qwen/Qwen3-Embedding-8B for the dense engine",
    )
    p.add_argument("--corpus", default=CORPUS, help="a Parquet file or a Hub dataset with `docid` and `text`")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument(
        "--plain_snippets", action="store_true", help="search results show the start of a document, not its best window"
    )
    p.add_argument(
        "--two_stage",
        default="",
        metavar="POOL:TOKENS",
        help="for millions of documents, e.g. 4000:128 (harness/engines.py)",
    )
    p.add_argument(
        "--gpu_memory", choices=("low", "medium", "high"), default=None, help="where PLAID keeps a large index"
    )
    p.add_argument("--log", default="", help="append every search and its results (document ids) to this file")
    args = p.parse_args()

    from harness import engines

    start = time.time()
    if args.engine == "dense":
        engine = engines.DenseSearch(args.model or "Qwen/Qwen3-Embedding-8B", corpus=args.corpus)
    else:
        if not args.index:
            p.error("--index is needed for the ram-bert engine")
        engine = engines.RaMBERTSearch(
            args.index,
            args.model or os.environ.get("RAM_BERT", "DataScience-UIBK/RaM-BERT"),
            args.corpus,
            snippets=not args.plain_snippets,
            gpu_memory=args.gpu_memory,
            two_stage=tuple(map(int, args.two_stage.split(":"))) if args.two_stage else None,
        )
    server = RetrievalServer(engine, args.log)
    engine.search("warm-up query", 5)
    try:
        import torch

        torch.cuda.empty_cache()  # an LLM server may share this GPU
    except ImportError:
        pass
    print(
        f"[server] ready on port {args.port} after {time.time() - start:.0f} s: {len(engine.text):,} documents",
        flush=True,
    )
    server.serve(args.port)


if __name__ == "__main__":
    main()
