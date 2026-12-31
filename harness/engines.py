"""The search engines behind the retrieval server. Each one finds documents, shows them and ranks the items of the
memories.

RaMBERTSearch   the engine of the paper: a PLAID index of RaM-BERT, query-focused snippets, focused reading
DenseSearch     Qwen3-Embedding-8B with BrowseComp-Plus's prebuilt index, the search tool in the setting of CLM
                (arXiv 2609.37725)
"""

from __future__ import annotations

import glob
import pickle
from collections.abc import Callable
from pathlib import Path

from harness.index import CORPUS, ROOT, load_corpus, open_index
from harness.reading import Reader
from ram.rankers import LateInteraction, Ranker, maxsim


class RaMBERTSearch:
    """Late-interaction search over an index of harness/index.py.

    snippets     True: a search result shows the start of the document and its best window for this query;
                 False: the start only
    two_stage    (pool, reasoning tokens) for collections of millions of documents, where a long query does not fit
                 into the GPU memory next to an LLM: two short queries (the plain query, and the query with the end of
                 the reasoning) collect `pool` candidates each, and the full query ranks them with exact MaxSim
    gpu_memory   "medium": the index's residuals stay in main memory (harness/index.py)
    """

    def __init__(
        self,
        index: str | Path,
        model: str = "DataScience-UIBK/RaM-BERT",
        corpus: str = CORPUS,
        *,
        snippets: bool = True,
        two_stage: tuple[int, int] | None = None,
        gpu_memory: str | None = None,
    ) -> None:
        from pylate import retrieve

        self.ranker = LateInteraction(model)
        rows = load_corpus(corpus)
        self.text = dict(zip(map(str, rows["docid"]), rows["text"]))
        self.index = open_index(index, gpu_memory=gpu_memory)
        self.retriever, self.two_stage = retrieve.ColBERT(index=self.index), two_stage
        self.snippets = (
            Reader(self.ranker, head=128, whole=448, max_document_tokens=32_768, cache_size=3000) if snippets else None
        )
        self.reader = Reader(self.ranker)
        self._plaid_ids: dict[str, int] | None = None

    def search(self, query: str, k: int) -> list[dict]:
        vectors = self.ranker.encode_query(query)
        hits = (
            self._two_stage(query, vectors, k)
            if self.two_stage
            else [
                (str(h["id"]), float(h["score"])) for h in self.retriever.retrieve(queries_embeddings=[vectors], k=k)[0]
            ]
        )
        return [
            {
                "docid": d,
                "score": s,
                "text": self.snippets.snippet(vectors, d, self.text[d]) if self.snippets else self.text[d],
            }
            for d, s in hits
        ]

    def document(self, docid: str, query: str | None = None) -> str | None:
        text = self.text.get(docid)
        return text if text is None or not query else self.reader.focus(self.ranker.encode_query(query), docid, text)

    def _two_stage(self, query: str, vectors, k: int) -> list[tuple[str, float]]:
        pool, reasoning_tokens = self.two_stage
        plain = query.rsplit("\n\nQuery: ", 1)[-1] if query.startswith("Reasoning: ") else query
        short = list(dict.fromkeys([f"Reasoning: Empty\n\nQuery: {plain}", self._trim(query, reasoning_tokens)]))
        ids = [
            str(h["id"]) for q in short for h in self.index(queries_embeddings=[self.ranker.encode_query(q)], k=pool)[0]
        ]
        ids = list(dict.fromkeys(ids))
        if self._plaid_ids is None:
            self._plaid_ids = self.index._index._load_documents_ids_to_plaid_ids()
        stored = self.index._index.fast_plaid.get_embeddings([self._plaid_ids[d] for d in ids])
        scores = maxsim(vectors, stored, self.ranker.model.device, chunk=128).tolist() if stored else []
        return sorted(zip(ids, scores), key=lambda x: -x[1])[:k]

    def _trim(self, query: str, max_tokens: int) -> str:
        """The query with only the end of its reasoning, `max_tokens` tokens in all."""
        tokenizer = self.ranker.model.tokenizer
        count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])  # noqa: E731
        if not query.startswith("Reasoning: ") or "\n\nQuery: " not in query or count(query) <= max_tokens:
            return query
        reasoning, plain = query[len("Reasoning: ") :].rsplit("\n\nQuery: ", 1)
        room = max_tokens - count(f"Reasoning: ... \n\nQuery: {plain}")
        end = tokenizer.decode(tokenizer(reasoning, add_special_tokens=False)["input_ids"][-room:]) if room > 0 else ""
        return f"Reasoning: ... {end}\n\nQuery: {plain}"


class QwenEmbedding(Ranker):
    """Qwen3-Embedding as BrowseComp-Plus uses it: the last token's state, normalized; only queries carry the
    instruction.
    """

    instruction = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

    def __init__(self, model: str = "Qwen/Qwen3-Embedding-8B", device: str = "cuda") -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer, self.device = AutoTokenizer.from_pretrained(model, padding_side="left"), device
        self.model = (
            AutoModel.from_pretrained(model, dtype=torch.float16 if device.startswith("cuda") else torch.float32)
            .to(device)
            .eval()
        )

    def _encode(self, texts: list[str], max_length: int, batch_size: int = 8):
        import torch

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths in one batch
        out = torch.empty(len(texts), self.model.config.hidden_size, dtype=torch.float16, device=self.device)
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            for i in range(0, len(order), batch_size):
                rows = order[i : i + batch_size]
                batch = self.tokenizer(
                    [texts[r] for r in rows], padding=True, truncation=True, max_length=max_length, return_tensors="pt"
                )
                last = self.model(**batch.to(self.device)).last_hidden_state[:, -1]
                out[rows] = torch.nn.functional.normalize(last.float(), dim=-1).to(torch.float16)
        return out

    def encode(self, texts: list[str]) -> list:
        return list(self._encode(texts, 4096))

    def encode_queries(self, queries: list[str]):
        return self._encode([self.instruction + q for q in queries], 8192)

    def score(self, query: str, encoded: list) -> list[float]:
        import torch

        return (torch.stack(encoded).float() @ self.encode_queries([query])[0].float()).tolist()


class DenseSearch:
    """Exact search over the benchmark's index of Qwen3-Embedding-8B (Tevatron/browsecomp-plus-indexes). `document`
    returns the first 8,192 tokens of a document, the cap of CLM's document reader.
    """

    INDEX = str(ROOT / "indexes" / "qwen3-embedding-8b" / "corpus.shard*_of_4.pkl")

    def __init__(
        self,
        model: str = "Qwen/Qwen3-Embedding-8B",
        index: str = INDEX,
        corpus: str = CORPUS,
        max_document_tokens: int = 8192,
    ) -> None:
        import numpy as np
        import torch

        files, parts, self.docids = sorted(glob.glob(index)), [], []
        if not files:
            raise SystemExit(f"no index files match {index}: run scripts/setup.sh --clm")
        self.ranker = QwenEmbedding(model, "cuda" if torch.cuda.is_available() else "cpu")
        for path in files:
            with open(path, "rb") as f:
                vectors, ids = pickle.load(f)
            parts.append(torch.from_numpy(np.asarray(vectors, dtype=np.float32)).to(torch.float16))
            self.docids += map(str, ids)
        self.vectors = torch.cat(parts).to(self.ranker.device)
        rows = load_corpus(corpus)
        self.text, self.max_document_tokens = dict(zip(map(str, rows["docid"]), rows["text"])), max_document_tokens

    def rank(self, queries: list[str], k: int) -> list[list[tuple[str, float]]]:
        import torch

        scores, rows = torch.topk(self.ranker.encode_queries(queries).to(self.vectors.dtype) @ self.vectors.T, k, dim=1)
        return [[(self.docids[r], float(s)) for s, r in zip(ss, rr)] for ss, rr in zip(scores.tolist(), rows.tolist())]

    def search(self, query: str, k: int) -> list[dict]:
        return [
            {"docid": d, "score": s, "text": self.text.get(d, "Text not found")} for d, s in self.rank([query], k)[0]
        ]

    def document(self, docid: str, query: str | None = None) -> str | None:
        text, limit = self.text.get(docid), self.max_document_tokens
        if text is None:
            return None
        ids = self.ranker.tokenizer(text[: limit * 20], add_special_tokens=False)["input_ids"]
        return text if len(ids) <= limit and len(text) <= limit * 20 else self.ranker.tokenizer.decode(ids[:limit])


Engine = RaMBERTSearch | DenseSearch
EngineFactory = Callable[..., Engine]
