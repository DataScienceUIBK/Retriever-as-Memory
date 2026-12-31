"""Rankers: what scores the items of a memory. Any object with `encode(texts)` and `score(query, encoded)` works."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

RAM_BERT = "DataScience-UIBK/RaM-BERT"


@runtime_checkable
class Ranker(Protocol):
    def encode(self, texts: list[str]) -> list[Any]:
        """One encoding per item; the memory keeps them, so every item is encoded once."""

    def score(self, query: str, encoded: list[Any]) -> Sequence[float]:
        """One score per encoded item, higher is better."""


class BM25:
    """Okapi BM25 over the items of the memory. No dependencies, no model."""

    token = re.compile(r"\w+")

    def __init__(self, k1: float = 0.9, b: float = 0.4) -> None:
        self.k1, self.b = k1, b

    def encode(self, texts: list[str]) -> list[Counter]:
        return [Counter(self.token.findall(t.lower())) for t in texts]

    def score(self, query: str, encoded: list[Counter]) -> list[float]:
        lengths = [sum(c.values()) for c in encoded]
        average = sum(lengths) / max(len(lengths), 1) or 1.0
        idf = {}
        for term in sorted(set(self.token.findall(query.lower()))):
            df = sum(term in c for c in encoded)
            if df:
                idf[term] = math.log(1 + (len(encoded) - df + 0.5) / (df + 0.5))
        norms = [self.k1 * (1 - self.b + self.b * n / average) for n in lengths]
        return [
            sum(w * c[t] * (self.k1 + 1) / (c[t] + norm) for t, w in idf.items() if t in c)
            for c, norm in zip(encoded, norms)
        ]


class LateInteraction:
    """RaM-BERT, or any other late-interaction model that PyLate loads. An item is a matrix of token vectors; its
    score is MaxSim.

    `model` is a Hub id, a folder or a loaded `pylate.models.ColBERT`, so the memory can share the model of the
    search engine.
    """

    def __init__(
        self,
        model: Any = RAM_BERT,
        device: str | None = None,
        query_length: int | None = 2048,
        document_length: int | None = 2048,
        batch_size: int = 64,
        dtype: str | None = None,
    ) -> None:
        import torch

        if isinstance(model, str):
            from pylate import models

            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            lengths = {k: v for k, v in {"query_length": query_length, "document_length": document_length}.items() if v}
            weights = getattr(torch, dtype or ("bfloat16" if device.startswith("cuda") else "float32"))
            model = models.ColBERT(
                model, device=device, trust_remote_code=True, model_kwargs={"dtype": weights}, **lengths
            )
        self.model, self.batch_size = model, batch_size

    def _encode(self, texts: list[str], kind: str) -> list:
        prompt = {"prompt_name": kind} if kind in (self.model.prompts or {}) else {}
        return self.model.encode(
            texts, is_query=kind == "query", batch_size=self.batch_size, show_progress_bar=False, **prompt
        )

    def encode(self, texts: list[str]) -> list:
        import torch

        return [torch.as_tensor(e).to(torch.float16) for e in self._encode(texts, "document")]

    def encode_queries(self, queries: list[str]) -> list:
        return self._encode(queries, "query")

    def encode_query(self, query: str):
        return self.encode_queries([query])[0]

    def score(self, query: str, encoded: list) -> list[float]:
        return maxsim(self.encode_query(query), encoded, self.model.device).tolist()


def maxsim(query, documents: list, device="cpu", chunk: int = 256):
    """MaxSim of one query matrix against documents of different lengths, in chunks, as a tensor on the CPU."""
    import torch

    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    q, scores = torch.as_tensor(query).to(device, dtype), []
    with torch.inference_mode():
        for i in range(0, len(documents), chunk):
            part = documents[i : i + chunk]
            lengths = torch.tensor([len(d) for d in part], device=device)
            padded = torch.nn.utils.rnn.pad_sequence(part, batch_first=True).to(
                device, dtype
            )  # (documents, tokens, dim)
            padding = torch.arange(padded.shape[1], device=device)[None, :] >= lengths[:, None]
            similarity = torch.einsum("qd,pld->pql", q, padded).masked_fill(padding[:, None, :], float("-inf"))
            scores.append(similarity.max(dim=2).values.float().sum(dim=1).cpu())
    return torch.cat(scores)


class Dense:
    """Any sentence-transformers model: one vector per item, cosine similarity."""

    def __init__(
        self, model: Any, device: str | None = None, query_prompt: str | None = None, batch_size: int = 32
    ) -> None:
        if isinstance(model, str):
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model, device=device, trust_remote_code=True)
        self.model, self.query_prompt, self.batch_size = model, query_prompt, batch_size

    def encode(self, texts: list[str]) -> list:
        return list(
            self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)
        )

    def score(self, query: str, encoded: list) -> list[float]:
        prompt = (
            {"prompt": self.query_prompt}
            if self.query_prompt
            else {"prompt_name": "query"}
            if "query" in (self.model.prompts or {})
            else {}
        )
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False, **prompt)[0]
        return [float(q @ v) for v in encoded]


class _Function:
    """A plain function (query, texts) -> scores as a ranker."""

    def __init__(self, function: Callable[[str, list[str]], Sequence[float]]) -> None:
        self.function = function

    def encode(self, texts: list[str]) -> list[str]:
        return texts

    def score(self, query: str, encoded: list[str]) -> Sequence[float]:
        return self.function(query, encoded)


def load_ranker(ranker: Any = None) -> Ranker:
    """None or "bm25": BM25; another string: a late-interaction model; a function (query, texts) -> scores; or a
    Ranker.
    """
    if ranker is None or (isinstance(ranker, str) and ranker.lower() == "bm25"):
        return BM25()
    if isinstance(ranker, str):
        return LateInteraction(ranker)
    if hasattr(ranker, "encode") and hasattr(ranker, "score"):
        return ranker
    if callable(ranker):
        return _Function(ranker)
    raise TypeError(f"not a ranker: {ranker!r}")
