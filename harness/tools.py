"""The agent's tools: `search`, `get_document` and, with RaM, `recall`.

The tools talk to a backend, which is a retrieval server (`RemoteBackend`, harness/server.py) or a small collection
in this process (`LocalBackend`). What the retriever receives is the agent's reasoning followed by its query, as in
its training data.
"""

from __future__ import annotations

import itertools
import json
import threading
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

from harness import prompts
from ram import RECALL_TOOL, Item, Memory


def retriever_input(query: str, reasoning: str | None) -> str:
    return f"Reasoning: {reasoning or 'Empty'}\n\nQuery: {query}"


class QuestionMemory(Protocol):
    """The memory of one question, as the agent uses it (`ram.Memory`, here or on the server)."""

    def add(self, items: list[Item]) -> Any: ...
    def search(self, query: str, k: int, skip_steps: Iterable[int] = ()) -> list[Item]: ...
    def clear(self) -> None: ...


class Backend(Protocol):
    def search(self, query: str, k: int) -> list[dict]:
        """The best `k` documents: {"docid", "score", "text"}."""

    def document(self, docid: str, query: str | None = None) -> dict | None:
        """{"docid", "text"}; with a query, a long document may come back as a focused view."""

    def memory(self) -> QuestionMemory: ...


class RemoteBackend:
    """One or more retrieval servers (harness/server.py). Searches go to the servers in turn; the memory of a
    question stays on one.
    """

    def __init__(self, urls: str | Sequence[str], timeout: float = 600) -> None:
        self.urls = [u.strip().rstrip("/") for u in (urls.split(",") if isinstance(urls, str) else urls) if u.strip()]
        self.timeout, self._turn, self._lock = timeout, itertools.count(), threading.Lock()

    def next_url(self) -> str:
        with self._lock:
            return self.urls[next(self._turn) % len(self.urls)]

    def post(self, path: str, body: dict, url: str | None = None) -> dict:
        request = urllib.request.Request(
            (url or self.next_url()) + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def search(self, query: str, k: int) -> list[dict]:
        return self.post("/search", {"query": query, "k": k})["results"]

    def document(self, docid: str, query: str | None = None) -> dict | None:
        return self.post("/document", {"docid": docid} | ({"query": query} if query is not None else {})) or None

    def memory(self) -> RemoteMemory:
        return RemoteMemory(self, self.next_url())


class RemoteMemory:
    """A memory on a retrieval server, where the retriever is already loaded."""

    def __init__(self, backend: RemoteBackend, url: str) -> None:
        self.backend, self.url, self.sid = backend, url, uuid.uuid4().hex

    def _post(self, **body) -> dict:
        return self.backend.post("/memory", {"sid": self.sid, **body}, self.url)

    def add(self, items: list[Item]) -> None:
        self._post(op="add", items=[vars(i) for i in items])

    def search(self, query: str, k: int, skip_steps: Iterable[int] = ()) -> list[Item]:
        return [Item(**i) for i in self._post(op="search", query=query, k=k, skip_steps=sorted(skip_steps))["items"]]

    def clear(self) -> None:
        self._post(op="clear")


class LocalBackend:
    """Searches a small collection in this process, without a server or an index: {docid: text} and any ranker of
    `ram`.
    """

    def __init__(self, documents: dict[str, str], ranker: Any = None) -> None:
        self.documents, self.collection = documents, Memory(ranker)
        self.collection.add(Item(text, docid=docid) for docid, text in documents.items())
        self._lock = threading.Lock()

    def search(self, query: str, k: int) -> list[dict]:
        with self._lock:
            return [{"docid": i.docid, "score": i.score, "text": i.text} for i in self.collection.search(query, k)]

    def document(self, docid: str, query: str | None = None) -> dict | None:
        return {"docid": docid, "text": self.documents[docid]} if docid in self.documents else None

    def memory(self) -> Memory:
        return Memory(self.collection.ranker)


def qwen_snippets(max_tokens: int = 512) -> Callable[[str], str]:
    """BrowseComp-Plus's snippets: the first 512 tokens of a text, counted with the tokenizer of Qwen3."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    def cut(text: str) -> str:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return text if len(tokens) <= max_tokens else tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)

    return cut


class Tools:
    """The tool definitions for the LLM and their execution.

    reasoning_in_query   send the agent's reasoning with a search (RaM-BERT is trained on this input)
    focused_reading      get_document takes an optional query, and long documents come back as a focused view
    snippet              cuts the text of a search result; default: its first 2,000 characters
    """

    def __init__(
        self,
        backend: Backend,
        *,
        k: int = 10,
        get_document: bool = True,
        reasoning_in_query: bool = True,
        focused_reading: bool = True,
        snippet: Callable[[str], str] | None = None,
    ) -> None:
        self.backend, self.k, self.get_document = backend, k, get_document
        self.reasoning_in_query, self.focused_reading = reasoning_in_query, focused_reading
        self.snippet = snippet or (lambda text: text[:2000])

    def definitions(self) -> list[dict]:
        query = {"query": {"type": "string", "description": "Search query string"}}
        tools = [_tool("search", prompts.SEARCH_DESCRIPTION.format(k=self.k), query, ["query"])]
        if self.get_document:
            properties = {"docid": {"type": "string", "description": "Document ID to retrieve"}}
            if self.focused_reading:
                properties["query"] = {"type": "string", "description": prompts.READ_DESCRIPTION}
            tools.append(_tool("get_document", prompts.DOCUMENT_DESCRIPTION, properties, ["docid"]))
        return tools

    @staticmethod
    def recall_definition() -> dict:
        return RECALL_TOOL

    def run(self, name: str, arguments: dict, reasoning: str, first_call: bool = True) -> str:
        """The result of one tool call as text. Only the first call of a reply carries the reasoning into the
        search.
        """
        if name == "search":
            query = arguments["query"]
            hits = self.backend.search(
                retriever_input(query, reasoning if first_call else None) if self.reasoning_in_query else query, self.k
            )
            return json.dumps(
                [
                    {
                        "docid": h["docid"],
                        **({"score": h["score"]} if h.get("score") is not None else {}),
                        "snippet": self.snippet(h["text"]),
                    }
                    for h in hits
                ],
                indent=2,
            )
        if name == "get_document":
            wanted, docid = arguments.get("query"), arguments["docid"]
            document = self.backend.document(
                docid, retriever_input(wanted or "", reasoning) if self.focused_reading else None
            )
            return (
                json.dumps(document, indent=2)
                if document is not None
                else json.dumps({"error": f"Document with docid '{docid}' not found"})
            )
        raise ValueError(f"Unknown tool: {name}")


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }
