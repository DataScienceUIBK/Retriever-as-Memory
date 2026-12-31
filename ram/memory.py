"""The memory of one question: everything the agent has seen or written, word for word, ranked by a retriever.

Nothing is summarized. Search results, passages of the documents that were read and the agent's own reasoning become
items; the retriever ranks them against the agent's latest reasoning, and the best ones go back into the context
after a reset.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ram.rankers import Ranker, load_ranker

NOTE, RESULT, PASSAGE, TEXT = "note", "search result", "document passage", "tool result"
# Marks that a focused view puts between the shown parts of a long document (harness/reading.py); they are not content.
SKIPPED = re.compile(
    r"\n\[\.\.\. characters [\d,]+-[\d,]+ skipped \.\.\.\]\n|\n\[Focused view of a long document.*$", re.S
)


@dataclass(frozen=True)
class Item:
    """One piece of the agent's history. `step` is the number of the tool call it belongs to."""

    text: str
    kind: str = NOTE
    step: int = 0
    docid: str | None = None
    score: float | None = None

    def __str__(self) -> str:
        return render(self)


def render(item: Item, max_chars: int = 1500) -> str:
    """An item as the agent reads it: where it comes from, then its text."""
    source = f"step {item.step}, {item.kind}" + (f", docid {item.docid}" if item.docid else "")
    text = item.text if len(item.text) <= max_chars else item.text[:max_chars] + " [...]"
    return f"({source}) {text}"


def split_reasoning(text: str, size: int = 1200) -> list[str]:
    """Reasoning in notes of about `size` characters, cut between lines; a line of more than 2 x `size` is cut
    inside.
    """
    chunks, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + len(line) > size:
            chunks.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
        while len(current) > 2 * size:
            chunks.append(current[:size])
            current = current[size:]
    return [c.strip() for c in [*chunks, current] if c.strip()]


def split_document(text: str, size: int = 2000, limit: int = 40) -> list[str]:
    """The shown text of a document in passages of `size` characters, at most `limit`."""
    parts = [p for p in SKIPPED.split(text) if p and p.strip()]
    return [p[i : i + size] for p in parts for i in range(0, len(p), size)][:limit]


class Memory:
    """Stores items and ranks them.

        memory = Memory()                                 # BM25, no dependencies
        memory = Memory("DataScience-UIBK/RaM-BERT")      # the paper's retriever
        memory = Memory(lambda query, texts: [...])       # your own scores

        memory.add_reasoning("The club was founded in 1903, so ...", step=4)
        memory.add_search_results([{"docid": "17", "snippet": "..."}], step=4)
        memory.add_document("17", "full text ...", step=5)
        items = memory.restore(reasoning=latest_reasoning, question=question, k=12)

    Items are encoded when the memory is searched for the first time after they were added, and every text only once.
    """

    def __init__(
        self,
        ranker: Ranker | str | None = None,
        *,
        note_chars: int = 1200,
        passage_chars: int = 2000,
        max_passages: int = 40,
    ) -> None:
        self.ranker = load_ranker(ranker)
        self.note_chars, self.passage_chars, self.max_passages = note_chars, passage_chars, max_passages
        self.items: list[Item] = []
        self._encodings: dict[str, Any] = {}  # by text: agents find the same documents again and again
        self._encoded: list[Any] = []  # one per item

    def __len__(self) -> int:
        return len(self.items)

    # ---- write

    def add(self, items: Iterable[Item]) -> list[Item]:
        items = [i for i in items if i.text]
        self.items += items
        return items

    def add_reasoning(self, text: str, step: int = 0) -> list[Item]:
        """The agent's reasoning before a tool call."""
        return self.add(Item(t, NOTE, step) for t in split_reasoning(text or "", self.note_chars))

    def add_search_results(self, results: Sequence[dict], step: int = 0) -> list[Item]:
        """One item per result; a result is a dict with `docid` and `snippet` (or `text`)."""
        return self.add(
            Item(str(r.get("snippet") or r.get("text") or ""), RESULT, step, str(r.get("docid"))) for r in results
        )

    def add_document(self, docid: str, text: str, step: int = 0) -> list[Item]:
        """A document that the agent has read, in passages."""
        return self.add(
            Item(t, PASSAGE, step, str(docid)) for t in split_document(text, self.passage_chars, self.max_passages)
        )

    def add_text(self, text: str, step: int = 0, kind: str = TEXT) -> list[Item]:
        """The output of any other tool, in passages."""
        return self.add(Item(t, kind, step) for t in split_document(text, self.passage_chars, self.max_passages))

    # ---- read

    def search(self, query: str, k: int = 5, skip_steps: Collection[int] = ()) -> list[Item]:
        """The `k` items with the highest score for the query, best first."""
        rows = [i for i, item in enumerate(self.items) if item.step not in skip_steps]
        if not rows or k <= 0:
            return []
        added = [item.text for item in self.items[len(self._encoded) :]]
        new = list(dict.fromkeys(text for text in added if text not in self._encodings))
        if new:
            self._encodings.update(zip(new, self.ranker.encode(new)))
        self._encoded += [self._encodings[text] for text in added]
        scores = self.ranker.score(query, self._encoded)
        best = sorted(rows, key=lambda i: -float(scores[i]))[:k]
        return [replace(self.items[i], score=float(scores[i])) for i in best]

    def restore(self, reasoning: str, question: str, k: int = 12, skip_steps: Collection[int] = ()) -> list[Item]:
        """The items to put back after a reset: the ones that match the latest reasoning and the question best.
        `skip_steps`: tool calls that are still in the context, because the reset kept the newest turn.
        """
        return self.search(f"Reasoning: {reasoning or 'Empty'}\n\nQuery: {question}", k, skip_steps)

    def recent(self, k: int = 12, skip_steps: Collection[int] = ()) -> list[Item]:
        """The `k` latest items, newest first (the recency baseline of the paper)."""
        return [item for item in reversed(self.items) if item.step not in skip_steps][:k]

    def clear(self) -> None:
        self.items, self._encodings, self._encoded = [], {}, []
