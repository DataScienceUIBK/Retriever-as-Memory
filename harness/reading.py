"""Reading long documents: query-focused snippets of search results and focused views for `get_document`.

Web pages are long (BrowseComp-Plus: 8,700 tokens on average, up to 280,000), and the answer is rarely in their
first lines. Both functions cut a document into overlapping windows, let the retriever score the windows against the
agent's reasoning and query, and show the start of the document with the best windows. They never change the ranking
of the search.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field

from ram.rankers import LateInteraction, maxsim

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def title_line(text: str) -> str:
    """The "title: ..." line of a document's front matter ("---" block), or an empty string."""
    match = FRONT_MATTER.match(text)
    return next((line for line in match.group(1).split("\n") if line.startswith("title:")), "")[:200] if match else ""


def token_windows(n: int, size: int, stride: int) -> list[tuple[int, int]]:
    """Windows over n tokens, one every `stride` tokens, without a last one that the window before it already
    holds.
    """
    overlap = size - stride
    return [(s, min(s + size, n)) for s in range(0, max(n, 1), stride) if s == 0 or s + overlap < n]


@dataclass
class _Document:
    spans: list[tuple[int, int]]  # characters of every window
    vectors: list | None  # None: the document is short enough to be shown as it is
    head_end: int  # characters of the part that is always shown
    whole_end: int  # characters of the part that is visible anyway


@dataclass
class Reader:
    """Shows a document as its first `head` tokens plus its best windows of `size` tokens (one starts every `stride`
    tokens).

    whole     documents up to this many tokens are shown as they are
    budget    tokens of windows in a focused view
    """

    ranker: LateInteraction
    head: int = 256
    size: int = 320
    stride: int = 160
    whole: int = 4000
    budget: int = 3200
    max_document_tokens: int = 131_072
    cache_size: int = 500
    _cache: OrderedDict = field(default_factory=OrderedDict, repr=False)

    def _document(self, docid: str, text: str) -> _Document:
        if docid in self._cache:
            self._cache.move_to_end(docid)
            return self._cache[docid]
        offsets = self.ranker.model.tokenizer(
            text[: self.max_document_tokens * 12],
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_document_tokens,
        )["offset_mapping"]
        spans = (
            [(offsets[s][0], offsets[e - 1][1]) for s, e in token_windows(len(offsets), self.size, self.stride)]
            if offsets
            else [(0, 0)]
        )
        end = lambda tokens: offsets[min(tokens, len(offsets)) - 1][1] if tokens and offsets else 0  # noqa: E731
        vectors = None
        if len(spans) > 1 and len(offsets) > self.whole:
            title = title_line(text)
            vectors = self.ranker.encode(
                [text[s:e] if i == 0 or not title else f"{title}\n{text[s:e]}" for i, (s, e) in enumerate(spans)]
            )
        self._cache[docid] = _Document(spans, vectors, end(self.head), end(self.whole))
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return self._cache[docid]

    def snippet(self, query_vectors, docid: str, text: str) -> str:
        """The start of the document and its best window. The whole document when the best window is visible
        anyway.
        """
        d = self._document(docid, text)
        if d.vectors is None:
            return text
        best = int(maxsim(query_vectors, d.vectors, self.ranker.model.device).argmax())
        start, end = d.spans[best]
        if best == 0 or end <= d.whole_end:
            return text
        return f"{text[: d.head_end]}\n[...]\n{text[max(start, d.head_end) : end]}"

    def focus(self, query_vectors, docid: str, text: str) -> str:
        """The start of the document and its best windows, without overlap, in the order of the document."""
        d = self._document(docid, text)
        if d.vectors is None:
            return text
        picked: list[tuple[int, int]] = []
        for i in maxsim(query_vectors, d.vectors, self.ranker.model.device).argsort(descending=True).tolist():
            start, end = d.spans[i]
            if end <= d.head_end or any(start < b and a < end for a, b in picked):
                continue
            picked.append((max(start, d.head_end), end))
            if len(picked) * self.size >= self.budget:
                break
        parts, position = [text[: d.head_end]], d.head_end
        for start, end in sorted(picked):
            parts += [
                f"\n[... characters {position:,}-{start:,} skipped ...]\n" if start > position else "",
                text[start:end],
            ]
            position = end
        if position < len(text):
            parts.append(f"\n[... characters {position:,}-{len(text):,} skipped ...]\n")
        shown = sum(b - a for a, b in picked) + d.head_end
        return (
            "".join(parts)
            + f"\n[Focused view of a long document: {shown:,} of {len(text):,} characters shown, the start and the "
            "passages most relevant to your current reasoning and query. Call get_document again with a different "
            "query to read other parts.]"
        )
