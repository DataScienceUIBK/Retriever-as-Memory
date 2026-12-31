"""Context resets with RaM, for OpenAI-style message lists.

`RaMContext.fit(messages)` is all that an agent loop needs. The functions below it are the parts, and
harness/agent.py, the agent of the paper, is built from the same parts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from ram.memory import Item, Memory, render

THINK = re.compile(r"<think>(.*?)</think>", re.S)
RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall",
        "description": (
            "Search your memory of this question: the search results, document passages and your own notes from "
            "earlier steps, including those removed from the context. Returns the 5 most relevant items, each "
            "with the step (tool call number) it comes from."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for"}},
            "required": ["query"],
        },
    },
}


def restore_note(by: str = "relevance", recall: bool = False) -> str:
    """The sentence between the question and the restored items."""
    which = {"relevance": "most relevant to your latest reasoning", "recency": "you added most recently"}[by]
    more = (
        "Use recall(query) to search your memory for more, or search the corpus again."
        if recall
        else "Search the corpus again if you need more."
    )
    return (
        "[Memory: to free context, your earlier steps on this question were removed. Below are the items from "
        f"your earlier work {which} (step = tool call number). {more}]"
    )


def split_thinking(content: str | None) -> tuple[str, str]:
    """(reasoning, visible text) of a reply that carries its reasoning in <think> blocks; an unclosed block is
    reasoning.
    """
    content = content or ""
    parts = [t.strip() for t in THINK.findall(content)]
    rest = THINK.sub("", content)
    if "<think>" in rest:
        rest, unclosed = rest.split("<think>", 1)
        parts.append(unclosed.strip())
    return "\n".join(p for p in parts if p), rest.strip()


def shorten(content: str, chars: int = 300) -> str:
    """A tool result in a few words: one line per document for a list of search results, else its first characters."""
    try:
        hits = json.loads(content)
    except ValueError:
        hits = None
    if isinstance(hits, list) and hits and all(isinstance(h, dict) and "docid" in h for h in hits):
        return "[shortened] " + "\n".join(
            f"docid {h['docid']}: {' '.join(str(h.get('snippet', '')).split())[:200]}" for h in hits
        )
    return "[shortened] " + content[:chars]


def newest_turn(messages: Sequence[dict], start: int, max_chars: int, reasoning: str = "") -> list[dict]:
    """The latest assistant reply with its tool results, which the LLM has not read yet: a reset keeps them.

    The end of the reply's reasoning stays (3,000 characters). Tool results stay whole while their total fits
    `max_chars`; the others are shortened. Empty when the messages do not end with tool results. `reasoning` is used
    when the reply's content has no <think> block, i.e. when the server returns the reasoning in its own field.
    """
    if len(messages) <= start or messages[-1].get("role") != "tool":
        return []
    j = max(i for i, m in enumerate(messages) if m.get("role") == "assistant")
    if j < start:
        return []
    thinking, visible = split_thinking(messages[j].get("content"))
    thinking = thinking or reasoning
    turn, left = (
        [dict(messages[j], content=f"<think>\n{thinking[-3000:]}\n</think>\n\n{visible}" if thinking else visible)],
        max_chars,
    )
    for m in messages[j + 1 :]:
        content = str(m.get("content") or "")
        if m.get("role") == "tool":
            if len(content) > left:
                short = shorten(content)
                m = dict(m, content=short if len(short) <= left else short[:300])
            left -= len(str(m.get("content") or ""))
        turn.append(m)
    return turn


def with_items(question: str, items: Sequence[Item], note: str) -> str:
    """The question, followed by the restored items."""
    return question if not items else "\n\n".join([question, note, *map(render, items)])


class RaMContext:
    """Keeps an agent's message list below a token limit and lets the agent continue where it was.

        context = RaMContext("DataScience-UIBK/RaM-BERT", reset_at=24_000)
        while True:
            messages = context.fit(messages, tokens)          # the only new line in the agent loop
            reply = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
            tokens = reply.usage.total_tokens
            ...

    `fit` puts everything that is new in the list into the memory. When the context has more than `reset_at` tokens,
    it returns a new list: the messages up to the first user message (the question), the `k` best items of the
    memory, and the newest turn. Go on with the list it returns. One object belongs to one question.

    memory      a `Memory`, or what `Memory` accepts as its ranker: None (BM25), a model name, a function
    question    the text that ranks the memory together with the latest reasoning; default: the first user message
    keep_chars  the newest tool results stay whole up to this many characters
    recall      True: the note after a reset mentions the recall tool. Then add `RECALL_TOOL` to your tools and answer
                its calls with `context.recall(query)`.
    """

    def __init__(
        self,
        memory: Memory | Any = None,
        *,
        reset_at: int = 100_000,
        k: int = 12,
        keep_chars: int = 42_000,
        question: str | None = None,
        recall: bool = False,
    ) -> None:
        self.memory = memory if isinstance(memory, Memory) else Memory(memory)
        self.reset_at, self.k, self.keep_chars, self.question, self.with_recall = (
            reset_at,
            k,
            keep_chars,
            question,
            recall,
        )
        self.step = 0  # tool calls so far
        self.resets = 0
        self.reasoning = ""  # of the latest reply
        self.restored: list[Item] = []  # the items of the last reset
        self._head = ""  # the first user message as it was before any reset
        self._stored = 0  # messages of the current list that are in the memory
        self._turn_steps: set[int] = set()  # tool calls of the latest reply
        self._recalls: set[str] = set()  # ids of recall calls: their results are in the memory already

    def fit(self, messages: list[dict], tokens: int | None = None) -> list[dict]:
        """`messages`, or a shorter list when they have more than `reset_at` tokens. `tokens`: the size of the
        context after the latest reply (`usage.total_tokens`); without it, the size is estimated as one token per 3
        characters.
        """
        if len(messages) < self._stored:
            raise ValueError("go on with the list that the last call of fit() returned")
        start = next(i for i, m in enumerate(messages) if m["role"] == "user") + 1
        self._head = self._head or _text(messages[start - 1])
        for m in messages[max(start, self._stored) :]:
            self._store(m)
        self._stored = len(messages)
        if tokens is None:
            size = sum(len(_text(m)) for m in messages) // 3
        else:  # the tool results after the latest reply are not counted in `tokens` yet
            last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
            size = tokens + sum(len(_text(m)) for m in messages[last + 1 :]) // 3
        if size <= self.reset_at or len(messages) <= start:
            return messages
        turn = newest_turn(messages, start, self.keep_chars, self.reasoning)
        self.restored = self.memory.restore(
            self.reasoning, self.question or self._head, self.k, self._turn_steps if turn else ()
        )
        self.resets += 1
        question = dict(
            messages[start - 1], content=with_items(self._head, self.restored, restore_note(recall=self.with_recall))
        )
        messages = [*messages[: start - 1], question, *turn]
        self._stored = len(messages)
        return messages

    def recall(self, query: str, k: int = 5) -> str:
        """The answer to a call of `RECALL_TOOL`."""
        items = self.memory.search(f"Reasoning: {self.reasoning or 'Empty'}\n\nQuery: {query}", k)
        return "\n\n".join(map(render, items)) or "Nothing in memory yet."

    def _store(self, m: dict) -> None:
        if m["role"] == "assistant":
            thinking, visible = split_thinking(_text(m))
            field = m.get("reasoning_content") or m.get("reasoning") or ""
            self.reasoning = "\n".join(t for t in (field, thinking) if t) or visible
            calls = m.get("tool_calls") or []
            self._recalls = {c["id"] for c in calls if c["function"]["name"] == "recall"}
            self._turn_steps = set()
            if calls:
                self.memory.add_reasoning(self.reasoning, self.step + 1)
        elif m["role"] == "tool":
            self.step += 1
            self._turn_steps.add(self.step)
            if m.get("tool_call_id") not in self._recalls:
                self._store_result(_text(m))

    def _store_result(self, content: str) -> None:
        """A list of {"docid", "snippet" or "text"} is a result page, {"docid", "text"} a document, anything else
        plain text.
        """
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if (
            isinstance(parsed, list)
            and parsed
            and all(isinstance(r, dict) and (r.get("snippet") or r.get("text")) for r in parsed)
        ):
            self.memory.add_search_results(parsed, self.step)
        elif isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
            self.memory.add_document(str(parsed.get("docid", "")), parsed["text"], self.step)
        else:
            self.memory.add_text(content, self.step)


def _text(message: dict) -> str:
    """The text of a message whose content is a string or a list of parts."""
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
