"""RaM: Retriever-as-a-Memory, a memory harness for long-horizon search agents.

    from ram import RaMContext

    context = RaMContext(reset_at=24_000)
    messages = context.fit(messages)      # before every LLM call: store what is new, reset and restore when it is full

See README.md for the idea and docs/memory.md for every option.
"""

from ram.context import RECALL_TOOL, RaMContext, newest_turn, restore_note, shorten
from ram.memory import Item, Memory, render, split_document, split_reasoning
from ram.rankers import BM25, Dense, LateInteraction, Ranker, load_ranker

__version__ = "1.0.0"
__all__ = [
    "BM25",
    "RECALL_TOOL",
    "Dense",
    "Item",
    "LateInteraction",
    "Memory",
    "RaMContext",
    "Ranker",
    "load_ranker",
    "newest_turn",
    "render",
    "restore_note",
    "shorten",
    "split_document",
    "split_reasoning",
]
