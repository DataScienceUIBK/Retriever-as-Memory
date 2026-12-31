"""The memory and the one-line context manager, without a model."""

import json

import pytest

from ram import (
    BM25,
    RECALL_TOOL,
    Item,
    Memory,
    RaMContext,
    newest_turn,
    render,
    shorten,
    split_document,
    split_reasoning,
)


def test_items_are_stored_word_for_word():
    reasoning = "\n".join(f"Line {i}: " + "x" * 200 for i in range(20)) + "\n" + "y" * 5000
    notes = split_reasoning(reasoning)
    assert "".join(notes).replace("\n", "") == reasoning.replace("\n", "")
    assert all(len(n) <= 2400 for n in notes)
    text = "abc " * 3000
    passages = split_document(text)
    assert "".join(passages) == text and max(map(len, passages)) == 2000
    assert len(split_document("z" * 1_000_000)) == 40


def test_marks_of_a_focused_view_are_not_content():
    view = (
        "start\n[... characters 10-2,000 skipped ...]\nmiddle\n[Focused view of a long document: 9 characters shown.]"
    )
    assert split_document(view) == ["start", "middle"]


def test_search_restore_and_recent():
    memory = Memory()
    memory.add_reasoning("The lighthouse keeper was Tom Reed.", step=1)
    memory.add_search_results(
        [{"docid": "7", "snippet": "A recipe for rye bread."}, {"docid": "8", "snippet": ""}], step=1
    )
    memory.add_document("9", "The lighthouse was built in 1851.", step=2)
    assert len(memory) == 3  # the empty snippet is not an item
    assert [i.step for i in memory.search("lighthouse", k=2)] == [1, 2] or memory.search("lighthouse", k=1)[0].step in (
        1,
        2,
    )
    assert memory.restore("When was the lighthouse built?", "Who kept it?", k=1)[0].docid == "9"
    assert memory.restore("When was the lighthouse built?", "", k=3, skip_steps={2})[0].step == 1
    assert [i.step for i in memory.recent(2)] == [2, 1]
    memory.add_reasoning("Built in 1851, so the keeper started in 1852.", step=3)  # new items after a search
    assert memory.search("keeper started 1852", k=1)[0].step == 3
    memory.clear()
    assert len(memory) == 0 and memory.search("anything") == []


def test_every_item_is_encoded_once():
    class Counting(BM25):
        seen = 0

        def encode(self, texts):
            self.seen += len(texts)
            return super().encode(texts)

    ranker = Counting()
    memory = Memory(ranker)
    for step in range(5):
        memory.add([Item(f"text {step}", step=step), Item("the same result again", step=step)])
        memory.search("text")
    assert ranker.seen == 6 and len(memory) == 10


def test_a_function_can_rank():
    memory = Memory(lambda query, texts: [len(t) for t in texts])
    memory.add([Item("short"), Item("the longest one"), Item("medium")])
    assert memory.search("ignored", k=2)[0].text == "the longest one"
    with pytest.raises(TypeError):
        Memory(42)


def test_render():
    item = Item("t" * 2000, "search result", 4, "17")
    assert str(item) == render(item) == f"(step 4, search result, docid 17) {'t' * 1500} [...]"


def test_newest_turn():
    hits = json.dumps([{"docid": "1", "snippet": "a  b\n" + "c" * 400}])
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>" + "r" * 5000 + "</think>Let me look.", "tool_calls": []},
        {"role": "tool", "content": "x" * 50},
        {"role": "tool", "content": hits},
    ]
    reply, first, second = newest_turn(messages, 1, max_chars=300)
    assert reply["content"] == f"<think>\n{'r' * 3000}\n</think>\n\nLet me look."
    assert first["content"] == "x" * 50
    assert second["content"] == shorten(hits) and second["content"].startswith("[shortened] docid 1: a b ccc")
    assert newest_turn(messages[:2], 1, 300) == []  # no tool result that the LLM has not read


def conversation(turns: int):
    """An agent loop with one search per turn. The answer is in the first result page."""
    messages = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Who built the lighthouse?"},
    ]
    for i in range(turns):
        fact = "The lighthouse was built by Tom Reed. " if i == 0 else "Weather report. "
        call = {"id": f"c{i}", "type": "function", "function": {"name": "search", "arguments": "{}"}}
        reply = {
            "role": "assistant",
            "content": "",
            "reasoning_content": f"Turn {i}: I need the builder.",
            "tool_calls": [call],
        }
        result = json.dumps([{"docid": str(i), "snippet": fact * 20}])
        yield messages, reply, {"role": "tool", "tool_call_id": call["id"], "content": result}


def test_one_line_context():
    context = RaMContext(reset_at=1000, k=3)
    messages, longest = None, 0
    for start, reply, result in conversation(30):
        messages = context.fit(messages or list(start)) + [reply, result]
        longest = max(longest, sum(len(m["content"]) for m in messages) // 3)
    assert context.resets > 3 and longest < 2000
    assert messages[0]["role"] == "system" and messages[1]["content"].startswith("Who built the lighthouse?")
    assert any("Tom Reed" in i.text for i in context.restored)  # seen in turn 0, back after every reset
    assert "Tom Reed" in messages[1]["content"] and "[Memory:" in messages[1]["content"]
    assert len(context.memory) == 2 * context.step  # one note and one search result per turn, nothing twice


def test_context_with_recall_and_other_tools():
    context = RaMContext(reset_at=10**9, recall=True)
    call = {"id": "a", "type": "function", "function": {"name": "browser", "arguments": "{}"}}
    recall = {"id": "b", "type": "function", "function": {"name": RECALL_TOOL["function"]["name"], "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "I open the page.", "tool_calls": [call]},
    ]
    messages.append({"role": "tool", "tool_call_id": "a", "content": "The bridge opened in 1932."})
    assert context.fit(messages) is messages
    assert "1932" in context.recall("When did the bridge open?")
    size = len(context.memory)
    messages += [
        {"role": "assistant", "content": "", "tool_calls": [recall]},
        {"role": "tool", "tool_call_id": "b", "content": "(step 1) ..."},
    ]
    context.fit(messages)
    assert len(context.memory) == size  # what comes from the memory is not stored again
    with pytest.raises(ValueError):
        context.fit(messages[:1])
