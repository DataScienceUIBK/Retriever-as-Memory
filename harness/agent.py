"""The agent: an LLM that searches step by step, and the context policy that decides what it sees next.

One question is one conversation with an OpenAI-compatible chat server. Before every call the agent checks the size
of the context. Above `reset_at` tokens the history is dropped, and the policy builds a new context:

    policy       the new context holds the question, the newest turn (keep_turn) and ...
    none         (no reset: the history stays until the window is full)
    plain        nothing else
    summary      a summary that the LLM writes with the compaction prompt of OpenAI Codex
    recency      the 12 latest items of the memory
    ram          the 12 items of the memory that the retriever ranks highest for the agent's latest reasoning

`recall` adds a tool with which the agent searches its memory itself; `summary` can be combined with it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from harness import prompts
from harness.tools import Tools, retriever_input
from ram import Item, newest_turn, render, restore_note, split_document, split_reasoning
from ram.context import split_thinking, with_items
from ram.memory import NOTE, PASSAGE, RESULT

POLICIES = ("none", "plain", "summary", "recency", "ram")
CONFIDENCE = re.compile(r"Confidence:\s*\**\s*(\d+)")


@dataclass(frozen=True)
class AgentConfig:
    """The settings of one run. configs/ holds the ones of the paper."""

    model: str
    # ---- context
    policy: str = "ram"
    recall: bool = False  # the agent gets the recall tool after its first reset
    window: int = 32_768  # tokens of the LLM's context window
    reset_at: int = 24_000  # tokens of context that trigger a reset
    keep_turn: int = (
        42_000  # characters of the newest tool results that a reset keeps whole; 0: the reset keeps only the question
    )
    restore: int = 12  # items that a reset restores
    summary_tokens: int = 4_096
    read_reasoning: bool = True  # False: work without the LLM's reasoning, as with an API that hides it
    # ---- answer checks
    verify: bool = True  # ask once to confirm every condition of the question before the answer counts
    persist: int = 80  # ask once to go on when the stated confidence is below this; 0: never
    # ---- length limits
    max_turns: int = 100  # LLM calls per question
    max_tokens: int = 400_000  # generated tokens per question
    max_reply_tokens: int = 16_384  # generated tokens per reply
    after_cut: str = (
        "continue"  # a reply cut at this limit: "continue" with the next turn, or ask for the final "answer"
    )
    fit_reply: bool = True  # limit a reply to the room that is left in the window
    final_answer: bool = True  # ask for an answer when the window or the turns run out
    final_without_thinking: bool = True  # ask for it with the LLM's thinking turned off
    # ---- sampling
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int | None = 20

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy {self.policy!r} is not one of {POLICIES}")
        if self.after_cut not in ("continue", "answer"):
            raise ValueError("after_cut is 'continue' or 'answer'")
        if self.recall and self.policy in ("none", "plain"):
            raise ValueError(f"recall needs a policy with a memory, not {self.policy!r}")

    @property
    def has_memory(self) -> bool:
        return self.policy in ("ram", "recency") or self.recall


@dataclass
class Run:
    """What the agent did for one question. `steps` has the format of BrowseComp-Plus's run files."""

    question: str
    answer: str = ""
    status: str = "incomplete"  # completed, incomplete (no turn left), length or context_exceeded
    steps: list[dict] = field(default_factory=list)  # {"type": "reasoning" | "tool_call" | "output_text", ...}
    events: list[dict] = field(default_factory=list)  # resets, checks, cut replies: {"event", "after_step", ...}
    usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0}
    )

    @property
    def tool_calls(self) -> list[dict]:
        return [s for s in self.steps if s["type"] == "tool_call"]


class SearchAgent:
    """Answers questions with an OpenAI client and the tools of harness/tools.py. Safe to share between threads.

    agent = SearchAgent(OpenAI(base_url=..., api_key=...), Tools(backend), AgentConfig(model=...))
    run = agent.run("Which ...?")
    """

    def __init__(
        self, client: Any, tools: Tools, config: AgentConfig, listener: Callable[[str, Any], None] | None = None
    ) -> None:
        self.client, self.tools, self.config = client, tools, config
        self.listener = listener  # called with ("reasoning" | "tool_call" | "reset" | ..., data), for a live display

    def run(self, question: str, prompt: str | None = None) -> Run:
        return _Conversation(self, question, prompt).run()


class _Conversation:
    def __init__(self, agent: SearchAgent, question: str, prompt: str | None) -> None:
        self.client, self.tools, self.config, self.listener = agent.client, agent.tools, agent.config, agent.listener
        template = prompt or (prompts.QUESTION if self.tools.get_document else prompts.QUESTION_SEARCH_ONLY)
        self.question = question
        self.head = template.format(Question=question)  # the first message; every reset starts from it
        self.messages: list[dict] = [{"role": "user", "content": self.head}]
        self.result = Run(question)
        self.memory = self.tools.backend.memory() if self.config.has_memory else None
        self.items: list[Item] = []  # everything that went into the memory, in order
        self.tokens, self.new_chars = 0, 0  # context after the last call, characters added since
        self.reasoning = ""  # of the latest reply
        self.step = 0  # tool calls so far
        self.turn_steps: set[int] = set()  # tool calls of the latest reply
        self.was_reset = False
        self.answered = False  # the latest thing that happened is an answer in visible text
        self.first_answer = ""  # the answer before the verification
        self.unsure_answer = ""  # the answer before the push to go on

    # ------------------------------------------------------------------------------------------------------- the loop

    def run(self) -> Run:
        try:
            status = self.loop()
        finally:
            if self.memory is not None:
                self.forget()
        earlier = self.unsure_answer or self.first_answer
        if earlier and not self.answered:  # a check or a push that ended without a new answer: the earlier one counts
            self.event("earlier answer kept", status=status)
            self.record("output_text", earlier)
            status = "stop"
        self.result.status = {"stop": "completed", "tool_calls": "incomplete", None: "incomplete"}.get(status, status)
        texts = [s["output"] for s in self.result.steps if s["type"] == "output_text"]
        self.result.answer = texts[-1] if texts else ""
        return self.result

    def loop(self) -> str | None:
        """Runs the conversation; returns the finish reason of the last reply."""
        config, status, request = self.config, None, {}
        for turn in range(config.max_turns):
            left = config.max_tokens - self.result.usage["completion_tokens"]
            if left <= 0:
                return status
            request = self.request(max_tokens=min(left, config.max_reply_tokens))
            if config.policy != "none" and self.size > config.reset_at and len(self.messages) > 1:
                self.reset(request)
            if config.recall and self.was_reset:
                request["tools"] = request["tools"] + [self.tools.recall_definition()]
            if config.fit_reply:
                request["max_tokens"] = max(1024, min(request["max_tokens"], config.window - self.size - 512))
            if config.final_answer and self.size + 8192 > config.window:
                return self.final_answer(request, "the window is nearly full") or "context_exceeded"
            reply = self.call(request)
            if reply is None:
                return (
                    self.final_answer(request, "call refused") if config.final_answer else None
                ) or "context_exceeded"
            status, calls, text = self.read(reply)
            budget_left = self.result.usage["completion_tokens"] < config.max_tokens

            if (
                status == "length"
                and not calls
                and config.after_cut == "continue"
                and request["max_tokens"] >= config.max_reply_tokens
                and budget_left
            ):
                if not self.messages[-1].get("content"):
                    self.messages.pop()  # cut while thinking: nothing to keep
                self.say(prompts.CUT_REPLY.format(n=config.max_reply_tokens))
                self.event("reply cut, the agent continues")
                continue
            if status == "length" and config.final_answer and budget_left:
                return self.final_answer(request, "the reply hit its length limit") or "length"
            if (
                config.final_without_thinking
                and config.final_answer
                and not text
                and not calls
                and status in ("stop", "length")
            ):
                return self.final_answer(request, "the reply had no answer") or status
            if status == "tool_calls" and calls:
                self.use_tools(calls)
            elif not self.check_answer(status, text, turn):
                return status
        if config.final_answer and config.policy != "none" and status in ("tool_calls", "length"):
            return self.final_answer(request, "no turn is left") or status
        return status

    @property
    def size(self) -> int:
        """Tokens in the context: exact up to the last reply, then one token per 3 characters (an overestimate)."""
        return self.tokens + self.new_chars // 3

    def check_answer(self, status: str, text: str, turn: int) -> bool:
        """True when the agent has to go on: its answer is checked once, and an unsure answer gets one more push."""
        config = self.config
        if status != "stop" or not text:
            return False
        if config.verify and not self.first_answer and turn + 1 < config.max_turns:
            self.first_answer = text
            self.say(prompts.VERIFY)
            self.event("verification")
            return True
        stated = CONFIDENCE.findall(text)
        if (
            config.persist
            and not self.unsure_answer
            and stated
            and int(stated[-1]) < config.persist
            and turn + 5 < config.max_turns
        ):
            self.unsure_answer = text
            self.say(prompts.PERSIST.format(n=config.persist, left=config.max_turns - turn - 1))
            self.event("push to go on", confidence=int(stated[-1]))
            return True
        return False

    # ------------------------------------------------------------------------------------------------------- the memory

    def use_tools(self, calls: list) -> None:
        """Runs the tool calls of a reply and stores the reasoning and the results in the memory."""
        first, new = self.step + 1, []
        self.turn_steps = set(range(first, first + len(calls)))
        if self.memory is not None:
            new += [Item(t, NOTE, first) for t in split_reasoning(self.reasoning)]
        for i, call in enumerate(calls):
            self.step += 1
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
                if name == "recall" and self.memory is not None:
                    found = self.memory.search(retriever_input(arguments["query"], self.reasoning), 5)
                    output = "\n\n".join(map(render, found)) or "Nothing in memory yet."
                else:
                    output = self.tools.run(name, arguments, self.reasoning, first_call=i == 0)
                    if self.memory is not None:
                        new += self.items_of(name, output)
            except Exception as e:
                output = f"Error executing {name}: {e}"
            self.record("tool_call", output, name, call.function.arguments)
            self.messages.append({"role": "tool", "tool_call_id": call.id, "name": name, "content": output})
            self.new_chars += len(output)
        if new:
            self.items += new
            try:
                self.memory.add(new)
            except Exception as e:
                self.event("memory error", error=str(e))

    def items_of(self, tool: str, output: str) -> list[Item]:
        """A tool result as memory items: one per search result, one per 2,000 characters of a document."""
        parsed = json.loads(output)
        if tool == "search":
            return [Item(h["snippet"], RESULT, self.step, h["docid"]) for h in parsed if h["snippet"]]
        if tool == "get_document" and parsed.get("text"):
            return [Item(t, PASSAGE, self.step, parsed["docid"]) for t in split_document(parsed["text"])]
        return []

    def forget(self) -> None:
        try:
            self.memory.clear()
        except Exception:
            pass

    def reset(self, request: dict) -> None:
        """Drops the history and builds the new context of the policy."""
        config = self.config
        dropped = sum(m["role"] == "tool" for m in self.messages)
        turn = newest_turn(self.messages, 1, config.keep_turn, self.reasoning) if config.keep_turn else []
        head = self.head
        if config.policy == "summary":
            upto = (
                max(i for i, m in enumerate(self.messages) if m["role"] == "assistant") if turn else len(self.messages)
            )
            summary = self.summarize(request, self.messages[:upto])
            head += f"\n\n{prompts.SUMMARY_PREFIX}\n{summary}" if summary else ""
        restored: list[Item] = []
        if self.memory is not None:
            skip = self.turn_steps if turn else set()  # these items are in the kept turn
            try:
                if config.policy == "recency":
                    restored = [i for i in reversed(self.items) if i.step not in skip][: config.restore]
                else:
                    restored = self.memory.search(retriever_input(self.question, self.reasoning), config.restore, skip)
            except Exception as e:
                self.event("memory error", error=str(e))
        note = restore_note("recency" if config.policy == "recency" else "relevance", config.recall)
        self.messages[:] = [{"role": "user", "content": with_items(head, restored, note)}, *turn]
        self.tokens, self.new_chars = 0, sum(len(str(m.get("content") or "")) for m in self.messages) if turn else 0
        self.was_reset = True
        self.event("reset", dropped_tool_results=dropped, restored=[vars(i) for i in restored], kept_messages=len(turn))

    def summarize(self, request: dict, history: list[dict]) -> str:
        """The summary baseline: one LLM call over the history; "" when even a shortened history does not fit."""
        history = [
            m for m in history if not (m["role"] == "assistant" and not m.get("content") and not m.get("tool_calls"))
        ]
        max_tokens = max(1024, min(self.config.summary_tokens, self.config.window - self.tokens - 512))
        for limit in (None, 15000, 3000, 300):
            messages = [_cut(m, limit) if m["role"] == "tool" else m for m in history] + [
                {"role": "user", "content": prompts.COMPACT}
            ]
            reply = self.create(
                {
                    **request,
                    "messages": messages,
                    "tool_choice": "none",
                    "max_tokens": max_tokens,
                    **self.no_thinking(request),
                }
            )
            if reply is not None:
                return split_thinking(reply.choices[0].message.content)[1].strip()
        return ""

    # ------------------------------------------------------------------------------------------------------- LLM calls

    def request(self, max_tokens: int) -> dict:
        config = self.config
        return {
            "model": config.model,
            "messages": self.messages,
            "tools": self.tools.definitions(),
            "max_tokens": max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            **({"extra_body": {"top_k": config.top_k}} if config.top_k else {}),
        }

    @staticmethod
    def no_thinking(request: dict) -> dict:
        return {"extra_body": {**request.get("extra_body", {}), "chat_template_kwargs": {"enable_thinking": False}}}

    def create(self, request: dict) -> Any:
        """The server's completion, or None when it refuses the request as too long."""
        from openai import BadRequestError

        try:
            reply = self.client.chat.completions.create(**request)
        except BadRequestError as e:
            self.refusal = str(e)
            return None
        usage = getattr(reply, "usage", None)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.result.usage[key] += getattr(usage, key, 0) or 0
        self.result.usage["llm_calls"] += 1
        return reply

    def call(self, request: dict) -> Any:
        """One turn of the agent; a call that does not fit is tried once more with a short reply."""
        reply = self.create(request)
        if reply is None and "context" in self.refusal.lower() and request["max_tokens"] > 4096:
            request["max_tokens"] = 4096
            reply = self.create(request)
        if reply is not None and getattr(reply, "usage", None) is not None:
            self.tokens, self.new_chars = (reply.usage.prompt_tokens or 0) + (reply.usage.completion_tokens or 0), 0
        return reply

    def read(self, reply: Any) -> tuple[str, list, str]:
        """Adds a reply to the context; returns its finish reason, tool calls and visible text."""
        choice = reply.choices[0]
        message = choice.message.model_dump()
        self.reasoning, text = _reasoning_and_text(message)
        if not self.config.read_reasoning:
            self.reasoning = ""
        if self.reasoning:
            self.record("reasoning", [self.reasoning])
        kept = {k: message[k] for k in ("role", "content", "tool_calls") if message.get(k) is not None}
        if kept.get("content") and kept["content"].count("<think>") > kept["content"].count("</think>"):
            kept["content"] = kept["content"].rstrip() + "\n</think>"  # as the chat templates write earlier turns
        self.messages.append(kept)
        if text:
            self.record("output_text", text)
        return choice.finish_reason, choice.message.tool_calls or [], text

    def final_answer(self, request: dict, why: str) -> str | None:
        """One last call without tools. Older tool results are cut to 300 characters; the last three stay whole and
        are cut only when the call is refused. Returns its finish reason, or None without an answer.
        """
        config, messages = self.config, list(self.messages)
        if config.final_without_thinking:
            while (
                messages
                and messages[-1]["role"] == "assistant"
                and not messages[-1].get("content")
                and not messages[-1].get("tool_calls")
            ):
                messages.pop()
        latest = [i for i, m in enumerate(messages) if m["role"] == "tool"][-3:]
        prompt = prompts.FINAL + (prompts.FINAL_BRIEF if config.final_without_thinking else "")
        options = {"tool_choice": "none", "max_tokens": min(16384, request["max_tokens"])}
        if config.final_without_thinking:
            options = {"tool_choice": "none", "max_tokens": 8192, **self.no_thinking(request)}
        self.event("final answer requested", reason=why)
        follow_up: list[dict] = []
        for attempt in range(2):
            for limit in (None, 60000, 15000, 3000, 300):
                history = [
                    _cut(m, limit if i in latest else 300) if m["role"] == "tool" else m for i, m in enumerate(messages)
                ]
                reply = self.create(
                    {**request, "messages": [*history, {"role": "user", "content": prompt}, *follow_up], **options}
                )
                if reply is not None:
                    break
            else:
                return None
            reasoning, text = _reasoning_and_text(reply.choices[0].message.model_dump())
            if reasoning:
                self.record("reasoning", [reasoning])
            if text:
                self.record("output_text", text)
            called_a_tool = "<invoke" in text  # with tools off, a tool call comes back as text
            no_answer = config.final_without_thinking and "exact answer" not in text.lower()
            if attempt or not (called_a_tool or no_answer):
                break
            self.event("final answer requested again")
            follow_up = [
                {"role": "assistant", "content": text},
                {"role": "user", "content": prompts.NO_TOOLS if called_a_tool else prompts.ANSWER_NOW},
            ]
        return reply.choices[0].finish_reason if text else None

    # ------------------------------------------------------------------------------------------------------- the record

    def say(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        self.new_chars += len(text)

    def record(self, kind: str, output: Any, tool: str | None = None, arguments: str | None = None) -> None:
        self.result.steps.append({"type": kind, "tool_name": tool, "arguments": arguments, "output": output})
        self.answered = kind == "output_text"
        if self.listener:
            self.listener(kind, self.result.steps[-1])

    def event(self, name: str, **details: Any) -> None:
        self.result.events.append({"event": name, "after_step": self.step, **details})
        self.answered = False
        if self.listener:
            self.listener(name, self.result.events[-1])


def _reasoning_and_text(message: dict) -> tuple[str, str]:
    """The reasoning of a reply (its own field, <think> blocks in the content, or both) and its visible text."""
    thinking, text = split_thinking(message.get("content"))
    field_text = message.get("reasoning_content") or message.get("reasoning") or ""
    return "\n".join(t for t in (field_text, thinking) if t), text


def _cut(message: dict, limit: int | None) -> dict:
    text = str(message.get("content", ""))
    return (
        message
        if limit is None or len(text) <= limit
        else dict(message, content=text[:limit] + " [... cut to fit the context]")
    )
