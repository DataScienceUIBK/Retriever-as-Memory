"""A small deterministic world to test the agent without a GPU.

`SimulatedLLM` stands in for the OpenAI client. Its replies depend only on the seed and the number of the call: tool
calls (also wrong ones), answers, replies cut at their length limit, replies that are all reasoning, and refused
requests. `SimulatedServer` stands in for the retrieval server, with invented documents and BM25 as the ranker of
the memory. Two agents that send the same requests therefore see the same world, so the list of requests tells
whether they behave the same.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from types import SimpleNamespace

from openai import BadRequestError

from ram.rankers import BM25

QUESTION = "Which museum was founded in the year of the treaty, and what does {x} mean on its sign?"
WORDS = [
    "river",
    "stone",
    "club",
    "match",
    "year",
    "founded",
    "captain",
    "season",
    "village",
    "lake",
    "museum",
    "author",
    "poem",
    "treaty",
    "bridge",
    "island",
    "volcano",
    "temple",
    "coin",
    "harbor",
]


def rng(*key) -> random.Random:
    return random.Random("|".join(map(str, key)))


def words(r: random.Random, n: int) -> str:
    return " ".join(r.choice(WORDS) + (str(r.randint(0, 99)) if r.random() < 0.2 else "") for _ in range(n))


class SimulatedLLM:
    """`style` "field": the reasoning comes in its own field, as from vLLM's parser for Qwen3; "tags": it comes in
    <think> tags inside the content, as from the one for MiniMax-M2. Odd seeds give long conversations with many
    resets.
    """

    def __init__(self, seed: int, style: str) -> None:
        self.seed, self.style, self.calls = seed, style, 0
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(json.loads(json.dumps(request)))
        self.calls += 1
        r, messages = rng(self.seed, self.calls), self.requests[-1]["messages"]
        size = sum(len(str(m.get("content") or "")) for m in messages) // 4 + 100
        if r.random() < (0.005 if self.seed % 2 else 0.04):
            self.refuse(r.choice(["This model's maximum context length is exceeded"] * 4 + ["invalid request"]))
        if str(messages[-1]["content"]).startswith("You are performing a CONTEXT CHECKPOINT"):
            if r.random() < 0.15:
                self.refuse("This model's maximum context length is exceeded")
            return self.reply(
                r,
                size,
                r.choice([f"SUMMARY {words(r, 80)}", f"SUMMARY {words(r, 30)}", ""]),
                "",
                [],
                r.choice(["stop", "length"]),
            )
        if request.get("tool_choice") == "none":  # the request for a final answer
            if r.random() < 0.25:
                self.refuse("This model's maximum context length is exceeded")
            answers = ["Explanation: e\nExact Answer: X\nConfidence: 70%"] * 3 + [
                '<invoke name="search">q</invoke>',
                "I will search more.",
                "",
            ]
            return self.reply(
                r,
                size,
                r.choice(answers),
                words(r, 20) if r.random() < 0.5 else "",
                [],
                r.choice(["stop", "stop", "length"]),
            )
        reasoning = r.choice(
            ["", words(r, r.randint(5, 60)), "\n".join(words(r, r.randint(5, 120)) for _ in range(r.randint(1, 30)))]
        )
        x = r.random() * (0.74 if self.seed % 2 else 1)
        if x < 0.72:
            calls = [self.tool_call(r, i) for i in range(r.choice([1, 1, 1, 2, 3]))]
            text = words(r, 8) if r.random() < 0.3 else r.choice(["", None])
            return self.reply(r, size, text, reasoning, calls, "tool_calls" if r.random() < 0.97 else "length")
        if x < 0.86:
            stated = f"Explanation: {words(r, 12)}\nExact Answer: {words(r, 2)}\n"
            stated += f"Confidence: {r.choice(['', '**'])}{r.randint(20, 100)}%"
            return self.reply(
                r,
                size,
                stated if r.random() < 0.85 else words(r, 9),
                reasoning,
                [],
                "stop" if r.random() < 0.93 else "length",
            )
        if x < 0.95:
            return self.reply(r, size, r.choice(["", None, words(r, 10)]), reasoning or "hm", [], "length")
        return self.reply(r, size, r.choice(["", None]), reasoning, [], "stop")

    def tool_call(self, r: random.Random, i: int) -> tuple[str, str, str]:
        name, arguments = r.choices(
            [
                ("search", json.dumps({"query": words(r, r.randint(2, 9))})),
                (
                    "get_document",
                    json.dumps(
                        {"docid": str(r.randint(0, 40)), **({"query": words(r, 4)} if r.random() < 0.5 else {})}
                    ),
                ),
                ("recall", json.dumps({"query": words(r, 4)})),
                ("lookup", "{}"),
                ("search", "{not json"),
                ("get_document", "[1, 2]"),
                ("search", "[1, 2]"),
                ("recall", "[]"),
                ("search", ""),
            ],
            weights=[55, 25, 8, 2, 2, 2, 2, 2, 2],
        )[0]
        return f"call_{self.calls}_{i}", name, arguments

    def reply(self, r: random.Random, prompt_tokens: int, text: str | None, reasoning: str, calls: list, finish: str):
        field = None
        if self.style == "tags" and reasoning:  # before a tool call the closing tag may be missing
            text = f"<think>\n{reasoning}\n" + ("" if calls and r.random() < 0.5 else f"</think>\n\n{text or ''}")
        elif self.style == "field":
            field = reasoning + ("\n" if r.random() < 0.3 else "") if reasoning else None
        data = {
            "role": "assistant",
            "content": text,
            "refusal": None,
            "tool_calls": [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls]
            or None,
        }
        if self.style == "field":
            data["reasoning"] = field
        message = SimpleNamespace(
            content=text,
            tool_calls=[SimpleNamespace(id=i, function=SimpleNamespace(name=n, arguments=a)) for i, n, a in calls]
            or None,
            reasoning=field,
            model_dump=lambda: copy.deepcopy(data),
        )
        tokens = r.randint(20, 900) * (3 if r.random() < 0.05 else 1)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)],
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens, completion_tokens=tokens, total_tokens=prompt_tokens + tokens
            ),
        )

    @staticmethod
    def refuse(message: str) -> None:
        error = BadRequestError.__new__(BadRequestError)  # without the HTTP response that its constructor asks for
        Exception.__init__(error, message)
        raise error


class SimulatedServer:
    """The endpoints of harness/server.py; `post` has the signature of `RemoteBackend.post`. One request in 50
    fails.
    """

    def __init__(self, seed: int) -> None:
        self.seed, self.memories, self.queries, self.adds = seed, {}, [], 0

    def post(self, path: str, body: dict, url: str | None = None) -> dict:
        body = json.loads(json.dumps(body))
        if path == "/search":
            self.queries.append(["search", body["query"], body["k"]])
            r = rng(self.seed, "search", body["query"])
            if r.random() < 0.02:
                raise OSError("connection reset")
            return {
                "results": [
                    {
                        "docid": str(d),
                        "score": round(9 - i + r.random(), 4),
                        "text": "" if r.random() < 0.03 else self.page(d)[: r.choice([300, 1500, 3000])],
                    }
                    for i, d in enumerate(r.sample(range(40), body["k"]))
                ]
            }
        if path == "/document":
            self.queries.append(["document", body["docid"], body.get("query")])
            docid = body["docid"]
            if not docid.isdigit() or int(docid) >= 38:
                return {}
            text = self.page(int(docid))
            if body.get("query") and len(text) > 6000:
                text = (
                    f"{text[:900]}\n[... characters 900-2,000 skipped ...]\n{text[2000:4500]}"
                    f"\n[... characters 4,500-{len(text):,} skipped ...]\n"
                    "\n[Focused view of a long document: 3,400 characters shown, the start and the best passages.]"
                )
            return {"docid": docid, "text": text}
        items = self.memories.setdefault(body["sid"], [])
        if body["op"] == "add":
            self.adds += 1
            if rng(self.seed, "add", self.adds).random() < 0.02:
                raise OSError("server busy")
            items += body["items"]
        elif body["op"] == "search":
            self.queries.append(["memory", body["query"]])
            if rng(self.seed, "memory", body["query"]).random() < 0.02:
                raise OSError("server busy")
            ranker, skip = BM25(), set(body.get("skip_steps", ()))
            scores = ranker.score(body["query"], ranker.encode([i["text"] for i in items]))
            best = sorted((i for i, item in enumerate(items) if item["step"] not in skip), key=lambda i: -scores[i])[
                : body["k"]
            ]
            return {"items": [dict(items[i], score=scores[i]) for i in best]}
        return {}

    def page(self, docid: int) -> str:
        r = rng(self.seed, "page", docid)
        return f"---\ntitle: Page {docid}\n---\n{words(r, r.choice([60, 400, 1200, 2500]))}"


def fingerprint(data) -> str:
    """A short hash of a JSON value; the order of the keys does not matter."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
