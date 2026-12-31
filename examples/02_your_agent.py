"""A complete deep-research agent with RaM in one file, for any OpenAI-compatible server and your own documents.

    python examples/02_your_agent.py --docs FOLDER --model Qwen/Qwen3.6-27B --base_url http://127.0.0.1:8000/v1 \
        "Which of our projects used the 2019 sensor, and who led it?"

FOLDER holds .txt or .md files. The agent loop is the usual one; RaM is the line with `context.fit`.
"""

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI

from ram import Item, Memory, RaMContext

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the documents. Returns the 5 best passages with their file names.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }
]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("question")
p.add_argument("--docs", type=Path, required=True)
p.add_argument("--model", required=True)
p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
p.add_argument("--ranker", default="bm25", help="bm25, or DataScience-UIBK/RaM-BERT for search and memory")
p.add_argument("--reset_at", type=int, default=24_000, help="tokens of context that trigger a reset")
args = p.parse_args()

# The search engine: the same ranker over the passages of your files.
library = Memory(args.ranker)
for path in sorted(q for q in args.docs.rglob("*") if q.suffix in (".txt", ".md")):
    text = path.read_text(errors="ignore")
    library.add(Item(text[i : i + 2000], docid=path.name) for i in range(0, len(text), 2000))

client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
context = RaMContext(Memory(library.ranker), reset_at=args.reset_at)
messages, tokens = [{"role": "user", "content": args.question}], None

for _ in range(100):
    messages = context.fit(messages, tokens)  # <- RaM: store what is new; when the context is full, reset and restore
    reply = client.chat.completions.create(model=args.model, messages=messages, tools=TOOLS)
    message, tokens = reply.choices[0].message, reply.usage.total_tokens
    messages.append(message.model_dump(exclude_none=True))
    if not message.tool_calls:
        print(f"\n{message.content}\n\n[{context.step} searches, {context.resets} resets]")
        break
    for call in message.tool_calls:
        query = json.loads(call.function.arguments)["query"]
        print("search:", query)
        hits = [{"docid": i.docid, "snippet": i.text} for i in library.search(query, k=5)]
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(hits)})
