# The memory: `ram`

- [How it works](#how-it-works)
- [RaMContext: one line in your agent loop](#ramcontext-one-line-in-your-agent-loop)
- [Memory: the parts](#memory-the-parts)
- [Rankers](#rankers)
- [The recall tool](#the-recall-tool)
- [Choosing the settings](#choosing-the-settings)

## How it works

<img src="../assets/overview.png" alt="RaM-BERT searches the corpus and ranks the memory. At a reset, a plain reset drops the history, a summary costs an LLM call, and RaM restores the 12 best items." width="860">

1. **Store.** After every turn, the agent's reasoning, each search result and each passage of a document that it read become *items*.
   The text is not changed. An item knows the number of its tool call, its kind, and the document it comes from.
2. **Reset.** When the context passes a threshold, the history is dropped. The question stays, and so does the newest turn, because the
   LLM has not read its results yet.
3. **Restore.** The agent's latest reasoning and the question form a query. The retriever scores all items, and the 12 best ones go
   between the question and the newest turn.

Nothing is ever deleted from the memory, so an item that was not restored this time can come back at the next reset.

## RaMContext: one line in your agent loop

```python
from ram import RaMContext

context = RaMContext("DataScience-UIBK/RaM-BERT", reset_at=24_000)
messages, tokens = [{"role": "user", "content": question}], None
while True:
    messages = context.fit(messages, tokens)
    reply = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
    tokens = reply.usage.total_tokens
    messages.append(reply.choices[0].message.model_dump(exclude_none=True))
    ...
```

Two rules: go on with the list that `fit` returns, and use one `RaMContext` per question.

| Argument | Default | Meaning |
|:---|:---|:---|
| `memory` | BM25 | a [`Memory`](#memory-the-parts) or a [ranker](#rankers): `None`, a model name, a function |
| `reset_at` | 100,000 | tokens of context that trigger a reset |
| `k` | 12 | items that come back |
| `keep_chars` | 42,000 | the newest tool results stay whole up to this many characters; the rest is cut to one line per document |
| `question` | the first user message | the text that ranks the memory together with the latest reasoning. Set it when the first message also holds long instructions |
| `recall` | `False` | the agent has the [recall tool](#the-recall-tool) |

After a reset, `context.restored` holds the items that came back, `context.resets` counts the resets, and `context.memory` is the memory.

**What `fit` understands.** Messages in the format of OpenAI's chat completions, as dictionaries. The reasoning is taken from
`reasoning_content` or `reasoning`, from `<think>` tags in the content, or, for LLMs without either, from the text before the tool call.
Tool results can be

| Content of the tool message | Stored as |
|:---|:---|
| a JSON list of `{"docid", "snippet"}` or `{"docid", "text"}` | one item per search result |
| a JSON object `{"docid", "text"}` | one item per 2,000 characters of the document, at most 40 |
| anything else | the text, in pieces of 2,000 characters |

For other message formats, use `Memory` directly and build the new context yourself; `ram.context.with_items(question, items, note)`
writes the first message.

## Memory: the parts

```python
from ram import Memory

memory = Memory("DataScience-UIBK/RaM-BERT")
memory.add_reasoning(text, step)  # notes of about 1,200 characters, cut between lines
memory.add_search_results(results, step)  # [{"docid": ..., "snippet": ...}, ...]
memory.add_document(docid, text, step)  # passages of 2,000 characters
memory.add_text(text, step)  # the output of any other tool

memory.restore(reasoning, question, k=12)  # the best items for the latest reasoning and the question
memory.search(query, k=5)  # the best items for any query
memory.recent(k=12)  # the latest items
```

All of them return `Item` objects with `text`, `kind`, `step`, `docid` and `score`; `str(item)` is what the agent reads. A text is
encoded once, when the memory is searched for the first time after it was added.

## Rankers

| Ranker | Use it when | Code |
|:---|:---|:---|
| BM25 | you want no model at all; the default | `Memory()` |
| RaM-BERT | you have a GPU, or RaM-BERT already searches your documents | `Memory("DataScience-UIBK/RaM-BERT")` |
| a loaded PyLate model | search and memory share one model | `Memory(LateInteraction(model))` |
| any sentence-transformers model | your search engine is a dense retriever | `Memory(Dense("Qwen/Qwen3-Embedding-0.6B"))` |
| a function | you have your own scores | `Memory(lambda query, texts: [...])` |

BM25 is a good start. We replayed 13,998 real resets offline and asked how often the 12 restored items contain the gold answer:
BM25 53%, RaM-BERT 50%, a random choice 43%, the latest items 40%. RaM-BERT finds items of the gold documents more often than
BM25 (23% and 10%), and it is the model that the agent already runs for its searches.

A ranker of your own needs two methods:

```python
class MyRanker:
    def encode(self, texts: list[str]) -> list: ...  # one encoding per text; the memory keeps them
    def score(self, query: str, encoded: list) -> list[float]: ...  # one score per encoding, higher is better
```

## The recall tool

With `recall`, the agent can also search its memory itself:

```python
from ram import RECALL_TOOL, RaMContext

context = RaMContext(ranker, reset_at=24_000, recall=True)
tools = [*TOOLS, RECALL_TOOL]
# when the LLM calls it:
output = context.recall(json.loads(call.function.arguments)["query"])
```

In our runs the restore did the work. With Qwen3.6-27B, the agent called the tool in 50 of 830 questions, and accuracy did not change, so
the paper's main setting is the restore alone.

## Choosing the settings

- **`reset_at`**: leave room for one more turn. We used 24K tokens of a 32K window, 48K of 64K and 120K of 196K.
- **`k`**: 12 items of at most 1,500 characters take about 4K tokens, a small part of the freed window.
- **When does it pay off?** When resets are frequent. In the paper, RaM is better than a plain reset with windows of 32K and 64K, and
  most of all on Total Recall QA, where an answer depends on many findings. With a window that most questions never fill, it does not matter
  what a reset does.
