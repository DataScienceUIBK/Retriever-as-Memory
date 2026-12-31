# The search agent: `harness`

- [One question](#one-question)
- [Your own documents](#your-own-documents)
- [A file of questions on a GPU node](#a-file-of-questions-on-a-gpu-node)
- [Settings](#settings)
- [How a question runs](#how-a-question-runs)
- [Run files](#run-files)
- [Another LLM or another retriever](#another-llm-or-another-retriever)

The agent is an LLM behind an OpenAI-compatible server, plus a retrieval server that holds RaM-BERT:

```text
harness/run.py ── agent.py ── LLM server (vLLM or any other)
                     │
                     └─ tools.py ── server.py ── engines.py    search over a PLAID index, snippets around the best passage
                                        │        reading.py    focused views of long documents
                                        └────── ram.Memory     one memory per question, ranked by the same RaM-BERT
```

## One question

```bash
pip install -e ".[retriever,agent]" && bash scripts/install_fast_plaid.sh
bash scripts/setup.sh        # BrowseComp-Plus: the questions and the RaM-BERT index of its 100,195 web pages (10 GB)

python -m harness.server --index work/indexes/browsecomp-plus --port 8100
vllm serve Qwen/Qwen3.6-27B --max-model-len 32768 --port 8000 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3

python -m harness.run --config configs/qwen3.6-27b_32k.yaml \
    --llm http://127.0.0.1:8000/v1 --search http://127.0.0.1:8100 "Which ...?"
```

The screen shows every search, every document, and at each reset the 12 items that come back.

## Your own documents

Put them into a Parquet file with the columns `docid` and `text`, index them, and start the server on that index:

```bash
OUT=work/indexes/mine CORPUS=mine.parquet GPUS=0 bash scripts/build_index.sh
python -m harness.server --index work/indexes/mine --corpus mine.parquet
```

A front matter with a title at the start of a text (`---`, `title: ...`, `---`) helps: the retriever sees the title with every passage of
a long document. For up to a few thousand short documents you need no server and no index:

```python
from openai import OpenAI
from harness.agent import AgentConfig, SearchAgent
from harness.tools import LocalBackend, Tools

backend = LocalBackend({"a.md": "...", "b.md": "..."}, ranker="DataScience-UIBK/RaM-BERT")  # or None for BM25
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
agent = SearchAgent(client, Tools(backend, focused_reading=False), AgentConfig(model="Qwen/Qwen3.6-27B"))
print(agent.run("Which ...?").answer)
```

## A file of questions on a GPU node

`harness.launch` starts the retrieval servers and vLLM as the `serve` section of the configuration says, answers all questions, and
stops the servers. The same command goes on with an interrupted run.

```bash
python -m harness.launch --config configs/qwen3.6-27b_32k.yaml --index work/indexes/browsecomp-plus \
    --questions work/data/browsecomp_plus/queries.tsv --out work/runs/qwen-32k-ram
```

`--dry_run` prints the commands of all servers instead of starting them. `VLLM` names the vllm executable when it lives in another
environment, `--llm_weights` a local copy of the LLM. If your servers run already, use `harness.run --questions FILE --out FOLDER`.

## Settings

One YAML file per setting in [configs/](../configs/). `--set name=value` changes single values.

| Name | Meaning |
|:---|:---|
| `policy` | what a reset puts back: `ram` (most relevant items), `recency` (latest items), `summary` (written by the LLM), `plain` (nothing); `none` never resets |
| `recall` | the agent gets the recall tool after its first reset |
| `window`, `reset_at` | tokens of the LLM's window, and the size of the context that triggers a reset |
| `keep_turn` | characters of the newest tool results that a reset keeps whole; 0 keeps only the question |
| `restore` | items that come back |
| `verify` | once per question, the agent has to confirm every condition of the question before its answer counts |
| `persist` | once per question, the agent has to go on when its stated confidence is below this value; 0 turns it off |
| `max_turns`, `max_tokens`, `max_reply_tokens` | limits per question and per reply |
| `after_cut` | after a reply that was cut at `max_reply_tokens`: `continue` with the next turn, or ask for the final `answer` |
| `fit_reply`, `final_answer`, `final_without_thinking` | how the agent uses the last tokens of a small window |
| `read_reasoning` | `false`: work without the LLM's reasoning, as with APIs that hide it |
| `temperature`, `top_p`, `top_k` | sampling |
| `k`, `reasoning_in_query`, `focused_reading` | results per search; the reasoning goes to the retriever with the query; long documents come back as a focused view |

## How a question runs

1. The LLM gets BrowseComp-Plus's prompt and the tools `search` and `get_document`.
2. A search sends `Reasoning: <the reasoning of this reply>` and `Query: <the query>` to RaM-BERT and returns 10 documents. Each one
   shows its start and the passage that fits the query best, 512 tokens in all.
3. `get_document` returns short documents whole. A document of more than 4,000 tokens comes back as its start and the best passages for
   the agent's reasoning, about 3,200 tokens; with another query the agent reads other parts.
4. After each turn, the reasoning, the results and the passages go into the memory.
5. Above `reset_at` tokens, the policy builds a new context (`_Conversation.reset` in [agent.py](../harness/agent.py)).
6. When the window or the turns run out, one last call without tools asks for the answer.

## Run files

`OUT/runs/run_<id>.json` has the fields of BrowseComp-Plus's run files, so its judge reads them, and `events`: every reset with the items
that it restored, checks, cut replies. They contain the question. If it comes from an encrypted benchmark, do not publish them.

```bash
bash scripts/judge.sh work/runs/qwen-32k-ram          # Qwen3-32B, the judge of the leaderboard
```

## Another LLM or another retriever

- **LLM**: any server with chat completions and tool calls. Copy a configuration and set `model`, `window`, `reset_at` (about 3/4 of the
  window) and vLLM's parsers for tool calls and reasoning. The agent reads the reasoning from `reasoning_content`, `reasoning` or
  `<think>` tags.
- **Late-interaction model**: `MODEL=... bash scripts/build_index.sh` and `python -m harness.server --model ...`.
- **Anything else**: an engine is an object with `search(query, k)`, `document(docid, query)` and a `ranker` for the memory;
  `RetrievalServer(engine).serve(8100)` puts it behind the same interface. `DenseSearch` in [engines.py](../harness/engines.py) is
  an example with Qwen3-Embedding-8B.
