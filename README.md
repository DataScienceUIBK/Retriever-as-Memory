<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo-light.svg" alt="RaM: Retriever as a Memory" width="430">
</picture>

### The retriever that finds documents for a search agent is also its memory.

[![Paper](https://img.shields.io/badge/Paper-PDF-d55e00)](paper/RaM.pdf)
[![Model](https://img.shields.io/badge/Model-RaM--BERT-d55e00?logo=huggingface&logoColor=white)](https://huggingface.co/DataScience-UIBK/RaM-BERT)
[![Data](https://img.shields.io/badge/Data-RaM--BERT--Data-d55e00?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/DataScience-UIBK/RaM-BERT-Data)
[![Tests](https://github.com/DataScienceUIBK/Retriever-as-Memory/actions/workflows/tests.yml/badge.svg)](https://github.com/DataScienceUIBK/Retriever-as-Memory/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-14213d)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-14213d)](LICENSE)

[Quick start](#quick-start) &nbsp;·&nbsp; [Your own agent](#ram-in-your-own-agent) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [The search agent](#the-search-agent) &nbsp;·&nbsp; [RaM-BERT](#ram-bert) &nbsp;·&nbsp; [Reproduce](docs/reproduce.md) &nbsp;·&nbsp; [Cite](#citation)

</div>

<p align="center"><img src="assets/reset.gif" alt="The context fills up and is reset; RaM-BERT ranks the memory and the 12 best items come back" width="860"></p>

Agents that search for a long time run out of context. The usual ways out lose information: a reset throws the history away, and a
summary keeps only what an LLM considered important *before* it knew what would matter.

**RaM** (Retriever-as-Memory) keeps everything outside the context and decides later. Every search result, every passage and every
reasoning step is stored word for word. When the context is full, it is reset, the agent's latest reasoning becomes a query, and the
retriever that the agent already uses for its searches brings the 12 best items back.

- **No extra LLM call, no separate memory model, no training of the agent.** A restore is one retrieval step over a few hundred items.
- **Works with any LLM that calls tools** and with any ranker: RaM-BERT, BM25, an embedding model, or your own function.
- **[RaM-BERT](https://huggingface.co/DataScience-UIBK/RaM-BERT)** is the retriever that we trained for both jobs: 179M parameters,
  late interaction, trained on searches that LLM agents wrote, with the reasoning in front of the query.

This repository holds the memory as a small Python library, the complete search agent, the training code of the retriever, and
everything that is needed to reproduce the paper [*Retriever as a Memory: A Harness for Optimizing Memory Context for Long-Horizon
Search Agents*](paper/RaM.pdf).

## Quick start

```bash
pip install git+https://github.com/DataScienceUIBK/Retriever-as-Memory
```

The library has no dependencies; its default ranker is BM25. For RaM-BERT, install the `retriever` extra
([installation](docs/installation.md)):

```bash
pip install "retriever-as-memory[retriever] @ git+https://github.com/DataScienceUIBK/Retriever-as-Memory"
```

```python
from ram import Memory

memory = Memory("DataScience-UIBK/RaM-BERT")  # or Memory() for BM25
memory.add_reasoning("Cape Dorn fits: built in 1851. Next: who taught Tom Reed?", step=4)
memory.add_search_results([{"docid": "12", "snippet": "Cape Dorn lighthouse, built in 1851 by ..."}], step=4)
memory.add_document("48", "Tom Reed learned his trade in Hull ...", step=5)

for item in memory.restore(reasoning="I need the town where Reed learned.", question="In which town did ...?", k=12):
    print(item)  # (step 5, document passage, docid 48) Tom Reed learned ...
```

**See a real reset.** [examples/03_reset.py](examples/03_reset.py) replays one reset of the paper on a public question. The agent had
the right answer in mind at step 3 and again at step 18, but after 25 tool calls it is about to start over. Its memory holds 291 items:

```text
$ python examples/03_reset.py --ram_bert
Answer:   Calydon
Recency (the 12 latest items): 0 of 12 restored items name the answer
BM25: 2 of 12 restored items name the answer
RaM-BERT: 4 of 12 restored items name the answer
  * step  3  note           ...  Evenus could be "Pleuron", "Thermos", "Calydon"? Wait, let's see. In Greek mythology, the
  * step 18  note           ... e slaying of Ismene by a character from Calydon vase painting". Use phrase: "Calydonian pa
  * step  8  note           ... mene", and the slayer is an exile from "Calydon" (which is near Evenus). Which character i
  * step 11  note           ... gion of Aetolia or Acarnania. The city "Calydon" is indeed in Aetolia, near the river Even
```

## RaM in your own agent

One new line in the agent loop. `RaMContext` reads OpenAI-style message lists, stores what is new, and returns a shorter list when the
context is full:

```python
from ram import RaMContext

context = RaMContext("DataScience-UIBK/RaM-BERT", reset_at=24_000)  # tokens; about 3/4 of the window
tokens = None

while True:
    messages = context.fit(messages, tokens)  # <- store, and when full: reset and restore
    reply = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
    tokens = reply.usage.total_tokens
    ...  # append the reply, run its tool calls, as before
```

[examples/02_your_agent.py](examples/02_your_agent.py) is a complete deep-research agent over a folder of your documents in 60 lines.
[docs/memory.md](docs/memory.md) explains every option, the optional `recall` tool, and how to share one model between search and memory.

## Results

<p align="center"><img src="assets/results.png" alt="Left: the same agent with a plain reset and with RaM. Right: evidence ranking of RaM-BERT and other retrievers." width="860"></p>

**The same agent, different context policies.** All rows use the same LLM (Qwen3.6-27B), tools and retriever, and differ only in what
the new context receives at a reset. BrowseComp-Plus: 830 questions, accuracy judged by Qwen3-32B. Total Recall QA: 169 questions,
exact match.

| After a reset, the context gets back | Extra LLM calls | BrowseComp-Plus, 32K window | 64K window | Total Recall QA |
|:---|:---:|:---:|:---:|:---:|
| nothing (plain reset) | 0 | 77.7 &nbsp; 78.1 &nbsp; 79.8 | 83.6 | 37.3 |
| the 12 latest items | 0 | 77.1 | – | – |
| a summary written by the LLM | 1 per reset | 80.1 | – | – |
| **the 12 most relevant items (RaM)** | **0** | **79.8** &nbsp; **80.4** &nbsp; **81.2** | **86.0** | **49.1** |

The three numbers at 32K are repeated pairs of runs. RaM uses as many tokens as a plain reset (508K and 510K per question), the LLM
summary uses 664K. RaM helps when the window is small for the task: with MiniMax-M2.5 and its 196K window, only one question in five
reaches a reset, and RaM and a plain reset are about equally good (86.8 and 87.4).

**Complete systems on BrowseComp-Plus.**

| Agent | LLM | Window | Accuracy | Evidence recall |
|:---|:---|:---:|:---:|:---:|
| **Ours, RaM + recall tool** | MiniMax-M2.5 (229B) | 196K | **88.19** | **89.19** |
| **Ours, RaM** | Qwen3.6-27B | 64K | **86.02** | **86.00** |
| **Ours, RaM** | Qwen3.6-27B | 32K | 80.36 | 82.56 |
| Best other system with an open-weights LLM below 750B parameters* | gpt-oss-120b | – | 72.53 | 72.84 |

\* [Public leaderboard](https://huggingface.co/spaces/Tevatron/BrowseComp-Plus) of December 31, 2026. With the judge of
[CLM](https://arxiv.org/abs/2609.37725) (Qwen3.5-27B), the 32K run reaches 82.2; CLM reports 59.4 for its own agent with the same LLM
and window.

Every accuracy can be recomputed from the judge's decisions for each question in [results/](results/).

## The search agent

`harness/` is the agent of the paper: an LLM behind any OpenAI-compatible server, a search tool and a document reader on top of
RaM-BERT, and the context policies `ram`, `plain`, `summary` and `recency`.

```bash
pip install -e ".[retriever,agent]" && bash scripts/install_fast_plaid.sh
bash scripts/setup.sh                                                   # BrowseComp-Plus and its RaM-BERT index (10 GB)

python -m harness.server --index work/indexes/browsecomp-plus &         # search + reader + memory on one GPU
vllm serve Qwen/Qwen3.6-27B --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 &

python -m harness.run --config configs/qwen3.6-27b_32k.yaml "Which ...?"   # one question, every step on the screen
```

`harness.launch` starts all servers on a node with 4 GPUs, answers a file of questions and stops them again;
[docs/agent.md](docs/agent.md) shows this, every setting, and how to search your own documents.

## RaM-BERT

```python
from pylate import models

model = models.ColBERT("DataScience-UIBK/RaM-BERT", trust_remote_code=True)
query = "Reasoning: The keeper's teacher worked in Hull, so I need ...\n\nQuery: Tom Reed apprentice Hull"
query_vectors = model.encode([query], is_query=True, prompt_name="query")
document_vectors = model.encode(["Tom Reed learned his trade ..."], is_query=False, prompt_name="document")
```

The model puts late interaction and a dense embedding into one list of token vectors, so any late-interaction index works with it.
It ranks the evidence of BrowseComp-Plus better than every retriever in the benchmark's table, among them models with 8B parameters.

**Train it, or train your own** on the searches of your agent. The run of the paper takes one hour on 4 x H100:

```bash
pip install -e ".[train]" && pip install flash-attn==2.8.3 --no-build-isolation
bash scripts/train.sh --smoke      # 5 steps, to check the installation
bash scripts/train.sh              # -> work/ckpt/ram-bert
```

[docs/retriever.md](docs/retriever.md) covers the architecture, the data format, the LLM labels behind the 156,092 training examples,
and the index.

## What is where

| Folder | Content |
|:---|:---|
| [`ram/`](ram/) | the memory: `Memory`, `RaMContext`, rankers. 600 lines, no dependencies |
| [`harness/`](harness/) | the search agent, its retrieval server, and the index of a collection |
| [`train/`](train/) | model, loss and training of RaM-BERT; labelling of agent searches with an LLM |
| [`configs/`](configs/) | the settings of the paper's runs |
| [`scripts/`](scripts/) | download, index, judge, train |
| [`examples/`](examples/) | memory, your own agent, a real reset, the retriever |
| [`results/`](results/) | all runs of the paper with the decision of the judge for every question |
| [`benchmarks/`](benchmarks/) | Total Recall QA and the judge of BrowseComp-Plus |
| [`tests/`](tests/) | run on a CPU in seconds; they check that the agent sends the same requests as the code of the paper's runs |

## Citation

```bibtex
@article{abdallah2026ram,
  title   = {Retriever as a Memory: A Harness for Optimizing Memory Context for Long-Horizon Search Agents},
  author  = {Abdallah, Abdelrahman and Ali, Mohammed and Holdcroft, Jamie and Abdul-Mageed, Muhammad and Jatowt, Adam},
  year    = {2026}
}
```

## License and thanks

Code and model are released under the [Apache License 2.0](LICENSE). The data keeps the licences of its sources, which its
[card](https://huggingface.co/datasets/DataScience-UIBK/RaM-BERT-Data) lists.

This work builds on [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus), [AgentIR](https://github.com/texttron/AgentIR),
[OpenResearcher](https://huggingface.co/OpenResearcher), [Total Recall QA](https://github.com/mahta-r/total-recall-qa),
[PyLate](https://github.com/lightonai/pylate) and [FastPlaid](https://github.com/lightonai/fast-plaid),
[ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) and [vLLM](https://github.com/vllm-project/vllm).
A project of the University of Innsbruck, UNSW Sydney and the University of British Columbia.
