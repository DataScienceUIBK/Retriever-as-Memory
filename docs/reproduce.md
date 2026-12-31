# Reproduce the paper

- [Preparation](#preparation)
- [BrowseComp-Plus](#browsecomp-plus)
- [The retriever](#the-retriever)
- [Total Recall QA](#total-recall-qa)
- [What to expect](#what-to-expect)

The answers of all runs were judged for every question, and [results/](../results/) has the decisions. You can check every accuracy, or
compare two runs question by question, without a GPU:

```bash
python results/compare.py
python results/compare.py qwen-32k_ram_pair2 qwen-32k_plain_pair2
```

## Preparation

Hardware: one node with 4 x H100 (80 GB). [Install](installation.md) the retriever environment and a vLLM environment, then:

```bash
bash scripts/setup.sh
export VLLM=.../bin/vllm VLLM_PYTHON=.../bin/python
```

BrowseComp-Plus is published in encrypted form to keep it out of training data. `setup.sh` decrypts it with the benchmark's own script
into `work/`. Do not publish the decrypted files or run files, and do not train on them.

## BrowseComp-Plus

One run is one command, and the judge is a second one:

```bash
python -m harness.launch --index work/indexes/browsecomp-plus --questions work/data/browsecomp_plus/queries.tsv \
    --config configs/CONFIG.yaml --set CHANGES --out work/runs/NAME
bash scripts/judge.sh work/runs/NAME                                      # Qwen3-32B, the judge of the leaderboard
JUDGE=Qwen/Qwen3.5-27B bash scripts/judge.sh work/runs/NAME               # Qwen3.5-27B, the judge of CLM
```

| Run | `--config` | `--set` | Qwen3-32B | Qwen3.5-27B |
|:---|:---|:---|:---:|:---:|
| **RaM, 32K** | `qwen3.6-27b_32k` | | 80.36, 81.20 | 82.17, 82.77 |
| plain reset, 32K | `qwen3.6-27b_32k` | `policy=plain` | 78.07, 79.76 | 80.00, 81.33 |
| **RaM, 64K** | `qwen3.6-27b_64k` | | 86.02 | 88.19 |
| plain reset, 64K | `qwen3.6-27b_64k` | `policy=plain` | 83.61 | 85.66 |
| RaM, 32K, forced answer | `qwen3.6-27b_32k` | `after_cut=answer` | 79.76 | 81.45 |
| plain reset, forced answer | `qwen3.6-27b_32k` | `policy=plain after_cut=answer` | 77.71 | 79.76 |
| LLM summary | `qwen3.6-27b_32k` | `policy=summary after_cut=answer` | 80.12 | 81.33 |
| the 12 latest items | `qwen3.6-27b_32k` | `policy=recency after_cut=answer` | 77.11 | 79.28 |
| RaM + recall | `qwen3.6-27b_32k` | `recall=true after_cut=answer` | 79.04 | 80.36 |
| LLM summary + RaM + recall | `qwen3.6-27b_32k` | `policy=summary recall=true after_cut=answer` | 79.52 | 80.72 |
| RaM + recall, reasoning hidden | `qwen3.6-27b_32k` | `recall=true read_reasoning=false after_cut=answer` | 66.27 | 68.19 |
| plain reset, reasoning hidden | `qwen3.6-27b_32k` | `policy=plain read_reasoning=false after_cut=answer` | 60.60 | 61.93 |
| RaM + recall, CLM's setting | `qwen3.6-27b_clm-setting` | | 59.88 | 61.33 |
| plain reset, CLM's setting | `qwen3.6-27b_clm-setting` | `policy=plain recall=false` | 53.25 | 54.82 |
| **full agent, MiniMax-M2.5** | `minimax-m2.5_196k` | | 88.19 | |
| without focused reading | `minimax-m2.5_196k` | `focused_reading=false` | 86.75 | |
| plain reset, no focused reading | `minimax-m2.5_196k` | `policy=plain recall=false focused_reading=false` | 87.35 | |

`after_cut` is the rule for a reply that is cut at its token limit: the agent goes on (`continue`), or it has to answer (`answer`). Both
runs of a pair use the same rule. CLM's setting searches with Qwen3-Embedding-8B; download its index with
`bash scripts/setup.sh --clm` and leave out `--index`.

A run with Qwen3.6-27B takes between half a day and a day, one with MiniMax-M2.5 about a day, a judge 5 to 15 minutes. If your cluster has a
time limit, start the same command again: finished questions are skipped.

## The retriever

**Retrieval only** (evidence nDCG@10 26.92, Recall@100 49.59), about 20 minutes with the index, 5 minutes with the downloaded one:

```bash
bash scripts/build_index.sh
```

**The benchmark's search-only agent** with gpt-oss-120b (accuracy 65.78, evidence recall 76.44), about 3 hours:

```bash
CUDA_VISIBLE_DEVICES=3 python -m harness.server --index work/indexes/browsecomp-plus --plain_snippets &
CUDA_VISIBLE_DEVICES=0,1 $VLLM serve openai/gpt-oss-120b --tensor-parallel-size 2 --gpu-memory-utilization 0.92 &
python -m harness.gpt_oss --questions work/data/browsecomp_plus/queries.tsv --out work/runs/gpt-oss/runs
bash scripts/judge.sh work/runs/gpt-oss
```

**Training** from the released data, one hour: `bash scripts/train.sh`, see [retriever.md](retriever.md#train-it).

## Total Recall QA

The benchmark publishes the test questions of Wiki1 in encrypted form in the dataset
[mahtaa/trqa](https://huggingface.co/datasets/mahtaa/trqa). Decrypt `test_queries_wiki1.jsonl` and `test_qrels_wiki1.jsonl` as its
authors describe, and keep the files private. [prepare.py](../benchmarks/trqa/prepare.py) states the expected format.

```bash
hf download mahtaa/trqa --repo-type dataset --local-dir work/data/trqa/source \
    --include "data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
python benchmarks/trqa/prepare.py --passages work/data/trqa/source/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl \
    --queries QUERIES.jsonl --qrels QRELS.json --out work/data/trqa

# 2.09M articles: 50 minutes, 400 GB of main memory and 250 GB of disk space while the index is built
OUT=work/indexes/trqa CORPUS=work/data/trqa/articles.parquet FP16=1 bash scripts/build_index.sh

python -m harness.launch --config configs/qwen3.6-27b_32k.yaml --set after_cut=answer --search_servers 4 \
    --index work/indexes/trqa --corpus work/data/trqa/articles.parquet --search_args "--two_stage 4000:128 --gpu_memory medium" \
    --questions work/data/trqa/questions.tsv --out work/runs/trqa-ram
python benchmarks/trqa/score.py work/runs/trqa-ram/runs --answers work/data/trqa/answers.json
```

| Run | `--config` | `--set` | Exact match |
|:---|:---|:---|:---:|
| **RaM, 32K** | `qwen3.6-27b_32k` | `after_cut=answer` | 49.11 |
| plain reset, 32K | `qwen3.6-27b_32k` | `policy=plain after_cut=answer` | 37.28 |
| full agent, MiniMax-M2.5 | `minimax-m2.5_196k` | | 50.30 |

`--two_stage` finds the candidates of a long query with two short ones and ranks them with the full query; without it, the search over
2.09M articles needs more GPU memory than is free next to the LLM.

## What to expect

- **One run is one sample.** The LLMs run at temperature 1.0. The three pairs at 32K give an idea of the spread: a plain reset reached 77.7,
  78.1 and 79.8, RaM 79.8, 80.4 and 81.2. Run a policy and its baseline as a pair, and compare them question by question.
- **The code was rewritten for this release.** The runs of the paper used a larger research version. `tests/golden.json` holds
  fingerprints of the requests that this version sent to the LLM in 168 simulated conversations over all 14 settings, and the tests check that
  the released agent sends the same ones.
- **CLM's setting.** In the version that ran it, a question whose last turn was a cut reply ended without an answer (34 questions with RaM, 31
  with a plain reset). These questions now get an answer, so both numbers can come out slightly higher.
