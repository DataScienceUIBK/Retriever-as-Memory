# RaM-BERT

- [Use it](#use-it)
- [How it works](#how-it-works)
- [Index a collection](#index-a-collection)
- [Train it](#train-it)
- [Train on the searches of your own agent](#train-on-the-searches-of-your-own-agent)
- [The training data](#the-training-data)

## Use it

```python
from pylate import models, rank

model = models.ColBERT("DataScience-UIBK/RaM-BERT", trust_remote_code=True)
query = "Reasoning: <what the agent is thinking>\n\nQuery: <its search>"
query_vectors = model.encode([query], is_query=True, prompt_name="query")
document_vectors = model.encode([documents], is_query=False, prompt_name="document")
ranking = rank.rerank([list(range(len(documents)))], query_vectors, document_vectors)
```

- **Input.** An agent's search is its reasoning, an empty line, and its query, as above. Without reasoning write `Reasoning: Empty`.
  A plain question also works; that is how the retrieval benchmark uses the model.
- **Lengths.** Up to 2,048 tokens for queries and documents. Longer texts are cut.
- **Prompts.** Always pass `prompt_name`: the model was trained with `query: ` and `document: `, and PyLate adds them only when asked to.
- **Size.** 179M parameters, 128 dimensions per token vector, English.

## How it works

One ModernBERT encoder reads the text. Its first 18 layers are shared; then a *token head* and a *dense head* have four layers of their own.
The token head gives one vector per token, as in ColBERT. The dense head gives one vector for the whole text, cut into three unit
vectors. The score of a document adds both:

```text
score(query, document) = MaxSim(token vectors) + 0.75 x mean cosine(dense vectors)
```

The three dense vectors take the place of the first three token vectors, with one tag coordinate that keeps the two kinds apart. Plain
MaxSim over all vectors then gives exactly this sum, so PLAID, PyLate and other late-interaction software work without a change. The code
is in [train/modeling/hybrid_tokens.py](../train/modeling/hybrid_tokens.py), with the derivation at the top.

## Index a collection

```bash
OUT=work/indexes/mine CORPUS=mine.parquet bash scripts/build_index.sh      # one process per GPU, then one PLAID index
```

For BrowseComp-Plus the script also evaluates the search with the 830 questions as queries:

| | nDCG@10 | Recall@5 | Recall@100 | Recall@1000 |
|:---|:---:|:---:|:---:|:---:|
| evidence documents | 26.92 | 19.54 | 49.59 | 67.95 |
| gold documents | 27.02 | 26.03 | 59.20 | 75.98 |

## Train it

```bash
pip install -e ".[train]" && pip install flash-attn==2.8.3 --no-build-isolation
bash scripts/train.sh --smoke        # downloads the data (0.7 GB) and the base model, then 5 steps
bash scripts/train.sh                # the run of the paper: 4,877 steps, about 50 minutes on 4 x H100
```

| | |
|:---|:---|
| Start | [UIBK-Embedding-v1](https://huggingface.co/DataScience-UIBK/uibk-embedding-v1), which has the same architecture |
| Data | 5,238 searches of AgentIR and 150,854 examples from OpenResearcher, [below](#the-training-data) |
| Batch | 32 queries, 8 per GPU, each with one positive and 7 hard negatives; the documents of the other queries on the GPU are negatives too |
| Sampling | a batch comes from one split, drawn with probability proportional to the square root of its size |
| Loss | one contrastive loss per head, temperature 0.02, added up |
| Optimizer | AdamW, learning rate 3e-6, linear decay, no warmup, one epoch, bf16 |

`scripts/train.sh` writes the base model without its limit of 64 query tokens (`train/package.py`), trains (`train/train.py`), and packages
the result with the score weights of the released model. Then compare your model with ours:

```bash
OUT=work/indexes/my-model MODEL=work/ckpt/ram-bert bash scripts/build_index.sh
```

The code is a shorter version of the one that trained the released model. For the same batch it computes the same loss and the same
gradients, and it draws the same batches in the same order. We have not repeated the full training run with it.

## Train on the searches of your own agent

A split is a folder of Parquet files with the columns `query`, `positive` and `negative_0` to `negative_6`, all plain text. Put yours
next to the released ones, or use it alone:

```text
my-data/
  my-agent/train-00000-of-00001.parquet
  openresearcher/...
```

```bash
DATA=my-data OUT=work/ckpt/my-retriever bash scripts/train.sh
```

The recipe in three points:

- **The agent's own input.** `query` holds the reasoning and the search, written as in [Use it](#use-it).
- **Labels from an LLM that knows the answer.** It sees the question, the gold answer, the reasoning and the query, and grades each
  candidate for *this* search.
- **Hard positives.** Documents that another search engine found and your retriever missed. They teach it something new.

`train/label_searches.py` does all of this for OpenResearcher's trajectories. For your agent, write `searches.jsonl` and
`pools.json` in the format of the [released labels](https://huggingface.co/datasets/DataScience-UIBK/RaM-BERT-Data/tree/main/labels) and
start with the step `candidates`.

## The training data

[RaM-BERT-Data](https://huggingface.co/datasets/DataScience-UIBK/RaM-BERT-Data) holds two splits:

| Split | Agent | Labels | Questions | Examples |
|:---|:---|:---|---:|---:|
| `agentir` | Tongyi-DeepResearch | GLM-4.6 | 250 | 5,238 |
| `openresearcher` | gpt-oss-120b | gpt-oss-120b | 2,357 | 150,854 |

How `openresearcher` was made, step by step (`python -m train.label_searches STEP`):

1. **searches**: all searches of the trajectories that end with the correct answer, at most 96 per question. That gives 165,753 searches of
   2,455 questions. Questions whose answer is also an answer of BrowseComp-Plus are left out.
2. **documents**: the texts of all documents on the result pages of these questions.
3. **candidates**: for every search, the best documents of a retriever among the documents of its question. We used an earlier checkpoint of
   RaM-BERT.
4. **prompts** and **grade**: gpt-oss-120b grades the 20 best candidates, and the documents of the agent's own result page that are not among
   them, as 0, 1 or 2.
5. **assemble**: at most two positives per search, the missed ones first; the 7 best-ranked documents with grade 0 that do not contain the
   answer are the negatives. 93,259 searches of 2,357 questions remain, 35,405 of the 150,854 examples with a hard positive.

The dataset has the result of every step in `labels/`, so the last step runs without a GPU:

```bash
bash scripts/setup.sh --labels
python -m train.label_searches assemble --out work/data/RaM-BERT-Data/labels      # the same 150,854 examples
```

`scripts/label_data.sh` repeats everything from the raw trajectories.
