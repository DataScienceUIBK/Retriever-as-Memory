# Installation

RaM itself is pure Python. The other parts come as extras, so you install only what you use.

| You want to | Install | Hardware |
|:---|:---|:---|
| use the memory with BM25 or your own ranker | `pip install git+https://github.com/DataScienceUIBK/Retriever-as-Memory` | any |
| rank with RaM-BERT, run the retrieval server, build an index | extra `retriever` | a GPU; a CPU is enough for small collections |
| run the search agent | extras `retriever,agent`, and an LLM server | depends on the LLM |
| train RaM-BERT | extra `train`, and FlashAttention-2 | the paper: 4 x H100 (80 GB), one hour |

From a clone, which you need for the agent, the scripts and the examples:

```bash
git clone https://github.com/DataScienceUIBK/Retriever-as-Memory && cd Retriever-as-Memory
python -m venv .venv && source .venv/bin/activate
pip install -e ".[retriever,agent]"
bash scripts/install_fast_plaid.sh      # for the retrieval server and the index

python examples/03_reset.py             # a first look, without a model
pip install -e ".[dev]" && python -m pytest      # the tests, 10 seconds on a CPU, no downloads
```

- **FastPlaid.** PyLate 1.6.0 asks for FastPlaid 1.4, but our index has the format of version 1.7. pip cannot install both wishes at
  once, so the script installs FastPlaid 1.7 for your version of PyTorch on top. PyLate works with it; all runs of the paper used this
  combination. You do not need it to use RaM-BERT as the ranker of a memory.
- **FlashAttention-2** is only needed for training: `pip install flash-attn==2.8.3 --no-build-isolation`, after PyTorch.

## vLLM in its own environment

vLLM pins its own versions of PyTorch and Transformers. We keep it in a second environment and point to it:

```bash
python -m venv ~/envs/vllm && ~/envs/vllm/bin/pip install vllm==0.30.0
export VLLM=~/envs/vllm/bin/vllm VLLM_PYTHON=~/envs/vllm/bin/python
```

`harness.launch` and the scripts use these two variables. The agent talks to the LLM over HTTP, so it stays in the first environment.

## Versions of the paper

Python 3.12, PyTorch 2.9.0, Transformers 5.3.0, Sentence Transformers 5.3.0, PyLate 1.6.0, FastPlaid 1.7.0, Accelerate 1.15.0,
FlashAttention 2.8.3, vLLM 0.30.0.

## Files on disk

Everything that the scripts download or produce goes to `work/`, which git ignores. Set `DATA_ROOT` to use another folder.

| Folder | Content | Size |
|:---|:---|---:|
| `work/indexes/browsecomp-plus` | the RaM-BERT index of BrowseComp-Plus | 10 GB |
| `work/data/browsecomp_plus` | its decrypted questions; keep them private | small |
| `work/data/RaM-BERT-Data` | training data and labels | 2 GB |
| `work/ckpt` | models that you train | 0.7 GB each |
| `work/runs` | runs of the agent; they contain the questions, keep them private | 1 to 3 GB each |

Without internet on the GPU machine: download the models there beforehand with `hf download MODEL`, then set `HF_HUB_OFFLINE=1`.
