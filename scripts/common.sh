# shellcheck shell=bash disable=SC2034
# Settings shared by the scripts. Every variable can be set beforehand.
#   DATA_ROOT      downloads, indexes, checkpoints and runs (default: work/ in this repository; never committed)
#   PYTHON         the Python of the retriever environment
#   VLLM_PYTHON    the Python of the vLLM environment, for the judges (default: the same one)
#   VLLM           the vllm executable of that environment
#   GPUS           the GPUs to use, e.g. 0,1 (default: 0,1,2,3)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export DATA_ROOT=${DATA_ROOT:-$REPO/work}
export PYTHON=${PYTHON:-python} VLLM=${VLLM:-vllm}
export VLLM_PYTHON=${VLLM_PYTHON:-$PYTHON}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BENCHMARK=$DATA_ROOT/apps/BrowseComp-Plus
QUESTIONS=$DATA_ROOT/data/browsecomp_plus
MODEL_REPO=DataScience-UIBK/RaM-BERT
DATA_REPO=DataScience-UIBK/RaM-BERT-Data
GPUS=${GPUS:-0,1,2,3}
IFS=, read -ra gpus <<< "$GPUS"
mkdir -p "$DATA_ROOT"
step() { echo; echo "== $* ($(date '+%F %T'))"; }
download() { hf download --repo-type dataset "$@"; }
