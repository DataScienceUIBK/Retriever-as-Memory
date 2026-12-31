#!/usr/bin/env bash
# Rebuild the training split `openresearcher` from the raw trajectories (docs/retriever.md, "The training data").
# Only needed to change the recipe: the released data holds the split, and `labels/` holds the result of every step.
#
# Needs 4 x H100 (80 GB), about 8 hours for the grades of gpt-oss-120b, and 35 GB for OpenResearcher (downloaded here).
# Run scripts/setup.sh first: questions that share their answer with BrowseComp-Plus are left out.
#
# LABELS     the working folder; finished steps are skipped
# RETRIEVER  proposes the candidates. The released data used an earlier, unreleased checkpoint of RaM-BERT, so a rebuilt split
#            is similar to the released one, but not the same.
source "$(dirname "$0")/common.sh"
LABELS=${LABELS:-$DATA_ROOT/data/my-labels} RETRIEVER=${RETRIEVER:-$MODEL_REPO} LLM=openai/gpt-oss-120b
OPEN=$DATA_ROOT/data/openresearcher
[ -d "$OPEN/dataset" ] || download OpenResearcher/OpenResearcher-Dataset --local-dir "$OPEN/dataset"
[ -d "$OPEN/corpus/data" ] || download OpenResearcher/OpenResearcher-Corpus --local-dir "$OPEN/corpus"
label() { "$PYTHON" -m train.label_searches "$1" --out "$LABELS" "${@:2}"; }

step "searches and documents"
label searches
label documents
step "candidates of $RETRIEVER"
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i "$PYTHON" -m train.label_searches candidates --out "$LABELS" --model "$RETRIEVER" --shard "$i" --num_shards 4 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
label prompts

step "grades of $LLM"  # two vLLM servers with two GPUs each
servers=()
trap 'kill "${servers[@]}" 2> /dev/null' EXIT
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$((2 * i)),$((2 * i + 1)) "$VLLM" serve $LLM --tensor-parallel-size 2 --port $((8000 + i)) \
    --gpu-memory-utilization 0.90 > "$LABELS/vllm_$i.log" 2>&1 & servers+=($!)
done
for i in 0 1; do
  timeout 40m bash -c "until curl -sf http://127.0.0.1:$((8000 + i))/v1/models > /dev/null; do sleep 10; done" \
    || { echo "vLLM server $i did not start, see $LABELS/vllm_$i.log"; exit 1; }
done
pids=()
for i in 0 1; do label grade --llm $LLM --llm_url "http://127.0.0.1:$((8000 + i))/v1" --shard "$i" --num_shards 2 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
label assemble --split_dir "$LABELS/train/openresearcher"
step "done. Add the split of AgentIR (python -m train.agentir --out $LABELS/train/agentir) and train with DATA=$LABELS/train"
