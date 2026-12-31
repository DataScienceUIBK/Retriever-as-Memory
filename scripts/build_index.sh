#!/usr/bin/env bash
# Index a collection with RaM-BERT (or another late-interaction model), one process per GPU.
#
#   bash scripts/build_index.sh                                             BrowseComp-Plus -> $DATA_ROOT/indexes/browsecomp-plus
#   OUT=work/indexes/mine CORPUS=mine.parquet bash scripts/build_index.sh   your collection: columns `docid` and `text`
#   OUT=work/indexes/v2 MODEL=work/ckpt/ram-bert bash scripts/build_index.sh   with a model you trained
#
# BrowseComp-Plus (100,195 documents) takes about 20 minutes on 4 x H100, and its evaluation then prints the numbers of the
# paper: evidence nDCG@10 26.92, evidence Recall@100 49.59. FP16=1 halves the main memory for millions of documents.
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$DATA_ROOT/indexes/browsecomp-plus} MODEL=${MODEL:-$MODEL_REPO} CORPUS=${CORPUS:-Tevatron/browsecomp-plus-corpus}

if [ ! -d "$OUT/index" ]; then
  step "encode $CORPUS with $MODEL on ${#gpus[@]} GPUs"
  pids=()
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} "$PYTHON" -m harness.index encode --out "$OUT" --model "$MODEL" --corpus "$CORPUS" \
      --shard "$i" --num_shards ${#gpus[@]} & pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  step "build the index"
  CUDA_VISIBLE_DEVICES=${gpus[0]} "$PYTHON" -m harness.index build --out "$OUT" ${FP16:+--fp16}
fi
if [ "$CORPUS" = Tevatron/browsecomp-plus-corpus ] && [ -s "$QUESTIONS/queries.tsv" ]; then
  step "evaluate the search on the 830 questions"
  CUDA_VISIBLE_DEVICES=${gpus[0]} "$PYTHON" -m harness.index evaluate --out "$OUT" --model "$MODEL"
fi
