#!/usr/bin/env bash
# Train RaM-BERT: about one hour on 4 x H100 (80 GB).
#
#   bash scripts/train.sh --smoke    5 steps on the real data, to check the installation (a few minutes)
#   bash scripts/train.sh            the training run of the paper -> $DATA_ROOT/ckpt/ram-bert
#
# DATA    a folder with one sub-folder per split (default: the released data)
# BASE    the base model        OUT    the final model
# GPUS    e.g. 0,1 for two GPUs: the 32 queries of a step are then split into two passes, so the negatives of a query are
#         the same as on four GPUs (8 queries per GPU)
source "$(dirname "$0")/common.sh"
BASE=${BASE:-DataScience-UIBK/uibk-embedding-v1} OUT=${OUT:-$DATA_ROOT/ckpt/ram-bert}
DATA=${DATA:-$DATA_ROOT/data/RaM-BERT-Data/train}
launch=(--num_processes ${#gpus[@]} --mixed_precision bf16)
[ ${#gpus[@]} -gt 1 ] && launch+=(--multi_gpu)
extra=()
[ "${1:-}" = --smoke ] && { OUT=${OUT}-smoke; extra=(--max_steps 5 --log_every 1); }
[ -d "$DATA/agentir" ] || bash scripts/setup.sh --train

step "start model"  # the base model without its limit of 64 query tokens; the weights stay the same
[ -f "$OUT-start/modules.json" ] || "$PYTHON" -m train.package "$BASE" "$OUT-start" --slot_weight 0.45
step "train"
CUDA_VISIBLE_DEVICES=$GPUS "$PYTHON" -m accelerate.commands.launch "${launch[@]}" train/train.py \
  --model_name "$OUT-start" --data_dir "$DATA" --out_dir "$OUT-raw" "${extra[@]}"
step "package"
"$PYTHON" -m train.package "$OUT-raw" "$OUT" --slot_weight 0.225
step "done: $OUT. Index and evaluate it with: OUT=work/indexes/my-model MODEL=$OUT bash scripts/build_index.sh"
