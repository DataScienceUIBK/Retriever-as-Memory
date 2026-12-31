#!/usr/bin/env bash
# Download what the experiments need into $DATA_ROOT. Finished steps are skipped.
#
#   bash scripts/setup.sh            BrowseComp-Plus (code, decrypted questions) and the RaM-BERT index of its corpus (10 GB)
#   bash scripts/setup.sh --train    the training data (0.7 GB)
#   bash scripts/setup.sh --labels   the grades and documents behind the training data (1.4 GB)
#   bash scripts/setup.sh --clm      the benchmark's index of Qwen3-Embedding-8B, for the setting of CLM (1.6 GB)
#
# BrowseComp-Plus publishes its questions encrypted, so that they stay out of training data. The decrypted files are readable
# for you only. Do not commit them, and do not publish run files, which contain the questions.
source "$(dirname "$0")/common.sh"
COMMIT=046949032b0328319cc9a02663a759ec601d9402

if [ $# = 0 ]; then
  step "BrowseComp-Plus"
  [ -d "$BENCHMARK/.git" ] || git clone -q https://github.com/texttron/BrowseComp-Plus "$BENCHMARK"
  git -C "$BENCHMARK" checkout -q $COMMIT
  if [ ! -s "$QUESTIONS/queries.tsv" ]; then
    (umask 077 && mkdir -p "$QUESTIONS" && cd "$BENCHMARK" && "$PYTHON" scripts_build_index/decrypt_dataset.py \
      --output "$QUESTIONS/browsecomp_plus_decrypted.jsonl" --generate-tsv "$QUESTIONS/queries.tsv")
  fi
  [ "$(wc -l < "$QUESTIONS/queries.tsv")" = 830 ] || { echo "expected 830 questions in $QUESTIONS/queries.tsv"; exit 1; }
  step "index of the corpus"
  [ -d "$DATA_ROOT/indexes/browsecomp-plus" ] || download $DATA_REPO --include "indexes/browsecomp-plus/*" --local-dir "$DATA_ROOT"
fi
for option in "$@"; do
  case $option in
    --train) step "training data"; download $DATA_REPO --include "train/*" --local-dir "$DATA_ROOT/data/RaM-BERT-Data" ;;
    --labels) step "labels"; download $DATA_REPO --include "labels/*" --local-dir "$DATA_ROOT/data/RaM-BERT-Data" ;;
    --clm) step "index of Qwen3-Embedding-8B"
      download Tevatron/browsecomp-plus-indexes --include "qwen3-embedding-8b/*" --local-dir "$DATA_ROOT/indexes" ;;
    *) echo "unknown option $option"; exit 1 ;;
  esac
done
step "done: $DATA_ROOT"
