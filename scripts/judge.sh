#!/usr/bin/env bash
# Judge finished runs with BrowseComp-Plus's own evaluation script. Questions that were judged before are skipped.
#
#   bash scripts/judge.sh work/runs/qwen-32k-ram [RUN ...]                 the leaderboard's judge, Qwen3-32B (one GPU)
#   JUDGE=Qwen/Qwen3.5-27B bash scripts/judge.sh work/runs/qwen-32k-ram    the judge of CLM, at temperature 0 (4 GPUs)
source "$(dirname "$0")/common.sh"
JUDGE=${JUDGE:-Qwen/Qwen3-32B}
case $JUDGE in
  *3.5*) options=(--temperature 0 --tensor_parallel_size "${JUDGE_GPUS:-4}") ;;
  *) options=(--tensor_parallel_size "${JUDGE_GPUS:-1}") ;;
esac
[ $# -gt 0 ] || { echo "usage: bash scripts/judge.sh RUN_FOLDER ..."; exit 1; }
for run in "$@"; do
  run=$(cd "$run" && pwd); name=$(basename "$JUDGE")
  [ "$(find "$run/runs" -name 'run_*.json' | wc -l)" -ge 830 ] || echo "note: $run has fewer than 830 answers"
  step "judge $run with $JUDGE"
  (cd "$BENCHMARK" && "$VLLM_PYTHON" "$REPO/benchmarks/browsecomp_plus/evaluate.py" scripts_evaluation/evaluate_run.py \
    --input_dir "$run/runs" --eval_dir "$run/judged_$name" --ground_truth "$QUESTIONS/browsecomp_plus_decrypted.jsonl" \
    --model "$JUDGE" "${options[@]}") > "$run/judge_$name.log" 2>&1 || { tail -n 20 "$run/judge_$name.log"; exit 1; }
  grep -E "^(Accuracy|Recall)" "$run/judge_$name.log"
done
