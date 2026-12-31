"""Run BrowseComp-Plus's own judge (scripts_evaluation/evaluate_run.py) on several GPUs.

The benchmark's script builds `vllm.LLM(model, tensor_parallel_size)`. With a 27B judge on 4 GPUs, vLLM's custom
all-reduce failed for us; this wrapper turns it off and changes nothing else. scripts/judge.sh calls it.

    cd work/apps/BrowseComp-Plus
    python REPOSITORY/benchmarks/browsecomp_plus/evaluate.py scripts_evaluation/evaluate_run.py --input_dir ...
"""

import functools
import runpy
import sys
from pathlib import Path

import vllm

vllm.LLM = functools.partial(vllm.LLM, disable_custom_all_reduce=True)
script = Path(sys.argv[1]).resolve()
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
