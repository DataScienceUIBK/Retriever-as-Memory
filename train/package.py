"""Write a model folder with other settings of the output layer. The weights do not change.

scripts/train.sh uses it twice:
  1. for the start model: the public base model without its limit of 64 query tokens, because an agent's search is long;
  2. for the released model: the training output with the score weights of the paper (lambda = 0.75).

    python -m train.package DataScience-UIBK/uibk-embedding-v1 work/ckpt/base --slot_weight 0.45
    python -m train.package work/ckpt/ram-bert-raw work/ckpt/ram-bert --slot_weight 0.225

The slot weight of the start model has no effect on training: each head has its own loss (train/loss.py).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from pylate import models

from train.modeling.hybrid_tokens import HybridTokens


def rebuild_head(old, slot_weight: float | None = None, token_weight: float | None = None) -> HybridTokens:
    """The same head weights in this repository's module, with new score weights. `old` may come from the base
    model's own code.
    """
    config = old.get_config_dict()
    config.setdefault("token_weight", config.get("local_weight"))  # the name in the base model's code
    config = {k: config[k] for k in HybridTokens.config_keys}
    if token_weight is not None:
        config["token_weight"] = token_weight
    if slot_weight is not None:
        config["slot_weight"] = slot_weight
    head = HybridTokens(**config)
    head.load_state_dict(old.state_dict())
    return head


def save(model, out: Path) -> None:
    """Save a folder that `pylate.models.ColBERT(folder, trust_remote_code=True)` loads without this repository: the
    two custom modules are stored next to the weights.
    """
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(str(out), create_model_card=False)
    modules = json.loads((out / "modules.json").read_text())
    for m in modules:
        name = m["type"].rsplit(".", 1)[-1]
        code = {"HybridTokens": "hybrid_tokens", "BranchedTransformer": "branched_transformer"}.get(name)
        if code:
            m["type"] = f"{code}.{name}"
            shutil.copy(ROOT / "train" / "modeling" / f"{code}.py", out / f"{code}.py")
    (out / "modules.json").write_text(json.dumps(modules, indent=2) + "\n")
    config_file = out / "config_sentence_transformers.json"
    config = json.loads(config_file.read_text())
    config.pop("hybrid_head", None)  # the base model's own record of its head; ours is in 1_HybridTokens/config.json
    config_file.write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="Hub id or folder of a model with a HybridTokens head")
    p.add_argument("out_dir")
    p.add_argument("--slot_weight", type=float, default=None, help="weight of the dense slots in the score")
    p.add_argument("--token_weight", type=float, default=None, help="weight of the token vectors in the score")
    p.add_argument("--query_length", type=int, default=2048)
    p.add_argument("--document_length", type=int, default=2048)
    args = p.parse_args()

    model = models.ColBERT(args.source, device="cpu", trust_remote_code=True, model_kwargs={"dtype": torch.float32})
    head = rebuild_head(model[1], args.slot_weight, args.token_weight)
    model._modules = OrderedDict((("0", model[0]), ("1", head)))
    model.query_length, model.document_length, model.do_query_expansion = args.query_length, args.document_length, False
    save(model, Path(args.out_dir))
    print(
        f"[package] {args.source} -> {args.out_dir}: token weight {head.token_weight}, slot weight {head.slot_weight} "
        f"(lambda {head.slots * head.slot_weight / head.token_weight:g}), lengths {args.query_length} / "
        f"{args.document_length}",
        flush=True,
    )


if __name__ == "__main__":
    main()
