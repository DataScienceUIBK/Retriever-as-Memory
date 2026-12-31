"""Train RaM-BERT: fine-tune a late-interaction retriever on the searches of LLM agents.

The defaults are the recipe of the paper: one epoch over the two splits of DataScience-UIBK/RaM-BERT-Data (156,092
examples), 32 queries per step (8 on each of 4 GPUs), 7 hard negatives per query, AdamW at 3e-6 without warmup,
bf16, and one contrastive loss for each head. It takes about 50 minutes on 4 x H100.

    accelerate launch --num_processes 4 --mixed_precision bf16 train/train.py \
        --model_name work/ckpt/base --data_dir work/data/RaM-BERT-Data/train --out_dir work/ckpt/ram-bert-raw

`scripts/train.sh` runs the whole pipeline: download, start model, smoke test, training and packaging. Without
FlashAttention-2 (or on a CPU, for a test), add `--attn sdpa --no_packing`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist
from pylate import models
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.model_card import SentenceTransformerModelCardData
from sentence_transformers.util import fullname
from transformers import PrinterCallback, TrainerCallback

from train.data import BatchSampler, Collator, load_splits
from train.loss import HybridContrastive
from train.package import save
from train.packing import enable_packing

# sentence-transformers would tokenize 1,000 rows of every split for its automatic model card
SentenceTransformerModelCardData.compute_dataset_metrics = lambda self, data, info, loss: {
    **info,
    "size": len(data),
    "columns": list(data.column_names),
    "loss": {"fullname": fullname(loss)},
}


def is_main() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def log(message: str) -> None:
    if is_main():
        print(message, flush=True)


class Progress(TrainerCallback):
    """Prints one line per log step and stops a run whose loss is no longer finite."""

    def __init__(self, loss: HybridContrastive, global_batch: int) -> None:
        self.loss, self.global_batch, self.bad, self.start = loss, global_batch, 0, time.time()

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if "loss" not in (logs or {}):
            return
        loss, step, total = float(logs["loss"]), state.global_step, state.max_steps
        elapsed = max(time.time() - self.start, 1e-6)
        terms = " ".join(f"{k}={v:.4f}" for k, v in self.loss.last_terms.items())
        log(
            f"STEP {step}/{total} loss={loss:.4f} {terms} lr={logs.get('learning_rate', 0):.2e} "
            f"samples_per_s={step * self.global_batch / elapsed:.1f} "
            f"eta_min={(total - step) * elapsed / max(step, 1) / 60:.1f}"
        )
        self.bad = 0 if math.isfinite(loss) else self.bad + 1
        if self.bad >= 2:
            log("ERROR: the loss is not finite in two consecutive logs, stopping")
            state.diverged = True
            control.should_training_stop = True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--model_name", required=True, help="start model, prepared by train/package.py (see scripts/train.sh)"
    )
    p.add_argument("--data_dir", required=True, help="folder with one sub-folder per split")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--splits", nargs="+", default=None, help="default: every split in --data_dir")
    p.add_argument("--query_prompt", default="query: ")
    p.add_argument("--document_prompt", default="document: ")
    p.add_argument(
        "--query_length", type=int, default=2048, help="an agent's search is its reasoning followed by its query"
    )
    p.add_argument("--document_length", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=32, help="queries per optimizer step, over all GPUs")
    p.add_argument("--micro_batch_size", type=int, default=8, help="queries per GPU and forward pass")
    p.add_argument("--num_negatives", type=int, default=7)
    p.add_argument("--alpha", type=float, default=0.5, help="a split is drawn with probability ~ size ** alpha")
    p.add_argument("--temperature", type=float, default=0.02, help="of the token head's loss")
    p.add_argument("--dense_scale", type=float, default=50.0, help="1 / temperature of the dense head's loss")
    p.add_argument("--dense_weight", type=float, default=1.0)
    p.add_argument("--learning_rate", type=float, default=3e-6)
    p.add_argument("--warmup_ratio", type=float, default=0.0)
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many steps (smoke tests)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--attn", default="flash_attention_2", help="flash_attention_2, or sdpa with --no_packing")
    p.add_argument("--no_packing", action="store_true", help="padded batches instead of the padding-free encoding")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    start, out_dir, packing = time.time(), Path(args.out_dir), not args.no_packing
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    data = load_splits(args.data_dir, args.splits)
    log(
        f"[train] data: {', '.join(f'{name}={len(split):,}' for name, split in data.items())} "
        f"(total {sum(map(len, data.values())):,})"
    )

    prompts = {"query": args.query_prompt, "document": args.document_prompt}
    model = models.ColBERT(  # fp32 weights, bf16 autocast
        args.model_name,
        prompts=prompts,
        query_length=args.query_length,
        document_length=args.document_length,
        do_query_expansion=False,
        attend_to_expansion_tokens=False,
        trust_remote_code=True,
        model_kwargs={"dtype": torch.float32, "attn_implementation": args.attn},
    )
    log(f"[train] model {args.model_name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    if packing:
        enable_packing(model)
    loss = HybridContrastive(
        model,
        temperature=args.temperature,
        dense_scale=args.dense_scale,
        dense_weight=args.dense_weight,
        packed=packing,
    )

    step_batch = args.micro_batch_size * world_size
    if args.batch_size % step_batch:
        raise SystemExit(
            f"--batch_size {args.batch_size} is not a multiple of --micro_batch_size x GPUs = {step_batch}"
        )
    cuda = torch.cuda.is_available()
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=loss,
        train_dataset=data,
        data_collator=Collator(model.tokenize, args.num_negatives, prompts, pack=packing),
        args=SentenceTransformerTrainingArguments(
            output_dir=str(out_dir / "_trainer"),
            seed=args.seed,
            data_seed=args.seed,
            use_cpu=not cuda,
            bf16=cuda,
            num_train_epochs=args.num_train_epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=step_batch,  # with split_batches, the batch of all GPUs
            gradient_accumulation_steps=args.batch_size // step_batch,
            accelerator_config={"split_batches": True},
            multi_dataset_batch_sampler=partial(BatchSampler, alpha=args.alpha),
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_ratio,
            lr_scheduler_type="linear",
            logging_steps=args.log_every,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            disable_tqdm=True,
            dataloader_num_workers=args.num_workers,
            dataloader_drop_last=True,
            ddp_find_unused_parameters=False,
        ),
        callbacks=[Progress(loss, args.batch_size)],
    )
    trainer.remove_callback(PrinterCallback)
    log(f"[train] {args.batch_size} queries per step on {world_size} GPU(s), setup took {time.time() - start:.0f}s")
    output = trainer.train()
    trainer.accelerator.wait_for_everyone()
    if getattr(trainer.state, "diverged", False):
        raise SystemExit(3)

    if is_main():
        save(model, out_dir)
        info = {
            "args": vars(args),
            "gpus": world_size,
            "steps": trainer.state.global_step,
            "train_loss": output.training_loss,
            "minutes": round((time.time() - start) / 60, 1),
        }
        (out_dir / "train_info.json").write_text(json.dumps(info, indent=2))
        log(
            f"[train] saved to {out_dir}: {info['steps']} steps, mean loss {output.training_loss:.4f}, "
            f"{info['minutes']} min"
        )
    trainer.accelerator.wait_for_everyone()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
