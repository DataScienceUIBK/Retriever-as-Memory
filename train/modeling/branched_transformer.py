"""RaM-BERT's encoder: a ModernBERT with a shared trunk and two tops.

The token head and the dense head of the model (hybrid_tokens.py) help each other only as far as they make different
errors, so each has its own last layers. The embeddings and the first `shared_layers` transformer layers are shared:

    token_embeddings = final_norm(layers[K:](trunk))     read by the token head
    dense_states     = dense_norm(dense_layers(trunk))   read by the dense head

`auto_model` stays a complete ModernBertModel (trunk + token top), so PyLate and the tokenizer see an ordinary
Transformer module. The dense top is saved next to it in dense_branch.safetensors.

This file is self-contained: it is copied into every saved model folder and loaded from there
(`trust_remote_code=True`).
"""

from __future__ import annotations

import copy
import os

import torch
from safetensors.torch import load_file, save_file
from sentence_transformers.models import Transformer
from torch import nn
from transformers.masking_utils import create_bidirectional_mask, create_bidirectional_sliding_window_mask

BRANCH_FILE = "dense_branch.safetensors"


class BranchedTransformer(Transformer):
    config_keys: list[str] = ["max_seq_length", "do_lower_case", "shared_layers"]

    def __init__(self, model_name_or_path: str, *args, shared_layers: int = 18, **kwargs) -> None:
        super().__init__(model_name_or_path, *args, **kwargs)
        self.shared_layers = shared_layers
        model = self.auto_model
        self.dense_layers = nn.ModuleList(copy.deepcopy(layer) for layer in model.layers[shared_layers:])
        self.dense_norm = copy.deepcopy(model.final_norm)
        for module in self.dense_layers.modules():  # one config object: the attention implementation is switched on it
            if hasattr(module, "config"):
                module.config = model.config
        path = os.path.join(model_name_or_path, BRANCH_FILE)
        if not os.path.exists(path) and not os.path.isdir(model_name_or_path):
            # a Hub repository id: the wrapped model's weights came from the Hub, so the dense branch must too
            # (without it the dense top would silently stay a copy of the token top)
            from huggingface_hub import hf_hub_download

            hub = kwargs.get("model_args") or {}
            path = hf_hub_download(
                model_name_or_path,
                BRANCH_FILE,
                subfolder=hub.get("subfolder") or None,
                revision=hub.get("revision"),
                token=hub.get("token"),
                cache_dir=kwargs.get("cache_dir"),
                local_files_only=bool(hub.get("local_files_only", False)),
            )
        if os.path.exists(path):
            self.load_dense_branch(load_file(path))

    def load_dense_branch(self, state: dict[str, torch.Tensor]) -> None:
        """`state`: dense_layers.* / dense_norm.* tensors, or a full encoder state dict (its layers from K on are
        used).
        """
        if not any(k.startswith("dense_layers.") for k in state):
            k0 = self.shared_layers
            renamed = {}
            for name, tensor in state.items():
                if name.startswith("final_norm."):
                    renamed["dense_norm." + name[len("final_norm.") :]] = tensor
                elif name.startswith("layers.") and int(name.split(".")[1]) >= k0:
                    parts = name.split(".")
                    renamed[".".join(["dense_layers", str(int(parts[1]) - k0), *parts[2:]])] = tensor
            state = renamed
        own = {k: v for k, v in self.state_dict().items() if k.startswith(("dense_layers.", "dense_norm."))}
        if set(own) != set(state):
            raise ValueError(f"dense branch weights do not match: {sorted(set(own) ^ set(state))[:4]}")
        self.load_state_dict(state, strict=False)

    def branched(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ModernBertModel.forward (transformers 5.3) with the layer loop split after the trunk."""
        model = self.auto_model
        kwargs.pop("return_dict", None)
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = model.embeddings(input_ids=input_ids, inputs_embeds=None)
        masks = attention_mask
        if not isinstance(masks, dict):
            mask_kwargs = {"config": model.config, "inputs_embeds": hidden, "attention_mask": attention_mask}
            masks = {
                "full_attention": create_bidirectional_mask(**mask_kwargs),
                "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
            }
        positions = {kind: model.rotary_emb(hidden, position_ids, kind) for kind in model.config.layer_types}

        def run(layers, states):
            for layer in layers:
                states = layer(
                    states,
                    attention_mask=masks[layer.attention_type],
                    position_embeddings=positions[layer.attention_type],
                    **kwargs,
                )
            return states

        trunk = run(model.layers[: self.shared_layers], hidden)
        tokens = model.final_norm(run(model.layers[self.shared_layers :], trunk))
        dense = self.dense_norm(run(self.dense_layers, trunk))
        return tokens, dense

    def forward(self, features: dict[str, torch.Tensor], **kwargs) -> dict[str, torch.Tensor]:
        inputs = {k: features[k] for k in ("input_ids", "attention_mask", "position_ids") if k in features}
        features["token_embeddings"], features["dense_states"] = self.branched(**inputs, **kwargs)
        return features

    def save(self, output_path: str, safe_serialization: bool = True, **kwargs) -> None:
        super().save(output_path, safe_serialization=safe_serialization, **kwargs)
        own = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if k.startswith(("dense_layers.", "dense_norm."))
        }
        save_file(own, os.path.join(output_path, BRANCH_FILE), metadata={"format": "pt"})
