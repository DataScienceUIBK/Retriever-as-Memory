"""RaM-BERT's output layer: late interaction and a dense embedding in one list of token vectors.

One encoder pass gives the token states H. Two heads read them:

    token head    u_t = normalize(W H_t)              one vector per token, as in ColBERT
    dense head    g   = mean_t LatentAttention(H)_t   one vector per text, cut into `slots` unit slices g_1 ... g_S

Both leave the layer as 128-dimensional unit vectors, so a standard late-interaction index stores them side by side:

    token t       [ +sqrt(1 - a) ; sqrt(a) * u_t ]    a = token_weight
    slot  s       [ -sqrt(1 - b) ; sqrt(b) * g_s ]    b = slot_weight

The slots replace the first `slots` positions of every text ([CLS], the [Q] / [D] marker and the prompt word). The
first coordinate is a tag: it is positive for tokens and negative for slots, so a query token never picks a slot of
the document and a slot never picks a token. Plain MaxSim over all vectors is therefore, up to a constant per query,

    a * MaxSim(tokens) + b * sum_s cos(g_s, g'_s)     i.e.  MaxSim(tokens) + lambda * mean_s cos(g_s, g'_s)

with lambda = slots * slot_weight / token_weight (0.75 for the released model). No index or search code has to change.

This file is self-contained: it is copied into every saved model folder and loaded from there
(`trust_remote_code=True`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pylate.models import Dense
from torch import nn


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


def orthonormal(rows: int, cols: int, seed: int) -> torch.Tensor:
    """A (rows, cols) matrix with orthonormal columns; the same seed gives the same matrix on every machine."""
    q, _ = torch.linalg.qr(torch.randn(rows, rows, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return q[:, :cols].float()


class HybridTokens(Dense):
    config_keys: list[str] = [
        "dim",
        "token_dim",
        "slots",
        "token_weight",
        "slot_weight",
        "num_latents",
        "num_heads",
        "ff_mult",
    ]
    refine_rows = 32768  # token states per call of the pooling block; bounds the memory for very long batches

    def __init__(
        self,
        dim: int = 768,
        token_dim: int = 128,
        slots: int = 3,
        token_weight: float = 0.9,
        slot_weight: float = 0.225,
        num_latents: int = 512,
        num_heads: int = 8,
        ff_mult: int = 4,
    ) -> None:
        super().__init__(in_features=dim, out_features=token_dim, bias=False)  # self.linear: the ColBERT projection
        self.dim, self.token_dim, self.slots = dim, token_dim, slots
        self.token_weight, self.slot_weight = token_weight, slot_weight
        self.num_latents, self.num_heads, self.ff_mult = num_latents, num_heads, ff_mult
        content = token_dim - 1  # one coordinate holds the tag
        self.register_buffer("local_rotation", orthonormal(token_dim, content, seed=1))
        self.register_buffer("dense_rotation", orthonormal(dim, slots * content, seed=0))
        # latent-attention pooling of the dense head
        self.latents = nn.Parameter(torch.randn(num_latents, dim) * dim**-0.5)
        self.norm_x = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * ff_mult * dim), GEGLU(), nn.Linear(ff_mult * dim, dim))

    def refine(self, x: torch.Tensor) -> torch.Tensor:
        """The latent-attention block on token states (..., T, dim), token by token."""
        b, t, d = x.shape
        h, dh = self.num_heads, d // self.num_heads
        q = self.to_q(self.norm_x(x)).view(b, t, h, dh).transpose(1, 2)
        k, v = self.to_kv(self.norm_latents(self.latents)).chunk(2, dim=-1)
        k = k.view(self.num_latents, h, dh).transpose(0, 1).unsqueeze(0).expand(b, -1, -1, -1).to(q.dtype)
        v = v.view(self.num_latents, h, dh).transpose(0, 1).unsqueeze(0).expand(b, -1, -1, -1).to(q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.to_out(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm_ff(x))

    @staticmethod
    def layout(features: dict[str, torch.Tensor]):
        """The batch as rows (1, rows, dim), with the sequence, the position and a 0/1 "real token" flag of each row.
        Works for padded batches (B, T, dim) and for the packed ones of train/packing.py (sequences back to back).
        """
        states = features["token_embeddings"]
        device = states.device
        if "cu_seq_lens_q" in features:
            bounds = features["cu_seq_lens_q"].long()
            lengths = bounds[1:] - bounds[:-1]
            n_seq = lengths.numel()
            seq = torch.repeat_interleave(torch.arange(n_seq, device=device), lengths)
            pos = features["position_ids"][0]
            real = torch.ones(seq.numel(), device=device)
        else:
            n_seq, t = states.shape[:2]
            seq = torch.arange(n_seq, device=device).repeat_interleave(t)
            pos = torch.arange(t, device=device).repeat(n_seq)
            real = features["attention_mask"].reshape(-1).float()
        return states.reshape(1, -1, states.size(-1)), seq, pos, real, n_seq

    def dense_vectors(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """The dense embedding of every sequence, normalised: (sequences, dim), float32."""
        rows, seq, _, real, n_seq = self.layout(features)
        if "dense_states" in features:  # the dense branch of train/modeling/branched_transformer.py
            rows = features["dense_states"].reshape(1, -1, rows.size(-1))
        keep = real > 0
        if not bool(keep.all()):  # padding never enters the mean, so it is not refined either
            idx = keep.nonzero(as_tuple=True)[0]
            rows, seq, real = rows[:, idx], seq[idx], real[idx]
        refined = torch.cat([self.refine(chunk)[0].float() for chunk in rows.split(self.refine_rows, dim=1)])
        refined = refined * real.unsqueeze(-1)
        pooled = torch.zeros(n_seq, refined.size(-1), device=rows.device).index_add_(0, seq, refined)
        pooled = pooled / torch.zeros(n_seq, device=rows.device).index_add_(0, seq, real).clamp(min=1.0).unsqueeze(-1)
        return F.normalize(pooled, dim=-1)

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        states = features["token_embeddings"]
        rows, seq, pos, _, n_seq = self.layout(features)

        tokens = F.normalize(self.linear(rows[0]), dim=-1) @ self.local_rotation.to(rows.dtype)
        tokens = F.normalize(tokens, dim=-1) * self.token_weight**0.5
        out = torch.cat([tokens.new_full((tokens.size(0), 1), (1.0 - self.token_weight) ** 0.5), tokens], dim=-1)

        dense = self.dense_vectors(features) @ self.dense_rotation.float()
        dense = F.normalize(dense.view(n_seq, self.slots, self.token_dim - 1), dim=-1)
        dense = dense.to(out.dtype) * self.slot_weight**0.5
        slot = pos < self.slots
        tag = dense.new_full((int(slot.sum()), 1), -((1.0 - self.slot_weight) ** 0.5))
        out[slot] = torch.cat([tag, dense[seq[slot], pos[slot]]], dim=-1)
        features["token_embeddings"] = out.view(*states.shape[:-1], self.token_dim)
        return features

    def get_config_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.config_keys}

    def save(self, output_path: str, *args, safe_serialization: bool = True, **kwargs) -> None:
        self.save_config(output_path)
        self.save_torch_weights(output_path, safe_serialization=safe_serialization)

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        subfolder: str = "",
        token=None,
        cache_folder=None,
        revision=None,
        local_files_only: bool = False,
        **kwargs,
    ):
        hub = {
            "subfolder": subfolder,
            "token": token,
            "cache_folder": cache_folder,
            "revision": revision,
            "local_files_only": local_files_only,
        }
        model = cls(**cls.load_config(model_name_or_path=model_name_or_path, **hub))
        return cls.load_torch_weights(model_name_or_path=model_name_or_path, model=model, **hub)

    def __repr__(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        return f"HybridTokens({self.get_config_dict()}, params={n / 1e6:.1f}M)"
