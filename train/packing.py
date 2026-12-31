"""Padding-free encoding for training with FlashAttention-2.

Texts of one batch have very different lengths. Instead of padding them, the collator writes all queries and
documents of a batch back to back into one long sequence; FlashAttention-2 gets the sequence boundaries, so no token
attends to another text. The output is scattered back into the padded (batch, length, dim) layout, so the loss sees
the usual tensors. The result is the same function of the weights as the padded forward pass, only faster.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def enable_packing(model) -> None:
    """Teach the model's first module to accept packed features (everything else passes through unchanged)."""
    transformer = model[0]
    if getattr(transformer, "_packing_enabled", False):
        return
    if transformer.auto_model.config._attn_implementation != "flash_attention_2":
        raise ValueError("packed encoding needs attn_implementation='flash_attention_2'")
    original = transformer.forward

    def forward(features, **kwargs):
        if "cu_seq_lens_q" not in features:
            return original(features, **kwargs)
        keys = ("input_ids", "position_ids", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
        packed = {k: features[k] for k in keys}
        if hasattr(transformer, "branched"):  # two tops (train/modeling/branched_transformer.py)
            features["token_embeddings"], features["dense_states"] = transformer.branched(**packed)
        else:
            features["token_embeddings"] = transformer.auto_model(**packed, return_dict=True)[0]
        return features

    transformer.forward = forward
    transformer._packing_enabled = True


def pack_columns(batch: dict, columns: list[str]) -> None:
    """Collator side (CPU): pack the query column and the document columns, in this order, into one flat sequence.

    Everything the GPU side needs is computed here, under the prefix of the first column, so that
    sentence-transformers hands it to the loss together with the query: pk_ids / pk_pos (1, T), pk_cu (n + 1,)
    int32, pk_max, pk_nq (number of query tokens), pk_dlen (padded document length), pk_qidx / pk_didx (positions of
    the real tokens in the padded layouts).
    """
    q_ids, q_mask = batch[f"{columns[0]}_input_ids"], batch[f"{columns[0]}_attention_mask"].bool()
    d_ids = torch.cat([batch[f"{c}_input_ids"] for c in columns[1:]])
    d_mask = torch.cat([batch[f"{c}_attention_mask"] for c in columns[1:]]).bool()
    lengths = torch.cat([q_mask.sum(1), d_mask.sum(1)])
    flat = torch.cat([q_ids[q_mask], d_ids[d_mask]])
    starts = F.pad(lengths.cumsum(0)[:-1], (1, 0))
    prefix = f"{columns[0]}_pk_"
    batch[prefix + "ids"] = flat.unsqueeze(0)
    batch[prefix + "pos"] = (torch.arange(flat.numel()) - torch.repeat_interleave(starts, lengths)).unsqueeze(0)
    batch[prefix + "cu"] = F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    batch[prefix + "max"] = int(lengths.max())
    batch[prefix + "nq"] = int(q_mask.sum())
    batch[prefix + "dlen"] = int(d_ids.size(1))
    batch[prefix + "qidx"] = q_mask.flatten().nonzero().squeeze(1)
    batch[prefix + "didx"] = d_mask.flatten().nonzero().squeeze(1)


def packed_embeddings(model, query: dict, n_docs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU side: one model call for all queries and documents, scattered back into the padded layouts
    (queries (B, Lq, dim); documents (n_docs * B, Ld, dim), column after column).
    """
    flat = model(
        {
            "input_ids": query["pk_ids"],
            "position_ids": query["pk_pos"],
            "cu_seq_lens_q": query["pk_cu"],
            "cu_seq_lens_k": query["pk_cu"],
            "max_length_q": query["pk_max"],
            "max_length_k": query["pk_max"],
        }
    )["token_embeddings"][0]
    batch_size, q_len = query["input_ids"].shape
    d_len, nq = query["pk_dlen"], query["pk_nq"]
    q_emb = flat.new_zeros(batch_size * q_len, flat.size(-1)).index_copy(0, query["pk_qidx"], flat[:nq])
    d_emb = flat.new_zeros(n_docs * batch_size * d_len, flat.size(-1)).index_copy(0, query["pk_didx"], flat[nq:])
    return q_emb.view(batch_size, q_len, -1), d_emb.view(n_docs * batch_size, d_len, -1)
