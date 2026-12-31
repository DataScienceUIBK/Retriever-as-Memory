"""The training loss of RaM-BERT: one contrastive loss per head, on the same encoder pass."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from pylate.losses.contrastive import Contrastive, extract_skiplist_mask

from train.packing import packed_embeddings


class HybridContrastive(Contrastive):
    """L = L_tok + dense_weight * L_dense, for a model that ends with train/modeling/hybrid_tokens.py.

    The first `slots` vectors of every text belong to the dense head, the others to the token head. For each query
    of the GPU batch, the candidates are the positives and hard negatives of all queries on this GPU:

        L_tok     cross-entropy over the MaxSim scores of the token vectors, divided by `temperature`
        L_dense   cross-entropy over the mean cosine of the dense slots, multiplied by `dense_scale` (= 1 / temperature)
    """

    def __init__(
        self,
        model,
        temperature: float = 0.02,
        dense_scale: float = 50.0,
        dense_weight: float = 1.0,
        packed: bool = True,
    ) -> None:
        super().__init__(model, temperature=temperature)
        self.dense_scale, self.dense_weight, self.packed = dense_scale, dense_weight, packed
        head = model[len(model) - 1]
        self.slots, self.token_weight, self.slot_weight = head.slots, head.token_weight, head.slot_weight
        self.last_terms: dict[str, float] = {}

    def encode(
        self, columns: list[dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unit vectors and masks of the queries (B, Lq, dim) and of the documents (B, N, Ld, dim)."""
        query, docs = columns[0], columns[1:]
        batch_size = query["input_ids"].size(0)
        if self.packed:
            q_emb, d_emb = packed_embeddings(self.model, query, len(docs))
        else:
            keys = [k for k, v in docs[0].items() if isinstance(v, torch.Tensor) and v.dim() >= 1]
            q_emb = self.model({k: v for k, v in query.items() if not k.startswith("pk_")})["token_embeddings"]
            d_emb = self.model({k: torch.cat([d[k] for d in docs]) for k in keys})["token_embeddings"]
        q_emb, d_emb = F.normalize(q_emb, p=2, dim=-1), F.normalize(d_emb, p=2, dim=-1)
        model = self.model.module if hasattr(self.model, "module") else self.model
        masks = extract_skiplist_mask(sentence_features=columns, skiplist=model.skiplist)
        return q_emb, torch.stack(d_emb.split(batch_size), dim=1), masks[0], torch.stack(masks[1:], dim=1)

    def forward(
        self, sentence_features: Iterable[dict[str, torch.Tensor]], labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        queries, docs, q_mask, d_mask = self.encode(list(sentence_features))
        k, batch_size, n_docs = self.slots, queries.size(0), docs.size(1)
        targets = torch.arange(batch_size, device=queries.device) * n_docs  # each query's own positive

        # dense head: mean cosine of the slots (coordinate 0 is the tag)
        dense = torch.einsum("qsc,bnsc->qbn", queries[:, :k, 1:].float(), docs[:, :, :k, 1:].float())
        dense = dense / (k * self.slot_weight)
        dense_loss = F.cross_entropy(dense.reshape(batch_size, -1) * self.dense_scale, targets)

        # token head: MaxSim of the token vectors
        unit = self.token_weight**-0.5
        tokens = self.score_metric(
            queries[:, k:, 1:] * unit,
            docs[:, :, k:, 1:] * unit,
            queries_mask=q_mask[:, k:],
            documents_mask=d_mask[:, :, k:],
        )
        token_loss = F.cross_entropy(tokens.float() / self.temperature, targets)

        self.last_terms = {"token": float(token_loss.detach()), "dense": float(dense_loss.detach())}
        return token_loss + self.dense_weight * dense_loss
