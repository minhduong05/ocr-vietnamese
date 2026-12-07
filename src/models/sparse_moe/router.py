"""Sparse top-1 routing for Transformer OCR feed-forward blocks."""

import torch
from torch import nn

from src.models.transformer.model import DenseFFN


class SparseTop1FFN(nn.Module):
    def __init__(self, dim, hidden, dropout, num_experts=3):
        super().__init__()
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(DenseFFN(dim, hidden, dropout).layers for _ in range(num_experts))
        self.register_buffer("counts", torch.zeros(num_experts, dtype=torch.long), persistent=False)

    def forward(self, x, valid):
        flat = x.flatten(0, 1)
        indices = valid.flatten().nonzero(as_tuple=True)[0]
        tokens = flat.index_select(0, indices)
        if not tokens.size(0):
            return torch.zeros_like(x), x.new_zeros((), dtype=torch.float32)

        # FP32 probabilities keep routing decisions stable under BF16 autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            probabilities = self.router(tokens.float()).softmax(dim=-1)
        gate, choice = probabilities.max(dim=-1)
        values = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            selected = (choice == expert_id).nonzero(as_tuple=True)[0]
            if selected.numel():
                result = expert(tokens.index_select(0, selected)) * gate[selected, None].to(tokens.dtype)
                values.index_copy_(0, selected, result.to(values.dtype))
        out = torch.zeros_like(flat).index_copy(0, indices, values).reshape_as(x)

        auxiliary = x.new_zeros((), dtype=torch.float32)
        if self.training:
            counts = torch.bincount(choice, minlength=len(self.experts))
            self.counts.add_(counts)
            fractions = counts.float() / tokens.size(0)
            auxiliary = len(self.experts) * (fractions * probabilities.mean(dim=0)).sum()
        return out, auxiliary
