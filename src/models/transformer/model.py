"""Batch-first CNN/Transformer OCR, organized by backbone and sequence model.

The backbone/sequence split and separate encoder/decoder entry points follow
the design of pbcquoc/vietocr. B and C share all code except the FFN factory.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.models.crnn.model import build_line_cnn


class SinusoidalPosition(nn.Module):
    def __init__(self, dim, steps):
        super().__init__()
        frequency = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000) / dim))
        phase = torch.arange(steps)[:, None] * frequency
        table = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :dim]
        self.register_buffer("table", table, persistent=False)

    def forward(self, x, offset=0):
        stop = offset + x.size(1)
        if stop > self.table.size(0):
            raise ValueError("Sequence exceeds the configured positional table length")
        return x + self.table[offset:stop].to(x.dtype)


class Attention(nn.Module):
    """SDPA with reusable projected keys/values. True in `allowed` means visible."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("d_model must be divisible by nhead")
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.output = nn.Linear(dim, dim)

    def split_heads(self, x):
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def project_kv(self, x):
        key, value = self.key_value(x).chunk(2, dim=-1)
        return self.split_heads(key), self.split_heads(value)

    def forward(self, query, kv, allowed=None):
        q = self.split_heads(self.query(query))
        key, value = kv
        x = F.scaled_dot_product_attention(q, key, value, attn_mask=allowed,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.output(x.transpose(1, 2).flatten(2))


class DenseFFN(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, x, valid):
        return self.layers(x), x.new_zeros((), dtype=torch.float32)


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.attention = Attention(dim, heads, dropout)
        self.attn_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid):
        z = self.attn_norm(x)
        allowed = valid[:, None, None, :]
        x = x + self.dropout(self.attention(z, self.attention.project_kv(z), allowed))
        z, aux = self.ffn(self.ffn_norm(x), valid)
        return x + self.dropout(z), aux


class DecoderBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.self_attention = Attention(dim, heads, dropout)
        self.cross_attention = Attention(dim, heads, dropout)
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _after_self(self, x, memory_kv, source_mask, valid):
        z = self.cross_attention(self.cross_norm(x), memory_kv, source_mask)
        x = x + self.dropout(z)
        z, aux = self.ffn(self.ffn_norm(x), valid)
        return x + self.dropout(z), aux

    def forward(self, x, memory, source_mask, causal_mask, valid):
        z = self.self_norm(x)
        x = x + self.dropout(self.self_attention(z, self.self_attention.project_kv(z), causal_mask))
        return self._after_self(x, self.cross_attention.project_kv(memory), source_mask, valid)

    def step(self, x, previous_kv, memory_kv, source_mask, valid):
        z = self.self_norm(x)
        new_kv = self.self_attention.project_kv(z)
        kv = new_kv if previous_kv is None else tuple(
            torch.cat((old, new), dim=2) for old, new in zip(previous_kv, new_kv)
        )
        # One query at a time. The cache contains positions up to and including it.
        x = x + self.dropout(self.self_attention(z, kv))
        x, _ = self._after_self(x, memory_kv, source_mask, valid)
        return x, kv


class LanguageTransformer(nn.Module):
    def __init__(self, vocab_size, pad_idx, cfg, ffn_factory=DenseFFN):
        super().__init__()
        dim, heads, dropout = cfg["d_model"], cfg["nhead"], cfg["dropout"]
        if min(cfg["encoder_layers"], cfg["decoder_layers"]) < 1:
            raise ValueError("Encoder and decoder each need at least one layer")
        self.pad_idx = pad_idx
        self.scale = math.sqrt(dim)
        self.projection = nn.Linear(512, dim)
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad_idx)
        steps = max(cfg["max_w_train"], cfg["max_w_eval"]) // cfg["stride"]
        steps = max(steps, cfg["max_decode_steps"])
        self.position = SinusoidalPosition(dim, steps)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(EncoderBlock(dim, heads, dropout) for _ in range(cfg["encoder_layers"]))
        self.decoder = nn.ModuleList(DecoderBlock(dim, heads, dropout) for _ in range(cfg["decoder_layers"]))
        self.encoder_norm = nn.LayerNorm(dim)
        self.decoder_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, vocab_size)
        # Initialize shared modules first so the same seed gives B and C the same shared weights.
        for layer in (*self.encoder, *self.decoder):
            layer.ffn = ffn_factory(dim, cfg["expert_hidden"], dropout)

    def forward_encoder(self, features, lengths):
        valid = torch.arange(features.size(1), device=features.device)[None, :] < lengths[:, None]
        x = self.dropout(self.position(self.projection(features)))
        auxiliary = []
        for block in self.encoder:
            x, loss = block(x, valid)
            auxiliary.append(loss)
        return self.encoder_norm(x), valid, auxiliary

    def _embed(self, ids, offset=0):
        return self.dropout(self.position(self.embedding(ids) * self.scale, offset))

    def forward_decoder(self, ids, memory, source_valid):
        valid = ids.ne(self.pad_idx)
        causal = torch.ones((ids.size(1), ids.size(1)), device=ids.device, dtype=torch.bool).tril()
        allowed = causal[None, None, :, :] & valid[:, None, None, :]
        x = self._embed(ids)
        auxiliary = []
        for block in self.decoder:
            x, loss = block(x, memory, source_valid[:, None, None, :], allowed, valid)
            auxiliary.append(loss)
        return self.output(self.decoder_norm(x)), auxiliary

    def init_decode_cache(self, memory):
        return [block.cross_attention.project_kv(memory) for block in self.decoder]

    def decode_step(self, ids, offset, source_valid, self_kv, memory_kv):
        valid = ids.ne(self.pad_idx)
        x = self._embed(ids, offset)
        next_kv = []
        for block, old, memory in zip(self.decoder, self_kv, memory_kv):
            x, new = block.step(x, old, memory, source_valid[:, None, None, :], valid)
            next_kv.append(new)
        return self.output(self.decoder_norm(x))[:, 0], next_kv


class TransformerOCR(nn.Module):
    def __init__(self, vocab, pad_idx, sos_idx, eos_idx, cfg, ffn_factory=DenseFFN):
        super().__init__()
        self.vocab = tuple(vocab)
        self.pad_idx, self.sos_idx, self.eos_idx = pad_idx, sos_idx, eos_idx
        self.cnn = build_line_cnn(cfg["cnn_dropout"])
        self.sequence = LanguageTransformer(len(vocab), pad_idx, cfg, ffn_factory)

    def encode(self, images, lengths):
        features = self.cnn(images).squeeze(2).transpose(1, 2)
        return self.sequence.forward_encoder(features, lengths)

    def decode(self, ids, memory, source_valid):
        return self.sequence.forward_decoder(ids, memory, source_valid)

    def forward(self, images, lengths, ids):
        memory, valid, encoder_aux = self.encode(images, lengths)
        logits, decoder_aux = self.decode(ids, memory, valid)
        return logits, torch.stack(encoder_aux + decoder_aux).mean()

    @torch.inference_mode()
    def generate_from_memory(self, memory, valid, max_steps):
        memory_kv = self.sequence.init_decode_cache(memory)
        self_kv = [None] * len(memory_kv)
        token = torch.full((memory.size(0), 1), self.sos_idx, device=memory.device, dtype=torch.long)
        finished = torch.zeros(memory.size(0), dtype=torch.bool, device=memory.device)
        predictions = []
        for offset in range(max_steps):
            logits, self_kv = self.sequence.decode_step(token, offset, valid, self_kv, memory_kv)
            logits[:, [self.pad_idx, self.sos_idx]] = -torch.inf
            next_token = logits.argmax(dim=-1).masked_fill(finished, self.pad_idx)
            predictions.append(next_token)
            finished |= next_token.eq(self.eos_idx)
            if finished.all():
                break
            token = next_token.masked_fill(finished, self.pad_idx)[:, None]
        rows = torch.stack(predictions, dim=1).tolist()
        text = ["".join(self.vocab[idx] for idx in row if idx not in (self.pad_idx, self.eos_idx)) for row in rows]
        return text, (~finished).tolist()

    @torch.inference_mode()
    def generate(self, images, lengths, max_steps):
        memory, valid, _ = self.encode(images, lengths)
        return self.generate_from_memory(memory, valid, max_steps)
