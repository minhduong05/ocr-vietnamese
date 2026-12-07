"""Model 2 from the team's Transformer_OCR_Model.ipynb, for loading its checkpoint.

The CRNN-compatible CNN is the same layer sequence already defined in this repo.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.models.crnn.model import build_line_cnn


class SinusoidalPosition(nn.Module):
    def __init__(self, dim, dropout, base):
        super().__init__()
        self.register_buffer('frequencies', torch.exp(-math.log(base) * torch.arange(0, dim, 2).float() / dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, offset=0):
        positions = torch.arange(offset, offset + x.size(1), device=x.device, dtype=torch.float32)
        angles = positions[:, None] * self.frequencies[None, :]
        pe = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return self.dropout(x + pe.to(x.dtype)[None])


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = [nn.Linear(dim, dim) for _ in range(4)]

    def split(self, x):
        return x.view(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)

    def kv(self, x):
        return self.split(self.k_proj(x)), self.split(self.v_proj(x))

    def attend(self, query, key, value, allowed=None, causal=False):
        result = F.scaled_dot_product_attention(
            query, key, value, attn_mask=allowed, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0)
        result = result.transpose(1, 2).contiguous().flatten(2)
        return self.out_proj(result)

    def forward(self, query, source=None, allowed=None, causal=False):
        k, v = self.kv(query if source is None else source)
        return self.attend(self.split(self.q_proj(query)), k, v, allowed, causal)


class EncoderLayer(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m['d_model']
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = MultiHeadAttention(d, m['heads'], m['attention_dropout'])
        self.ffn = nn.Sequential(nn.Linear(d, m['ffn_dim']), nn.GELU(),
                                 nn.Dropout(m['dropout']), nn.Linear(m['ffn_dim'], d))
        self.drop = nn.Dropout(m['dropout'])

    def forward(self, x, allowed):
        x = x + self.drop(self.attention(self.norm1(x), allowed=allowed))
        return x + self.drop(self.ffn(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m['d_model']
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(d) for _ in range(3)]
        self.self_attention = MultiHeadAttention(d, m['heads'], m['attention_dropout'])
        self.cross_attention = MultiHeadAttention(d, m['heads'], m['attention_dropout'])
        self.ffn = nn.Sequential(nn.Linear(d, m['ffn_dim']), nn.GELU(),
                                 nn.Dropout(m['dropout']), nn.Linear(m['ffn_dim'], d))
        self.drop = nn.Dropout(m['dropout'])

    def forward(self, x, memory, allowed):
        # Tokens được right-pad; causal mask ngăn mọi vị trí hợp lệ nhìn thấy PAD ở tương lai.
        # Loss bỏ toàn bộ query PAD, nên không cần ghép mask target BxLxL gây tốn VRAM.
        x = x + self.drop(self.self_attention(self.norm1(x), causal=True))
        x = x + self.drop(self.cross_attention(self.norm2(x), memory, allowed))
        return x + self.drop(self.ffn(self.norm3(x)))

    def step(self, x, cache, memory_kv, allowed):
        a = self.self_attention
        normalized = self.norm1(x)
        new_k, new_v = a.kv(normalized)
        if cache is not None:
            new_k = torch.cat((cache[0], new_k), dim=2)
            new_v = torch.cat((cache[1], new_v), dim=2)
        # Query cuối chỉ nhìn prefix đã tạo; không dùng is_causal=True cho query dài 1.
        x = x + self.drop(a.attend(a.split(a.q_proj(normalized)), new_k, new_v))
        a = self.cross_attention
        x = x + self.drop(a.attend(a.split(a.q_proj(self.norm2(x))), *memory_kv, allowed))
        return x + self.drop(self.ffn(self.norm3(x))), (new_k, new_v)


class HoangCNNTransformer(nn.Module):
    def __init__(self, vocab_size, model_cfg):
        super().__init__()
        self.spec = dict(model_cfg)
        m = self.spec
        d = m['d_model']
        assert d % 2 == 0 and d % m['heads'] == 0
        self.cnn = build_line_cnn(m['cnn_dropout'])
        self.projection = nn.Linear(512, d)
        self.source_norm = nn.LayerNorm(d)
        self.source_position = SinusoidalPosition(d, m['dropout'], m['position_base'])
        self.target_position = SinusoidalPosition(d, m['dropout'], m['position_base'])
        self.embedding = nn.Embedding(vocab_size, d, padding_idx=0)
        self.encoder = nn.ModuleList([EncoderLayer(m) for _ in range(m['encoder_layers'])])
        self.decoder = nn.ModuleList([DecoderLayer(m) for _ in range(m['decoder_layers'])])
        self.encoder_norm, self.decoder_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.output = nn.Linear(d, vocab_size)
        self.apply(self.initialize)
        nn.init.normal_(self.embedding.weight, std=m['embedding_std'])
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    @staticmethod
    def initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

    def encode(self, images, widths):
        x = self.cnn(images).squeeze(2).transpose(1, 2)
        valid_lengths = (widths // 4).clamp(min=1, max=x.size(1))
        valid = torch.arange(x.size(1), device=x.device)[None] < valid_lengths[:, None]
        allowed = valid[:, None, None, :]  # SDPA: True = được phép attention.
        x = self.source_position(self.source_norm(self.projection(x)))
        for layer in self.encoder:
            x = layer(x, allowed)
        return self.encoder_norm(x), allowed

    def embed(self, ids, offset=0):
        return self.target_position(self.embedding(ids) * math.sqrt(self.spec['d_model']), offset)

    def decode_full(self, ids, memory, allowed):
        x = self.embed(ids)
        for layer in self.decoder:
            x = layer(x, memory, allowed)
        return self.output(self.decoder_norm(x))

    def forward(self, images, widths, decoder_input):
        memory, allowed = self.encode(images, widths)
        return self.decode_full(decoder_input, memory, allowed)

    def decode_step(self, ids, offset, caches, memory_kvs, allowed):
        x = self.embed(ids, offset)
        new_caches = []
        for layer, cache, memory_kv in zip(self.decoder, caches, memory_kvs):
            x, cache = layer.step(x, cache, memory_kv, allowed)
            new_caches.append(cache)
        return self.output(self.decoder_norm(x))[:, -1], new_caches

    @torch.inference_mode()
    def generate_from_memory(self, memory, allowed, max_new_tokens):
        assert not self.training, 'Gọi model.eval() trước khi generate.'
        batch = memory.size(0)
        ids = torch.ones((batch, 1), dtype=torch.long, device=memory.device)
        done = torch.zeros(batch, dtype=torch.bool, device=memory.device)
        caches = [None] * len(self.decoder)
        memory_kvs = [layer.cross_attention.kv(memory) for layer in self.decoder]
        generated = torch.zeros((batch, max_new_tokens), dtype=torch.long, device=memory.device)
        for step in range(max_new_tokens):
            logits, caches = self.decode_step(ids, step, caches, memory_kvs, allowed)
            logits[:, :2] = -torch.inf  # Không sinh PAD/SOS.
            next_ids = logits.argmax(-1)
            next_ids = torch.where(done, torch.zeros_like(next_ids), next_ids)
            generated[:, step] = next_ids
            done |= next_ids.eq(2)
            ids = next_ids[:, None]
            if bool(done.all()):
                break
        return generated[:, :step + 1], ~done

    @torch.inference_mode()
    def generate(self, images, widths, max_new_tokens):
        memory, allowed = self.encode(images, widths)
        return self.generate_from_memory(memory, allowed, max_new_tokens)
