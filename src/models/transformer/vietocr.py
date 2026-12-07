"""VietOCR-style VGG19-BN + Transformer for cropped lines, with optional sparse MoE.

Architecture reference: pbcquoc/vietocr, commit fe8c3a7fc714aec57ab81cec844eb3adf0c1636c.
The implementation uses PyTorch with batch-first tensors and cached greedy decoding.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class VietVGG19(nn.Module):
    def __init__(self, d_model, in_channels=3, *, collapse_height=False):
        super().__init__()
        layers = []
        self.collapse_height = collapse_height
        for channels, count, pool in (
            (64, 2, (2, 2)), (128, 2, (2, 2)), (256, 4, (2, 1)),
            (512, 4, (2, 1)), (512, 4, (1, 1)),
        ):
            for _ in range(count):
                conv = nn.Conv2d(in_channels, channels, 3, padding=1)
                nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(conv.bias)
                layers.extend((conv, nn.BatchNorm2d(channels), nn.ReLU(inplace=True)))
                in_channels = channels
            if pool != (1, 1):  # The last upstream AvgPool(1, 1) is an identity.
                layers.append(nn.AvgPool2d(pool))
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(0.5)
        self.projection = nn.Conv2d(512, d_model, 1)

    def forward(self, images):
        x = self.projection(self.dropout(self.features(images)))
        if self.collapse_height:
            x = x.mean(dim=2, keepdim=True)
        # Flatten in width-major order, keeping one token per column when collapsed.
        return x.permute(0, 3, 2, 1).flatten(1, 2)


class VietSparseFFN(nn.Module):
    """Dispatch each valid token to one expert without an expert capacity limit."""

    def __init__(self, dim, hidden, dropout, num_experts):
        super().__init__()
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
            for _ in range(num_experts)
        )
        self.register_buffer("expert_tokens", torch.zeros(num_experts, dtype=torch.long))

    def forward(self, x, valid):
        flat = x.flatten(0, 1)
        valid = valid.reshape(-1)
        num_experts = len(self.experts)
        with torch.autocast(device_type=x.device.type, enabled=False):
            router_logits = self.router(flat.float())
            probabilities = router_logits.softmax(dim=-1)
        gate, expert_id = probabilities.max(dim=-1)
        # The extra bucket excludes padding and finished sequences from the experts.
        expert_id = expert_id.masked_fill(~valid, num_experts)
        counts = expert_id.new_zeros(num_experts + 1).scatter_add_(
            0, expert_id, torch.ones_like(expert_id)
        )[:num_experts]
        sizes = counts.tolist()
        num_active = sum(sizes)
        if num_active == 0:
            return torch.zeros_like(x), x.new_zeros(2, dtype=torch.float32)

        order = expert_id.argsort()[:num_active]
        routed = flat.index_select(0, order)
        pieces = [expert(tokens) for expert, tokens in zip(self.experts, routed.split(sizes))
                  if tokens.size(0)]
        values = torch.cat(pieces)
        values = values * gate.index_select(0, order)[:, None].to(values.dtype)
        result = torch.zeros_like(flat).index_copy_(0, order, values.to(flat.dtype))

        if self.training:
            self.expert_tokens.add_(counts)
            probabilities = probabilities.index_select(0, order)
            balance = num_experts * ((counts / num_active) * probabilities.mean(dim=0)).sum()
            z_loss = router_logits.index_select(0, order).logsumexp(dim=-1).square().mean()
            auxiliary = torch.stack((balance, z_loss))
        else:
            auxiliary = x.new_zeros(2, dtype=torch.float32)
        return result.reshape_as(x), auxiliary


def split_attention_heads(x, attention):
    return x.unflatten(-1, (attention.num_heads, attention.head_dim)).transpose(1, 2)


def project_image_kv(memory, attention):
    dim = attention.embed_dim
    projected = F.linear(memory, attention.in_proj_weight[dim:], attention.in_proj_bias[dim:])
    return tuple(split_attention_heads(tensor, attention) for tensor in projected.chunk(2, dim=-1))


def projected_attention(attention, q, k, v, allowed=None, *, dropout=0.0):
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=dropout)
    return attention.out_proj(x.transpose(1, 2).flatten(-2))


class PositionCrossFusion(nn.Module):
    """Mix content and position-only image queries with one shared image K/V cache."""

    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x, positions, attention, k, v, allowed):
        dim = attention.embed_dim
        content_q = F.linear(x, attention.in_proj_weight[:dim], attention.in_proj_bias[:dim])
        position_q = self.query(positions.to(dtype=x.dtype)).unsqueeze(0).expand(x.size(0), -1, -1)
        dropout = attention.dropout if self.training else 0.0
        content = projected_attention(attention, split_attention_heads(content_q, attention),
                                      k, v, allowed, dropout=dropout)
        positional = projected_attention(attention, split_attention_heads(position_q, attention),
                                         k, v, allowed, dropout=dropout)
        positional_weight = self.gate(torch.cat((content, positional), dim=-1)).sigmoid()
        return torch.lerp(content, positional, positional_weight.to(dtype=content.dtype))


class VietMoELayer(nn.Module):
    def __init__(self, dim, heads, ff_dim, num_experts, *, decoder, position_cross=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        if decoder:
            self.multihead_attn = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
            self.norm2 = nn.LayerNorm(dim)
        self.position_cross = PositionCrossFusion(dim) if position_cross else None
        self.ffn = VietSparseFFN(dim, ff_dim, 0.1, num_experts)
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(0.1)

    def finish_ffn(self, x, valid):
        delta, auxiliary = self.ffn(x, valid)
        return self.ffn_norm(x + self.dropout(delta)), auxiliary

    def forward(self, x, valid, attention_mask=None, memory=None, memory_pad=None, positions=None):
        attn, _ = self.self_attn(x, x, x, attn_mask=attention_mask, key_padding_mask=~valid,
                                 need_weights=False)
        x = self.norm1(x + self.dropout(attn))
        if memory is not None:
            if self.position_cross is None:
                attn, _ = self.multihead_attn(x, memory, memory, key_padding_mask=memory_pad, need_weights=False)
            else:
                k, v = project_image_kv(memory, self.multihead_attn)
                attn = self.position_cross(x, positions, self.multihead_attn, k, v, (~memory_pad)[:, None, None, :])
            x = self.norm2(x + self.dropout(attn))
        return self.finish_ffn(x, valid)


class VietMoEStack(nn.Module):
    def __init__(self, dim, heads, ff_dim, depth, num_experts, *, decoder, position_decoder_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(
            VietMoELayer(dim, heads, ff_dim, num_experts, decoder=decoder,
                         position_cross=index == position_decoder_layer) for index in range(1, depth + 1)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, valid, attention_mask=None, memory=None, memory_pad=None, positions=None):
        auxiliary = []
        for layer in self.layers:
            x, loss = layer(x, valid, attention_mask, memory, memory_pad, positions)
            auxiliary.append(loss)
        return self.norm(x), torch.stack(auxiliary)


class VietMoESequence(nn.Module):
    def __init__(self, dim, heads, ff_dim, encoder_layers, decoder_layers, num_experts, position_decoder_layer):
        super().__init__()
        self.encoder = VietMoEStack(dim, heads, ff_dim, encoder_layers, num_experts, decoder=False)
        self.decoder = VietMoEStack(dim, heads, ff_dim, decoder_layers, num_experts, decoder=True,
                                    position_decoder_layer=position_decoder_layer)


class VietOCRTransformer(nn.Module):
    def __init__(self, vocab_size, pad, bos, eos, *, d_model=256, heads=8,
                 encoder_layers=6, decoder_layers=6, ff_dim=2048, max_positions=1024, num_experts=0,
                 in_channels=3, collapse_height=False, position_decoder_layer=None, ctc_classes=0):
        super().__init__()
        self.pad, self.bos, self.eos = pad, bos, eos
        self.scale = math.sqrt(d_model)
        self.num_experts = num_experts
        if position_decoder_layer is not None and not (num_experts and 1 <= position_decoder_layer <= decoder_layers):
            raise ValueError("Position cross-attention needs a valid MoE decoder layer.")
        self.backbone = VietVGG19(d_model, in_channels, collapse_height=collapse_height)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad)
        self.position_dropout = nn.Dropout(0.1)
        if num_experts:
            self.transformer = VietMoESequence(d_model, heads, ff_dim, encoder_layers,
                                              decoder_layers, num_experts, position_decoder_layer)
        else:
            self.transformer = nn.Transformer(
                d_model, heads, encoder_layers, decoder_layers, ff_dim, dropout=0.1,
                activation="relu", batch_first=True, norm_first=False,
            )
        self.classifier = nn.Linear(d_model, vocab_size)
        self.ctc_head = nn.Linear(d_model, ctc_classes) if ctc_classes else None
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        phase = torch.arange(max_positions)[:, None] * frequency
        position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :d_model]
        self.register_buffer("position", position, persistent=False)

    def add_position(self, x, offset=0):
        pos = self.position[offset:offset + x.size(1)].to(dtype=x.dtype)
        return self.position_dropout(x * self.scale + pos)

    def embed(self, ids, offset=0):
        embedding = self.embedding(ids.clamp_min(0))
        # The mask sentinel occupies a position, and only its character embedding is zero.
        embedding = embedding.masked_fill(ids.lt(0).unsqueeze(-1), 0)
        return self.add_position(embedding, offset)

    def _encode(self, images, widths):
        features = self.backbone(images)
        rows_per_column = features.size(1) // (images.size(-1) // 4)
        lengths = (widths // 4) * rows_per_column
        src_pad = torch.arange(features.size(1), device=widths.device)[None, :] >= lengths[:, None]
        features = self.add_position(features)
        if self.num_experts:
            memory, auxiliary = self.transformer.encoder(features, ~src_pad)
        else:
            memory = self.transformer.encoder(features, src_key_padding_mask=src_pad)
            auxiliary = memory.new_zeros((1, 2), dtype=torch.float32)
        return memory, src_pad, auxiliary

    def encode(self, images, widths):
        memory, src_pad, _ = self._encode(images, widths)
        return memory, src_pad

    def _decode(self, ids, memory, src_pad):
        steps = ids.size(1)
        causal = torch.ones(steps, steps, dtype=torch.bool, device=ids.device).triu(1)
        embedded = self.embed(ids)
        if self.num_experts:
            out, auxiliary = self.transformer.decoder(embedded, ids.ne(self.pad), causal, memory, src_pad,
                                                      self.position[:steps])
        else:
            out = self.transformer.decoder(embedded, memory, tgt_mask=causal,
                                           tgt_key_padding_mask=ids.eq(self.pad),
                                           memory_key_padding_mask=src_pad, tgt_is_causal=True)
            auxiliary = out.new_zeros((1, 2), dtype=torch.float32)
        return self.classifier(out), auxiliary

    def decode(self, ids, memory, src_pad):
        logits, _ = self._decode(ids, memory, src_pad)
        return logits

    def forward(self, images, widths, ids, *, return_aux=False, return_router_stats=False, return_ctc=False):
        memory, src_pad, encoder_aux = self._encode(images, widths)
        logits, decoder_aux = self._decode(ids, memory, src_pad)
        if return_aux or return_router_stats or return_ctc:
            stats = torch.cat((encoder_aux, decoder_aux)).mean(dim=0)
            if return_ctc:
                if self.ctc_head is None:
                    raise ValueError("This model has no auxiliary CTC head.")
                return logits, stats, self.ctc_head(memory)
            if return_router_stats:
                return logits, stats
            return logits, stats[0]
        return logits

    def take_router_counts(self, *, reset=True):
        named = [(name, module) for name, module in self.named_modules() if isinstance(module, VietSparseFFN)]
        if not named:
            return {}
        counts = torch.stack([module.expert_tokens for _, module in named]).tolist()
        if reset:
            for _, module in named:
                module.expert_tokens.zero_()
        return {name: values for (name, _), values in zip(named, counts)}

    split_heads = staticmethod(split_attention_heads)
    cross_cache = staticmethod(project_image_kv)
    attend = staticmethod(projected_attention)

    def cached_step(self, token, offset, allowed, cross_kv, self_kv, max_steps):
        x = self.embed(token, offset)
        valid = token.ne(self.pad)
        for index, layer in enumerate(self.transformer.decoder.layers):
            self_attn = layer.self_attn
            q, k, v = F.linear(x, self_attn.in_proj_weight, self_attn.in_proj_bias).chunk(3, dim=-1)
            q, k, v = (self.split_heads(tensor, self_attn) for tensor in (q, k, v))
            if self_kv[index] is None:
                shape = (k.size(0), k.size(1), max_steps, k.size(-1))
                self_kv[index] = k.new_empty(shape), v.new_empty(shape)
            cached_k, cached_v = self_kv[index]
            cached_k[:, :, offset:offset + 1].copy_(k)
            cached_v[:, :, offset:offset + 1].copy_(v)
            x = layer.norm1(x + self.attend(self_attn, q, cached_k[:, :, :offset + 1],
                                            cached_v[:, :, :offset + 1]))
            cross_attn = layer.multihead_attn
            k, v = cross_kv[index]
            if self.num_experts and layer.position_cross is not None:
                delta = layer.position_cross(x, self.position[offset:offset + 1], cross_attn, k, v, allowed)
            else:
                d = cross_attn.embed_dim
                q = F.linear(x, cross_attn.in_proj_weight[:d], cross_attn.in_proj_bias[:d])
                delta = self.attend(cross_attn, self.split_heads(q, cross_attn), k, v, allowed)
            x = layer.norm2(x + delta)
            if self.num_experts:
                x, _ = layer.finish_ffn(x, valid)
            else:
                x = layer.norm3(x + layer.linear2(layer.activation(layer.linear1(x))))
        return self.classifier(self.transformer.decoder.norm(x))[:, 0]

    @torch.inference_mode()
    def generate(self, images, widths, max_steps, *, stop_after=None):
        if self.training:
            raise RuntimeError("Call model.eval() before cached decoding.")
        memory, src_pad = self.encode(images, widths)
        allowed = (~src_pad)[:, None, None, :]
        layers = self.transformer.decoder.layers
        cross_kv = [self.cross_cache(memory, layer.multihead_attn) for layer in layers]
        self_kv = [None] * len(layers)
        token = torch.full((len(images), 1), self.bos, device=images.device, dtype=torch.long)
        finished = torch.zeros(len(images), device=images.device, dtype=torch.bool)
        result = []
        decode_steps = max_steps if stop_after is None else min(max_steps, stop_after)
        for step in range(decode_steps):
            logits = self.cached_step(token, step, allowed, cross_kv, self_kv, max_steps)
            logits[:, [self.pad, self.bos]] = -torch.inf
            token = logits.argmax(-1).masked_fill(finished, self.pad)
            result.append(token)
            finished |= token.eq(self.eos)
            token = token.masked_fill(finished, self.pad)[:, None]
            # Checking every eight tokens limits CPU/GPU synchronization.
            if (step + 1) % 8 == 0 and finished.all():
                break
        return torch.stack(result, dim=1).tolist(), (~finished).tolist()
