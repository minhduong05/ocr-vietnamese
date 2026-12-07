"""Load OCR checkpoints and recognize cropped Vietnamese text lines."""

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import mean
from typing import Literal
from unicodedata import normalize

import numpy as np
import torch
from PIL import Image
from torch.torch_version import TorchVersion

from src.models.crnn.model import CRNN
from src.models.transformer.hoang import HoangCNNTransformer as TransformerOCR


ModelName = Literal["crnn", "transformer"]
IMAGE_HEIGHT, MAX_WIDTH, STRIDE = 64, 3200, 4
PAD, BOS, EOS = 0, 1, 2
MAX_DECODE_STEPS = 342
BATCH_SIZE = 8
EOS_BEAM_SIZE = 3


@dataclass(frozen=True)
class Recognition:
    text: str
    confidence: float
    no_eos: bool = False
    eos_retry: bool = False


def _prepare(lines: list[Image.Image], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    widths = [min(MAX_WIDTH, max(STRIDE, round(IMAGE_HEIGHT * line.width / line.height))) for line in lines]
    padded_width = ((max(widths) + STRIDE - 1) // STRIDE) * STRIDE
    pixels = np.full((len(lines), 1, IMAGE_HEIGHT, padded_width), 255, dtype=np.uint8)
    for index, (line, width) in enumerate(zip(lines, widths, strict=True)):
        pixels[index, 0, :, :width] = np.asarray(
            line.convert("L").resize((width, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
        )
    images = torch.from_numpy(pixels).to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)
    return images, torch.tensor(widths, device=device)


class LineRecognizer:
    def __init__(self, name: ModelName, path: Path, device: torch.device, *, fine_tuned: bool = True):
        # The original Transformer checkpoint stores torch.__version__ as TorchVersion.
        load_context = (
            torch.serialization.safe_globals([TorchVersion])
            if name == "transformer" and not fine_tuned else nullcontext()
        )
        with load_context:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        vocab = tuple(checkpoint["vocab"])
        if name == "crnn":
            if fine_tuned and checkpoint.get("method") != "full":
                raise ValueError("CRNN cần best_merged.pt của lượt full fine-tuning.")
            special = ("<blank>",)
            model = CRNN(len(vocab))
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        elif name == "transformer":
            special = ("<pad>", "<sos>", "<eos>")
            config = checkpoint["model_config"] if fine_tuned else checkpoint["config"]["model"]
            model = TransformerOCR(len(vocab), config)
            model.load_state_dict(checkpoint["model"], strict=True)
        else:
            raise ValueError(f"Model OCR ngoài cấu hình: {name}")
        if (vocab[:len(special)] != special or len(vocab) <= len(special)
                or len(vocab) != len(set(vocab))):
            raise ValueError(f"Vocab checkpoint {name} không hợp lệ.")
        self.name = name
        self.device = device
        self.vocab = vocab
        stage = "full" if fine_tuned else "original"
        self.version = f"{stage}-epoch-{checkpoint['epoch']}"
        self.model = model.to(device).eval()

    @torch.inference_mode()
    def recognize(self, lines: list[Image.Image], *, eos_fallback: bool = False) -> list[Recognition]:
        results = []
        for start in range(0, len(lines), BATCH_SIZE):
            images, widths = _prepare(lines[start:start + BATCH_SIZE], self.device)
            if self.name == "crnn":
                results.extend(self._ctc(images, widths))
            else:
                results.extend(self._transformer(images, widths, eos_fallback=eos_fallback))
        return results

    def _ctc(self, images: torch.Tensor, widths: torch.Tensor) -> list[Recognition]:
        probabilities = self.model(images).transpose(0, 1).float().softmax(dim=-1)
        scores, tokens = probabilities.max(dim=-1)
        lengths = (widths // STRIDE).clamp(min=1, max=tokens.size(1))
        results = []
        for row, probs, length in zip(tokens.tolist(), scores.tolist(), lengths.tolist(), strict=True):
            groups = groupby(zip(row[:length], probs[:length], strict=True), key=lambda item: item[0])
            decoded = [(self.vocab[token], max(score for _, score in group)) for token, group in groups if token]
            text = normalize("NFC", "".join(char for char, _ in decoded))
            results.append(Recognition(text, mean(score for _, score in decoded) if decoded else 0.0))
        return results

    def _beam_with_eos(self, memory: torch.Tensor, allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Find a completed candidate for each line using the decoder's existing KV cache."""
        batch = memory.size(0)
        vocab_size = len(self.vocab)
        beam_size = min(EOS_BEAM_SIZE, vocab_size - 3)
        device = memory.device
        memory_kvs = [
            tuple(value.repeat_interleave(beam_size, dim=0) for value in layer.cross_attention.kv(memory))
            for layer in self.model.decoder
        ]
        allowed = allowed.repeat_interleave(beam_size, dim=0)
        caches = [None] * len(memory_kvs)
        token = torch.full((batch * beam_size, 1), BOS, dtype=torch.long, device=device)
        scores = torch.full((batch, beam_size), -torch.inf, device=device)
        scores[:, 0] = 0
        lengths = torch.zeros_like(scores, dtype=torch.long)
        finished = torch.zeros_like(scores, dtype=torch.bool)
        paths = torch.empty((batch, beam_size, 0), dtype=torch.long, device=device)
        batch_ids = torch.arange(batch, device=device)[:, None]

        for offset in range(MAX_DECODE_STEPS):
            logits, caches = self.model.decode_step(token, offset, caches, memory_kvs, allowed)
            logits = logits.float().reshape(batch, beam_size, vocab_size)
            logits[..., :EOS] = -torch.inf
            log_probs = logits.log_softmax(dim=-1).masked_fill(finished[..., None], -torch.inf)
            log_probs[..., PAD] = torch.where(finished, 0.0, -torch.inf)
            if offset == 0:
                log_probs[..., EOS] = -torch.inf  # A retry must produce at least one character.

            candidates = scores[..., None] + log_probs
            next_lengths = lengths + (~finished).long()
            rank = candidates / ((5.0 + next_lengths[..., None]) / 6.0).pow(0.7)
            chosen = rank.flatten(1).topk(beam_size, dim=1).indices
            parents, next_tokens = chosen // vocab_size, chosen % vocab_size
            scores = candidates.flatten(1).gather(1, chosen)
            lengths = next_lengths.gather(1, parents)
            finished = finished.gather(1, parents) | (next_tokens.eq(EOS) & scores.isfinite())
            paths = torch.cat((paths[batch_ids, parents], next_tokens[..., None]), dim=2)
            if bool((finished | ~scores.isfinite()).all()):
                break

            flat_parents = (batch_ids * beam_size + parents).flatten()
            caches = [tuple(value.index_select(0, flat_parents) for value in pair) for pair in caches]
            token = next_tokens.masked_fill(finished, PAD).reshape(batch * beam_size, 1)

        rank = scores / ((5.0 + lengths) / 6.0).pow(0.7)
        winner = rank.masked_fill(~finished, -torch.inf).argmax(dim=1, keepdim=True)
        return paths[batch_ids, winner].squeeze(1), finished.any(dim=1)

    def retry_missing_eos(self, memory, allowed, tokens, misses) -> None:
        """Replace successful retries in the supplied token and missing-EOS tensors."""
        retry_indices = misses.nonzero(as_tuple=True)[0]
        if not retry_indices.numel():
            return
        candidates, recovered = self._beam_with_eos(memory[retry_indices], allowed[retry_indices])
        recovered_indices = retry_indices[recovered]
        tokens[recovered_indices] = PAD
        tokens[recovered_indices, :candidates.size(1)] = candidates[recovered]
        misses[recovered_indices] = False

    def _transformer(self, images: torch.Tensor, widths: torch.Tensor, *, eos_fallback: bool) -> list[Recognition]:
        memory, allowed = self.model.encode(images, widths)
        tokens, misses = self.model.generate_from_memory(memory, allowed, MAX_DECODE_STEPS)
        retried = misses.clone() if eos_fallback else torch.zeros_like(misses)
        if eos_fallback:
            self.retry_missing_eos(memory, allowed, tokens, misses)

        # Score the generated prefixes in one decoder pass for the demo's token confidence.
        inputs = torch.cat((torch.full_like(tokens[:, :1], BOS), tokens[:, :-1]), dim=1)
        logits = self.model.decode_full(inputs, memory, allowed).float()
        logits[:, :, :EOS] = -torch.inf
        scores = logits.softmax(dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        results = []
        for row, probs, missed, retried_line in zip(
            tokens.tolist(), scores.tolist(), misses.tolist(), retried.tolist(), strict=True
        ):
            end = row.index(EOS) if EOS in row else len(row)
            text = normalize("NFC", "".join(self.vocab[token] for token in row[:end]))
            results.append(Recognition(text, mean(probs[:end]) if end else 0.0, missed, retried_line))
        return results
