"""Pipeline C uses the same OCR model as B with sparse feed-forward blocks."""

from functools import partial

from src.models.sparse_moe.router import SparseTop1FFN
from src.models.transformer.model import TransformerOCR


def build_moe_ocr(vocab, pad_idx, sos_idx, eos_idx, cfg):
    factory = partial(SparseTop1FFN, num_experts=cfg["num_experts"])
    return TransformerOCR(vocab, pad_idx, sos_idx, eos_idx, cfg, ffn_factory=factory)


def reset_routes(model):
    for module in model.modules():
        if isinstance(module, SparseTop1FFN):
            module.counts.zero_()


def route_report(model):
    return {name: module.counts.cpu().tolist() for name, module in model.named_modules()
            if isinstance(module, SparseTop1FFN)}
