"""Tách ảnh đoạn văn thành các dòng bằng phân ngưỡng Otsu và chiếu ngang.

Đây là detector đơn giản, không cần train: hợp với ảnh văn bản thẳng, nền sáng hoặc nền tối đồng đều,
một cột. Ảnh nghiêng nhiều, nhiều cột hoặc ảnh chụp ngoài trời cần detector học sâu (DBNet/PP-OCR).
Trả về hộp theo toạ độ ảnh gốc, đã sắp từ trên xuống dưới.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

MAX_SIDE = 1600
MAX_LINES = 80


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def polygon(self):
        return [[self.x, self.y], [self.x + self.w, self.y],
                [self.x + self.w, self.y + self.h], [self.x, self.y + self.h]]


def otsu_threshold(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    omega = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256))
    denom = omega * (omega[-1] - omega)
    between = np.divide((mu[-1] * omega - mu * omega[-1]) ** 2, denom,
                        out=np.zeros(256), where=denom > 0)
    return int(np.argmax(between))


def _runs(mask: np.ndarray):
    """Các đoạn liên tiếp True dưới dạng [start, end)."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def detect_lines(image: Image.Image) -> list[Box]:
    width, height = image.size
    scale = min(1.0, MAX_SIDE / max(width, height))
    small = image.convert("L")
    if scale < 1:
        small = small.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                             Image.Resampling.BILINEAR)
    gray = np.asarray(small, dtype=np.uint8)
    h, w = gray.shape
    threshold = otsu_threshold(gray)
    dark_text = gray.mean() >= threshold
    ink = gray < threshold if dark_text else gray > threshold

    row_frac = ink.mean(axis=1)
    # Làm mượt nhẹ để vệt nhiễu một hàng pixel không tách dòng.
    row_frac = np.convolve(row_frac, np.ones(3) / 3, mode="same")
    row_threshold = max(0.002, float(row_frac.max()) * 0.06)
    runs = _runs(row_frac > row_threshold)
    if not runs:
        return [Box(0, 0, width, height)]

    # Gộp mảnh gần nhau (dấu thanh, dấu mũ tách khỏi thân chữ), rồi bỏ vệt quá mảnh.
    median_h = float(np.median([b - a for a, b in runs]))
    merged = []
    for start, end in runs:
        if merged and start - merged[-1][1] < 0.45 * median_h:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    median_h = float(np.median([b - a for a, b in merged]))
    merged = [r for r in merged if r[1] - r[0] >= 0.3 * median_h][:MAX_LINES]

    boxes = []
    for y0, y1 in merged:
        cols = np.flatnonzero(ink[y0:y1].any(axis=0))
        if cols.size == 0:
            continue
        run_h = y1 - y0
        pad_y, pad_x = round(run_h * 0.18), round(run_h * 0.3)
        bx0, bx1 = max(0, cols[0] - pad_x), min(w, cols[-1] + 1 + pad_x)
        by0, by1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
        boxes.append(Box(round(bx0 / scale), round(by0 / scale),
                         round((bx1 - bx0) / scale), round((by1 - by0) / scale)))
    return boxes or [Box(0, 0, width, height)]


def crop(image: Image.Image, box: Box) -> Image.Image:
    return image.crop((box.x, box.y, box.x + box.w, box.y + box.h))
