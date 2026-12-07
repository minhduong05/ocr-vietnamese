"""Detect text regions and prepare line crops for the Phase 2 recognizers."""

from dataclasses import dataclass
from math import ceil, floor
from typing import BinaryIO

import numpy as np
import torch
from PIL import Image, ImageOps


PADDLE_MODEL = "PaddlePaddle/PP-OCRv6_medium_det_safetensors"
PADDLE_REVISION = "e49d7106adef33383df3ab7b78665970e682d7ab"
MAX_PIXELS = 20_000_000
Point = tuple[int, int]
Quad = tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class LineCrop:
    polygon: Quad
    image: Image.Image
    score: float | None = None


class PageTooLarge(ValueError):
    pass


def open_page(stream: BinaryIO) -> Image.Image:
    """Open an upright RGB image and flatten transparency on white."""
    with Image.open(stream, formats=("JPEG", "PNG", "WEBP", "BMP")) as source:
        if source.width * source.height > MAX_PIXELS:
            raise PageTooLarge("Ảnh vượt quá 20 triệu pixel.")
        upright = ImageOps.exif_transpose(source)
        if "A" in upright.getbands() or "transparency" in upright.info:
            rgba = upright.convert("RGBA")
            upright = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return upright.convert("RGB")


def _otsu_threshold(pixels: np.ndarray) -> int:
    histogram = np.bincount(pixels.ravel(), minlength=256)
    weight = histogram.cumsum()
    weighted = (histogram * np.arange(256)).cumsum()
    other_weight = weight[-1] - weight
    numerator = (weighted * weight[-1] - weighted[-1] * weight) ** 2.0
    valid = (weight > 0) & (other_weight > 0)
    variance = np.divide(
        numerator, weight * other_weight, where=valid, out=np.zeros(256)
    )
    return int(variance.argmax())


def detect_lines(image: Image.Image) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Return a grayscale page and crop boxes in top-to-bottom order."""
    gray = image.convert("L")
    preview = gray.copy()
    preview.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    pixels = np.asarray(preview)
    if int(pixels.max()) - int(pixels.min()) < 12:
        return gray, []

    threshold = _otsu_threshold(pixels)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    dark_background = np.median(border) <= threshold
    if dark_background:
        gray = ImageOps.invert(gray)
    ink = pixels > threshold if dark_background else pixels <= threshold

    row_counts = ink.sum(axis=1)
    active = row_counts >= max(1, ceil(row_counts.max() * 0.05))
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    runs = list(zip(edges[::2], edges[1::2], strict=True))
    if not runs:
        return gray, []

    # Small gaps above a line often contain Vietnamese diacritics.
    body_height = np.percentile(edges[1::2] - edges[::2], 75)
    runs_merged: list[tuple[int, int]] = []
    for start, end in runs:
        if runs_merged and start - runs_merged[-1][1] <= 0.4 * body_height:
            runs_merged[-1] = (runs_merged[-1][0], end)
        else:
            runs_merged.append((start, end))

    scale_x, scale_y = image.width / preview.width, image.height / preview.height
    boxes = []
    for top, bottom in runs_merged:
        height = bottom - top
        columns = np.flatnonzero(ink[top:bottom].any(axis=0))
        if height < max(2, 0.25 * body_height) or columns.size < 2:
            continue
        pad_x, pad_y = max(1, round(0.2 * height)), max(1, round(0.12 * height))
        boxes.append((
            max(0, floor((columns[0] - pad_x) * scale_x)),
            max(0, floor((top - pad_y) * scale_y)),
            min(image.width, ceil((columns[-1] + 1 + pad_x) * scale_x)),
            min(image.height, ceil((bottom + pad_y) * scale_y)),
        ))
    return gray, boxes


class ProjectionDetector:
    def detect(self, page: Image.Image) -> list[LineCrop]:
        gray, boxes = detect_lines(page)
        return [
            LineCrop(((left, top), (right, top), (right, bottom), (left, bottom)),
                     gray.crop((left, top, right, bottom)))
            for left, top, right, bottom in boxes
        ]


def _sort_in_reading_order(lines: list[LineCrop]) -> list[LineCrop]:
    def position(line):
        y = [point[1] for point in line.polygon]
        return sum(y) / 4, max(y) - min(y)

    ordered = []
    row = []
    row_mid, row_height = 0.0, 0.0
    for line in sorted(lines, key=lambda line: position(line)[0]):
        mid, height = position(line)
        if not row or mid - row_mid > 0.4 * min(height, row_height):
            ordered.extend(sorted(row, key=lambda line: min(point[0] for point in line.polygon)))
            row = []
            row_mid, row_height = mid, height
        row.append(line)
    ordered.extend(sorted(row, key=lambda line: min(point[0] for point in line.polygon)))
    return ordered


class PaddleTextDetector:
    """Pretrained PP-OCRv6 text detector using the Hugging Face PyTorch weights."""

    def __init__(self, device: torch.device, model_path: str | None = None):
        import cv2
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.cv2 = cv2
        self.device = device
        source = model_path if model_path else PADDLE_MODEL
        options = {"revision": PADDLE_REVISION} if model_path is None else {"local_files_only": True}
        self.processor = AutoImageProcessor.from_pretrained(source, **options)
        self.model = AutoModelForObjectDetection.from_pretrained(source, **options).to(device).eval()

    def _crop(self, gray: np.ndarray, box, score: float) -> LineCrop | None:
        points = np.asarray(box, dtype=np.float32)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            return None
        points[:, 0] = points[:, 0].clip(0, gray.shape[1] - 1)
        points[:, 1] = points[:, 1].clip(0, gray.shape[0] - 1)
        # Normalize the four vertices to top-left, top-right, bottom-right, bottom-left.
        left, right = np.split(points[np.argsort(points[:, 0])], 2)
        top_left, bottom_left = left[np.argsort(left[:, 1])]
        top_right, bottom_right = right[np.argsort(right[:, 1])]
        quad = np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)
        if self.cv2.contourArea(quad) < 4:
            return None
        width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
        height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
        w, h = max(2, ceil(width)), max(2, ceil(height))
        destination = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        transform = self.cv2.getPerspectiveTransform(quad, destination)
        pixels = self.cv2.warpPerspective(gray, transform, (w, h), borderMode=self.cv2.BORDER_REPLICATE)
        polygon = tuple((int(round(x)), int(round(y))) for x, y in quad)
        return LineCrop(polygon, Image.fromarray(pixels), score)

    @torch.inference_mode()
    def detect(self, page: Image.Image) -> list[LineCrop]:
        inputs = self.processor(images=page, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=inputs["target_sizes"], threshold=0.2, box_threshold=0.45,
            max_candidates=3000, unclip_ratio=1.4,
        )[0]
        gray = np.asarray(page.convert("L"))
        lines = []
        for box, score in zip(results["boxes"].tolist(), results["scores"].tolist(), strict=True):
            line = self._crop(gray, box, score)
            if line is not None:
                lines.append(line)
        return _sort_in_reading_order(lines)
