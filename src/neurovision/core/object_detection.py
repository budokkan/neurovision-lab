"""Pré-processamento, inferência e exportação de detecções reais."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from io import BytesIO, StringIO
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from neurovision.core.bounding_boxes import BoundingBox, clip_box


@dataclass(frozen=True)
class DetectedObject:
    detection_id: int
    category_id: int
    label: str
    score: float
    box: BoundingBox


@dataclass(frozen=True)
class DetectionResult:
    detections: tuple[DetectedObject, ...]
    image_width: int
    image_height: int
    preprocess_seconds: float
    inference_seconds: float
    postprocess_seconds: float
    model_name: str
    weights_name: str


def preprocess_detection_image(image_rgb: np.ndarray, transform: Any) -> Any:
    """Aplica `weights.transforms()` e preserva o tensor RGB float em [0, 1].

    O detector faz resize, normalização e ajuste inverso das caixas internamente.
    Esta função não reutiliza o pipeline de classificação.
    """
    import torch

    image = np.asarray(image_rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A entrada precisa ser uma matriz RGB uint8 H×W×3.")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("A imagem deve ter largura e altura positivas.")
    tensor = transform(Image.fromarray(np.ascontiguousarray(image), mode="RGB"))
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError("weights.transforms() não retornou um tensor C×H×W.")
    if tensor.shape[0] != 3 or not tensor.is_floating_point():
        raise ValueError("O detector espera tensor float RGB em C×H×W.")
    if tensor.device.type != "cpu" or not torch.isfinite(tensor).all():
        raise ValueError("O tensor deve ser finito e estar em CPU.")
    if tensor.numel() and (tensor.min().item() < 0 or tensor.max().item() > 1):
        raise ValueError("O transform oficial deve manter os pixels em [0, 1].")
    return tensor.contiguous()


def _valid_label(labels: Sequence[str], category_id: int) -> str | None:
    if not 0 <= category_id < len(labels):
        raise ValueError(f"Índice de categoria fora dos metadados: {category_id}.")
    label = str(labels[category_id])
    if label in {"__background__", "N/A"}:
        return None
    return label


def decode_model_output(
    output: Mapping[str, Any],
    labels: Sequence[str],
    image_width: int,
    image_height: int,
) -> tuple[DetectedObject, ...]:
    """Valida boxes/labels/scores, corta limites e descarta caixas inválidas."""
    required = {"boxes", "labels", "scores"}
    if not required.issubset(output):
        raise ValueError("A saída do modelo deve conter boxes, labels e scores.")
    boxes, categories, scores = (
        output[key].detach().cpu() for key in ("boxes", "labels", "scores")
    )
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or categories.ndim != 1
        or scores.ndim != 1
    ):
        raise ValueError("Formas inválidas em boxes, labels ou scores.")
    if not (len(boxes) == len(categories) == len(scores)):
        raise ValueError("boxes, labels e scores devem ter o mesmo comprimento.")
    detections: list[DetectedObject] = []
    for raw_box, raw_category, raw_score in zip(boxes, categories, scores, strict=True):
        values = tuple(float(value) for value in raw_box.tolist())
        score = float(raw_score.item())
        category_id = int(raw_category.item())
        if not all(math.isfinite(value) for value in values):
            raise ValueError("O modelo retornou coordenadas não finitas.")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("O modelo retornou pontuação fora do intervalo [0, 1].")
        label = _valid_label(labels, category_id)
        if label is None:
            continue
        try:
            unclipped = BoundingBox(*values)
        except ValueError:
            continue
        box = clip_box(unclipped, image_width, image_height)
        if box is not None:
            detections.append(
                DetectedObject(len(detections) + 1, category_id, label, score, box)
            )
    detections.sort(key=lambda item: item.score, reverse=True)
    return tuple(
        DetectedObject(index, item.category_id, item.label, item.score, item.box)
        for index, item in enumerate(detections, start=1)
    )


def detect_objects(
    image_rgb: np.ndarray,
    *,
    model: Any,
    transform: Any,
    labels: Sequence[str],
    model_name: str,
    weights_name: str,
) -> DetectionResult:
    """Executa modelo real em eval/inference_mode; sem confiança mínima aplicada."""
    import torch

    prep_start = perf_counter()
    tensor = preprocess_detection_image(image_rgb, transform)
    preprocess_seconds = perf_counter() - prep_start
    model.eval()
    inference_start = perf_counter()
    with torch.inference_mode():
        outputs = model([tensor])
    inference_seconds = perf_counter() - inference_start
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
        raise ValueError("O detector deve retornar exatamente uma saída por imagem.")
    post_start = perf_counter()
    detections = decode_model_output(
        outputs[0], labels, int(image_rgb.shape[1]), int(image_rgb.shape[0])
    )
    postprocess_seconds = perf_counter() - post_start
    return DetectionResult(
        detections,
        int(image_rgb.shape[1]),
        int(image_rgb.shape[0]),
        preprocess_seconds,
        inference_seconds,
        postprocess_seconds,
        model_name,
        weights_name,
    )


def filter_detections(
    detections: Sequence[DetectedObject],
    *,
    confidence_threshold: float,
    selected_classes: set[str] | None = None,
    max_detections: int = 50,
) -> tuple[DetectedObject, ...]:
    """Filtros apenas de visualização: reutilizam resultados já inferidos."""
    if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("O limiar de confiança deve estar entre 0 e 1.")
    if max_detections < 1:
        raise ValueError("A quantidade máxima deve ser positiva.")
    selected = [
        item
        for item in detections
        if item.score >= confidence_threshold
        and (selected_classes is None or item.label in selected_classes)
    ]
    return tuple(
        sorted(selected, key=lambda item: item.score, reverse=True)[:max_detections]
    )


def summarize_detections(detections: Sequence[DetectedObject]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for detection in detections:
        counts[detection.label] = counts.get(detection.label, 0) + 1
    most_common = (
        max(counts, key=lambda label: (counts[label], label)) if counts else None
    )
    return {"total": len(detections), "by_class": counts, "most_frequent": most_common}


def sync_detection_result_state(
    state: MutableMapping[str, Any], fingerprint: str | None
) -> None:
    """Remove result and timing metadata when the selected image changes or clears."""
    previous = state.get("detection_current_fingerprint")
    if fingerprint is None or previous != fingerprint:
        for key in (
            "detection_result",
            "detection_result_fingerprint",
            "detection_model_load_seconds",
            "detection_weights_fetch_seconds",
            "detection_weights_cache_hit",
        ):
            state.pop(key, None)
    state["detection_current_fingerprint"] = fingerprint


def _class_color(label: str) -> tuple[int, int, int]:
    digest = blake2b(label.encode("utf-8"), digest_size=3).digest()
    return tuple(80 + value % 160 for value in digest)


def render_detections(
    image_rgb: np.ndarray,
    detections: Sequence[DetectedObject],
    *,
    show_labels: bool = True,
    show_scores: bool = True,
) -> Image.Image:
    """Desenha resultados em memória, preservando tamanho e proporção originais."""
    image = np.asarray(image_rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A visualização espera uma imagem RGB uint8.")
    annotated = Image.fromarray(np.ascontiguousarray(image), mode="RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    stroke = max(2, round(min(image.shape[:2]) / 400))
    for detection in detections:
        color = _class_color(detection.label)
        box = detection.box
        draw.rectangle(box.xyxy, outline=color, width=stroke)
        parts = []
        if show_labels:
            parts.append(detection.label)
        if show_scores:
            parts.append(f"{detection.score:.2f}")
        if parts:
            text = " · ".join(parts)
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            text_width, text_height = right - left, bottom - top
            x = min(max(round(box.x_min), 0), max(0, annotated.width - text_width - 8))
            y = max(0, round(box.y_min) - text_height - 8)
            draw.rounded_rectangle(
                (x, y, x + text_width + 8, y + text_height + 6),
                radius=3,
                fill=(10, 18, 32),
                outline=color,
                width=2,
            )
            draw.text((x + 4, y + 2), text, fill="white", font=font)
    return annotated


def detections_csv(detections: Sequence[DetectedObject]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        ["id", "classe", "pontuacao", "x_min", "y_min", "x_max", "y_max", "area"]
    )
    for item in detections:
        writer.writerow(
            [
                item.detection_id,
                item.label,
                f"{item.score:.8f}",
                *[f"{v:.4f}" for v in item.box.xyxy],
                f"{item.box.area:.4f}",
            ]
        )
    return stream.getvalue().encode("utf-8-sig")


def detections_json(
    result: DetectionResult,
    detections: Sequence[DetectedObject],
    confidence_threshold: float,
) -> bytes:
    payload = {
        "model": result.model_name,
        "weights": result.weights_name,
        "image": {"width": result.image_width, "height": result.image_height},
        "confidence_threshold": confidence_threshold,
        "detections": [
            {
                "id": item.detection_id,
                "category_id": item.category_id,
                "class": item.label,
                "score": item.score,
                "box_xyxy": list(item.box.xyxy),
                "width": item.box.width,
                "height": item.box.height,
                "area": item.box.area,
                "center": list(item.box.center),
            }
            for item in detections
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode(
        "utf-8"
    )


def image_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
