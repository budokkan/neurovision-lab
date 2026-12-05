"""Operações puras e validação para segmentação semântica."""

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
from PIL import Image


@dataclass(frozen=True)
class SegmentationResult:
    """Máscara categórica original e dimensões/timings da inferência real."""

    mask: np.ndarray
    image_width: int
    image_height: int
    output_width: int
    output_height: int
    preprocess_seconds: float
    inference_seconds: float
    postprocess_seconds: float
    model_name: str
    weights_name: str


@dataclass(frozen=True)
class SegmentationMetrics:
    """Métricas binárias para uma comparação explicitamente fornecida."""

    true_positive: int
    false_positive: int
    false_negative: int
    intersection: int
    union: int
    iou: float
    dice: float


def prepare_segmentation_tensor(
    image_rgb: np.ndarray, transform: Any, *, max_side: int = 1600
) -> Any:
    """Usa o transform oficial e limita depois o maior lado para poupar memória."""
    import torch
    from torch.nn import functional as F

    image = np.asarray(image_rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A entrada precisa ser RGB uint8 no formato H×W×3.")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("A imagem deve ter largura e altura positivas.")
    if max_side < 1:
        raise ValueError("O limite do maior lado deve ser positivo.")
    tensor = transform(Image.fromarray(np.ascontiguousarray(image), mode="RGB"))
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError("weights.transforms() deve retornar tensor C×H×W.")
    if tensor.shape[0] != 3 or not tensor.is_floating_point():
        raise ValueError("O segmentador espera tensor float RGB C×H×W.")
    if tensor.device.type != "cpu" or not torch.isfinite(tensor).all():
        raise ValueError("O tensor de entrada deve ser finito e estar em CPU.")
    height, width = tensor.shape[-2:]
    longest = max(height, width)
    if longest > max_side:
        scale = max_side / longest
        new_size = (max(1, round(height * scale)), max(1, round(width * scale)))
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=new_size, mode="bilinear", align_corners=False
        ).squeeze(0)
    return tensor.contiguous()


def decode_segmentation_output(
    output: Mapping[str, Any],
    *,
    image_width: int,
    image_height: int,
    class_count: int,
) -> tuple[np.ndarray, int, int]:
    """Seleciona a classe por argmax e amplia IDs discretos com nearest-neighbor."""
    import torch

    logits = output.get("out")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        raise ValueError("A saída principal do modelo deve ser logits N×C×H×W.")
    if logits.shape[0] != 1 or logits.shape[1] != class_count:
        raise ValueError("O lote ou a quantidade de classes retornados é inválido.")
    if logits.shape[2] < 1 or logits.shape[3] < 1 or not torch.isfinite(logits).all():
        raise ValueError("Os logits contêm dimensões inválidas ou valores não finitos.")
    if image_width < 1 or image_height < 1:
        raise ValueError("As dimensões originais devem ser positivas.")
    output_height, output_width = int(logits.shape[-2]), int(logits.shape[-1])
    categorical = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
    if categorical.shape != (image_height, image_width):
        categorical = np.asarray(
            Image.fromarray(categorical, mode="L").resize(
                (image_width, image_height), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        ).copy()
    return categorical, output_width, output_height


def segment_image(
    image_rgb: np.ndarray,
    *,
    model: Any,
    transform: Any,
    categories: Sequence[str],
    model_name: str,
    weights_name: str,
    max_side: int = 1600,
) -> SegmentationResult:
    """Executa inferência real em CPU e devolve IDs categóricos por pixel."""
    import torch

    prep_start = perf_counter()
    tensor = prepare_segmentation_tensor(image_rgb, transform, max_side=max_side)
    preprocess_seconds = perf_counter() - prep_start
    model.eval()
    inference_start = perf_counter()
    with torch.inference_mode():
        output = model(tensor.unsqueeze(0))
    inference_seconds = perf_counter() - inference_start
    if not isinstance(output, Mapping):
        raise ValueError("O segmentador deve retornar um mapeamento com logits out.")
    post_start = perf_counter()
    mask, output_width, output_height = decode_segmentation_output(
        output,
        image_width=int(image_rgb.shape[1]),
        image_height=int(image_rgb.shape[0]),
        class_count=len(categories),
    )
    if mask.size and (int(mask.min()) < 0 or int(mask.max()) >= len(categories)):
        raise ValueError("A máscara contém IDs fora da lista oficial de categorias.")
    postprocess_seconds = perf_counter() - post_start
    return SegmentationResult(
        mask=mask,
        image_width=int(image_rgb.shape[1]),
        image_height=int(image_rgb.shape[0]),
        output_width=output_width,
        output_height=output_height,
        preprocess_seconds=preprocess_seconds,
        inference_seconds=inference_seconds,
        postprocess_seconds=postprocess_seconds,
        model_name=model_name,
        weights_name=weights_name,
    )


def semantic_statistics(mask: np.ndarray, categories: Sequence[str]) -> dict[str, Any]:
    """Conta pixels categóricos; não interpreta regiões como instâncias."""
    categorical = np.asarray(mask)
    if (
        categorical.ndim != 2
        or categorical.size == 0
        or not np.issubdtype(categorical.dtype, np.integer)
    ):
        raise ValueError("A máscara deve ser uma matriz categórica 2D não vazia.")
    unique_ids, pixel_counts = np.unique(categorical, return_counts=True)
    if int(unique_ids.min()) < 0 or int(unique_ids.max()) >= len(categories):
        raise ValueError("A máscara contém IDs ausentes nos metadados oficiais.")
    counts = {
        int(class_id): int(count)
        for class_id, count in zip(unique_ids, pixel_counts, strict=True)
    }
    total = int(categorical.size)
    per_class = [
        {
            "class_id": class_id,
            "class": str(categories[class_id]),
            "pixels": count,
            "percentage": count / total * 100,
        }
        for class_id, count in sorted(counts.items())
    ]
    predominant_id = max(counts, key=lambda class_id: (counts[class_id], -class_id))
    return {
        "total_pixels": total,
        "width": int(categorical.shape[1]),
        "height": int(categorical.shape[0]),
        "class_count": len(counts),
        "background_pixels": counts.get(0, 0),
        "background_percentage": counts.get(0, 0) / total * 100,
        "predominant_class_id": predominant_id,
        "predominant_class": str(categories[predominant_id]),
        "by_class": per_class,
    }


def class_color(class_id: int) -> tuple[int, int, int]:
    """Deterministic display color keyed by official category ID."""
    if class_id < 0:
        raise ValueError("O ID de classe não pode ser negativo.")
    digest = blake2b(f"neurovision-seg-{class_id}".encode(), digest_size=3).digest()
    if class_id == 0:
        return (36, 42, 54)
    return tuple(64 + channel % 176 for channel in digest)


def colorize_mask(mask: np.ndarray, categories: Sequence[str]) -> Image.Image:
    """Converte IDs categóricos em imagem RGB usando paleta estável por classe."""
    categorical = np.asarray(mask)
    semantic_statistics(categorical, categories)
    palette = np.asarray(
        [class_color(class_id) for class_id in range(len(categories))], dtype=np.uint8
    )
    return Image.fromarray(palette[categorical.astype(np.intp)], mode="RGB")


def binary_class_mask(
    mask: np.ndarray, selected_class_ids: set[int], *, invert: bool = False
) -> np.ndarray:
    """Gera máscara binária uint8 com 0/255 para classes selecionadas."""
    categorical = np.asarray(mask)
    if categorical.ndim != 2 or not np.issubdtype(categorical.dtype, np.integer):
        raise ValueError("A máscara categórica precisa ser uma matriz inteira 2D.")
    if any(class_id < 0 for class_id in selected_class_ids):
        raise ValueError("IDs de classes não podem ser negativos.")
    binary = np.isin(categorical, tuple(selected_class_ids))
    if invert:
        binary = ~binary
    return binary.astype(np.uint8) * 255


def softmax_class_axis(logits: np.ndarray) -> np.ndarray:
    """Softmax estável ao longo do eixo C para logits C×H×W."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim < 1 or not np.isfinite(values).all():
        raise ValueError("Logits devem ser finitos e possuir eixo de classes.")
    shifted = values - np.max(values, axis=0, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=0, keepdims=True)


def compare_binary_masks(
    reference: np.ndarray, prediction: np.ndarray
) -> SegmentationMetrics:
    """Mede IoU/Dice binários; dois conjuntos vazios são tratados como perfeitos."""
    expected = np.asarray(reference, dtype=bool)
    predicted = np.asarray(prediction, dtype=bool)
    if expected.shape != predicted.shape or expected.ndim != 2:
        raise ValueError(
            "As máscaras de referência e previsão devem ter mesma forma 2D."
        )
    tp = int(np.count_nonzero(expected & predicted))
    fp = int(np.count_nonzero(~expected & predicted))
    fn = int(np.count_nonzero(expected & ~predicted))
    union = tp + fp + fn
    if union == 0:
        iou = dice = 1.0
    else:
        iou = tp / union
        dice = 2 * tp / (2 * tp + fp + fn)
    return SegmentationMetrics(tp, fp, fn, tp, union, iou, dice)


def segmentation_fingerprint(image_rgb: np.ndarray) -> str:
    """Fingerprint local para invalidar inferência ao trocar a imagem."""
    image = np.ascontiguousarray(image_rgb)
    digest = blake2b(digest_size=20)
    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def sync_segmentation_result_state(
    state: MutableMapping[str, Any], fingerprint: str | None
) -> None:
    previous = state.get("segmentation_current_fingerprint")
    if fingerprint is None or previous != fingerprint:
        for key in (
            "segmentation_result",
            "segmentation_result_fingerprint",
            "segmentation_model_load_seconds",
            "segmentation_weights_fetch_seconds",
            "segmentation_weights_cache_hit",
        ):
            state.pop(key, None)
    state["segmentation_current_fingerprint"] = fingerprint


def statistics_csv(stats: Mapping[str, Any]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["id_classe", "classe", "pixels", "percentual"])
    for row in stats["by_class"]:
        writer.writerow(
            [row["class_id"], row["class"], row["pixels"], f"{row['percentage']:.6f}"]
        )
    return stream.getvalue().encode("utf-8-sig")


def segmentation_json(
    result: SegmentationResult,
    stats: Mapping[str, Any],
    selected_class_ids: set[int],
) -> bytes:
    payload = {
        "model": result.model_name,
        "weights": result.weights_name,
        "image": {"width": result.image_width, "height": result.image_height},
        "mask": {
            "width": int(result.mask.shape[1]),
            "height": int(result.mask.shape[0]),
        },
        "selected_class_ids": sorted(selected_class_ids),
        "statistics": stats,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode(
        "utf-8"
    )


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def validate_alpha(alpha: float) -> float:
    value = float(alpha)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Alfa deve estar no intervalo [0, 1].")
    return value
