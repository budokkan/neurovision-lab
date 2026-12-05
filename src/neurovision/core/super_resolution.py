"""Operações de super-resolução e demonstrações matemáticas."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

RGBImage = NDArray[np.uint8]
FACTOR = 2
MAX_OUTPUT_PIXELS = 6_000_000


@dataclass(frozen=True)
class UpscaleResult:
    image: RGBImage
    method: str
    elapsed_ms: float


@dataclass(frozen=True)
class EvaluationResult:
    reference: RGBImage
    low_resolution: RGBImage
    outputs: dict[str, RGBImage]
    metrics: dict[str, dict[str, float]]
    timings_ms: dict[str, float]


def _rgb8(image: NDArray[np.generic]) -> RGBImage:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("A imagem deve ser RGB uint8 no formato H × W × 3.")
    if not array.shape[0] or not array.shape[1]:
        raise ValueError("A imagem deve ter largura e altura positivas.")
    return array


def validate_output_size(
    image: NDArray[np.generic], factor: int = FACTOR
) -> tuple[int, int]:
    rgb = _rgb8(image)
    if factor != FACTOR:
        raise ValueError("O modelo ESPCN disponível amplia em fator 2.")
    height, width = rgb.shape[:2]
    out_width, out_height = width * factor, height * factor
    if out_width * out_height > MAX_OUTPUT_PIXELS:
        raise ValueError(
            "A saída excede o limite de 6 milhões de pixels; use uma imagem menor."
        )
    return out_width, out_height


def resize_rgb(
    image: NDArray[np.generic], method: str, factor: int = FACTOR
) -> RGBImage:
    """Amplia RGB com os kernels do OpenCV; bicúbica usa INTER_CUBIC (a=-0.75)."""
    rgb = _rgb8(image)
    width, height = validate_output_size(rgb, factor)
    interpolation = {
        "vizinho mais próximo": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicúbica": cv2.INTER_CUBIC,
    }.get(method)
    if interpolation is None:
        raise ValueError(f"Método de interpolação desconhecido: {method}.")
    return cv2.resize(rgb, (width, height), interpolation=interpolation)


def nearest_neighbor_demo() -> dict[str, object]:
    source = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    enlarged = np.repeat(np.repeat(source, 2, axis=0), 2, axis=1)
    # Alinhamento de centros de pixel: destino (0,0) mapeia à origem (0,0).
    return {
        "source": source,
        "destination_coordinate": (1, 1),
        "source_coordinate": (0, 0),
        "selected_value": int(source[0, 0]),
        "enlarged": enlarged,
    }


def bilinear_demo(a: float = 0.25, b: float = 0.75) -> dict[str, object]:
    if not 0 <= a <= 1 or not 0 <= b <= 1:
        raise ValueError("As distâncias fracionárias devem estar entre 0 e 1.")
    pixels = np.array([[10.0, 50.0], [90.0, 130.0]])
    weights = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
    values = np.array([pixels[0, 0], pixels[0, 1], pixels[1, 0], pixels[1, 1]])
    products = weights * values
    return {
        "pixels": pixels.astype(np.uint8),
        "a": a,
        "b": b,
        "weights": weights,
        "products": products,
        "value": float(products.sum()),
    }


def pixel_shuffle_demo() -> dict[str, NDArray[np.int64]]:
    """Reorganiza um tensor 1×4×2×2; não representa inferência treinada."""
    import torch
    from torch.nn.functional import pixel_shuffle

    tensor = torch.arange(16, dtype=torch.int64).reshape(1, 4, 2, 2)
    result = pixel_shuffle(tensor, upscale_factor=2)
    return {
        "input": tensor.numpy().copy(),
        "output": result.numpy().copy(),
    }


def mse_psnr(
    reference: NDArray[np.generic], estimate: NDArray[np.generic]
) -> dict[str, float]:
    ref = _rgb8(reference)
    pred = _rgb8(estimate)
    if ref.shape != pred.shape:
        raise ValueError("Referência e resultado devem ter as mesmas dimensões.")
    difference = ref.astype(np.float64) - pred.astype(np.float64)
    mse = float(np.mean(np.square(difference)))
    psnr = math.inf if mse == 0 else 10.0 * math.log10((255.0**2) / mse)
    return {"mse": mse, "psnr_db": psnr}


def controlled_experiment(
    reference: NDArray[np.generic], ai_upscale: Callable[[RGBImage], RGBImage]
) -> EvaluationResult:
    """Subamostra a referência 2× com INTER_AREA e compara todos os métodos."""
    rgb = _rgb8(reference)
    height, width = rgb.shape[:2]
    width -= width % FACTOR
    height -= height % FACTOR
    if width < FACTOR or height < FACTOR:
        raise ValueError("A referência deve ter pelo menos 2 × 2 pixels.")
    if width * height > MAX_OUTPUT_PIXELS:
        raise ValueError(
            "A referência excede o limite de 6 milhões de pixels do experimento."
        )
    cropped = rgb[:height, :width].copy()
    low = cv2.resize(cropped, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    outputs: dict[str, RGBImage] = {}
    timings_ms: dict[str, float] = {}
    methods = (
        ("Vizinho mais próximo", lambda: resize_rgb(low, "vizinho mais próximo")),
        ("Bilinear", lambda: resize_rgb(low, "bilinear")),
        ("Bicúbica", lambda: resize_rgb(low, "bicúbica")),
        ("ESPCN", lambda: _rgb8(ai_upscale(low))),
    )
    for name, operation in methods:
        started = perf_counter()
        outputs[name] = operation()
        timings_ms[name] = (perf_counter() - started) * 1000
    metrics = {name: mse_psnr(cropped, image) for name, image in outputs.items()}
    return EvaluationResult(cropped, low, outputs, metrics, timings_ms)


def image_fingerprint(image: NDArray[np.generic]) -> str:
    rgb = _rgb8(image)
    digest = hashlib.sha256()
    digest.update(str(rgb.shape).encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()
