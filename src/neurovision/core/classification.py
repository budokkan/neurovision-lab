"""Pré-processamento e pós-processamento de classificação por imagem."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreprocessingTrace:
    """Estágios visíveis do pipeline oficial de pesos Torchvision."""

    resized: Image.Image
    cropped: Image.Image
    rgb_tensor: Any
    normalized_tensor: Any
    batched_tensor: Any
    resize_size: tuple[int, ...]
    crop_size: tuple[int, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    original_size: tuple[int, int]


@dataclass(frozen=True)
class Prediction:
    """Uma classe ranqueada pelo modelo e sua probabilidade Softmax."""

    index: int
    label: str
    probability: float


@dataclass(frozen=True)
class ClassificationResult:
    """Saída real do modelo, sem a imagem submetida pelo usuário."""

    logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    predictions: tuple[Prediction, ...]
    preprocess_seconds: float
    inference_seconds: float
    postprocess_seconds: float
    input_shape: tuple[int, ...]


def prepare_image(image: Image.Image, transform: Any) -> PreprocessingTrace:
    """Expõe o pipeline de resize/crop e calcula tensor final por transforms().

    A transformação completa de inferência é sempre obtida de `weights.transforms()`.
    A sequência visível usa as operações funcionais de torchvision e os mesmos
    parâmetros do transform para que cada estágio possa ser inspecionado.
    """
    import torch
    from torchvision.transforms import functional as functional

    if not isinstance(image, Image.Image):
        raise TypeError("A entrada deve ser uma imagem Pillow.")
    if image.width < 1 or image.height < 1:
        raise ValueError("A imagem deve ter largura e altura positivas.")
    source = image.convert("RGB")
    resize_size = tuple(int(value) for value in transform.resize_size)
    crop_size = tuple(int(value) for value in transform.crop_size)
    mean = tuple(float(value) for value in transform.mean)
    std = tuple(float(value) for value in transform.std)
    if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
        raise ValueError("Metadados de normalização RGB inválidos.")

    resized = functional.resize(
        source,
        list(resize_size),
        interpolation=transform.interpolation,
        antialias=getattr(transform, "antialias", True),
    )
    cropped = functional.center_crop(resized, list(crop_size))
    byte_tensor = functional.pil_to_tensor(cropped)
    rgb_tensor = functional.convert_image_dtype(byte_tensor, dtype=torch.float32)
    normalized_tensor = functional.normalize(rgb_tensor, mean, std)
    # Esta chamada é a fonte autoritativa do tensor destinado ao modelo.
    official_tensor = transform(source)
    if not torch.allclose(normalized_tensor, official_tensor, rtol=1e-5, atol=1e-6):
        raise RuntimeError(
            "Os estágios explicativos não coincidiram com weights.transforms()."
        )
    batched = official_tensor.unsqueeze(0).contiguous()
    crop_height, crop_width = (
        crop_size[-2:] if len(crop_size) >= 2 else (crop_size[0], crop_size[0])
    )
    expected = (1, 3, crop_height, crop_width)
    if tuple(batched.shape) != expected:
        raise ValueError(
            f"Tensor inesperado: {tuple(batched.shape)}; esperado {expected}."
        )
    if batched.device.type != "cpu" or not torch.isfinite(batched).all():
        raise ValueError("O tensor de entrada deve ser finito e estar em CPU.")
    return PreprocessingTrace(
        resized=resized,
        cropped=cropped,
        rgb_tensor=rgb_tensor,
        normalized_tensor=official_tensor,
        batched_tensor=batched,
        resize_size=resize_size,
        crop_size=crop_size,
        mean=mean,
        std=std,
        original_size=(source.width, source.height),
    )


def postprocess_logits(
    logits: Any, labels: tuple[str, ...] | list[str], top_k: int = 5
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[Prediction, ...]]:
    """Aplica Softmax estável do PyTorch e devolve classes ordenadas."""
    import torch

    if not isinstance(logits, torch.Tensor):
        raise TypeError("Logits devem ser um torch.Tensor.")
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise ValueError("Logits devem ter forma 1 × número_de_classes.")
    if len(labels) != logits.shape[1]:
        raise ValueError("A quantidade de rótulos deve coincidir com os logits.")
    if not 1 <= top_k <= logits.shape[1]:
        raise ValueError("top_k deve estar entre 1 e o número de classes.")
    if not torch.isfinite(logits).all():
        raise ValueError("Logits devem conter valores finitos.")
    scores = torch.softmax(logits.detach().to(device="cpu", dtype=torch.float64), dim=1)
    values, indices = torch.topk(scores[0], k=top_k, largest=True, sorted=True)
    logits_tuple = tuple(float(value) for value in logits[0].detach().cpu())
    probability_tuple = tuple(float(value) for value in scores[0])
    predictions = tuple(
        Prediction(int(index), str(labels[int(index)]), float(value))
        for value, index in zip(values, indices, strict=True)
    )
    return logits_tuple, probability_tuple, predictions


def classify_image(
    image: Image.Image,
    *,
    model: Any,
    transform: Any,
    labels: tuple[str, ...] | list[str],
) -> ClassificationResult:
    """Executa pré-processamento, forward CPU sob inference_mode e Softmax."""
    import torch

    prep_start = perf_counter()
    trace = prepare_image(image, transform)
    preprocess_seconds = perf_counter() - prep_start
    if tuple(trace.batched_tensor.shape) != (1, 3, 224, 224):
        raise ValueError("MobileNetV3 Small espera entrada 1 × 3 × 224 × 224.")

    model.eval()
    inference_start = perf_counter()
    with torch.inference_mode():
        logits_tensor = model(trace.batched_tensor)
    inference_seconds = perf_counter() - inference_start

    post_start = perf_counter()
    logits, probabilities, predictions = postprocess_logits(logits_tensor, labels, 5)
    postprocess_seconds = perf_counter() - post_start
    return ClassificationResult(
        logits=logits,
        probabilities=probabilities,
        predictions=predictions,
        preprocess_seconds=preprocess_seconds,
        inference_seconds=inference_seconds,
        postprocess_seconds=postprocess_seconds,
        input_shape=tuple(trace.batched_tensor.shape),
    )


def image_fingerprint(image_rgb: np.ndarray) -> str:
    """Identificador do conteúdo normalizado para invalidar previsões antigas."""
    import hashlib

    array = np.asarray(image_rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("A impressão da imagem requer uma matriz RGB uint8.")
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(array)))
    return digest.hexdigest()


def sync_image_result_state(state: Any, fingerprint: str | None) -> None:
    """Descarta predição de uma imagem anterior quando a entrada é alterada."""
    if fingerprint is None:
        state.pop("classification_result", None)
        state.pop("classification_fingerprint", None)
        state.pop("classification_current_fingerprint", None)
        return
    previous = state.get("classification_current_fingerprint")
    if previous != fingerprint:
        state.pop("classification_result", None)
        state.pop("classification_fingerprint", None)
    state["classification_current_fingerprint"] = fingerprint
