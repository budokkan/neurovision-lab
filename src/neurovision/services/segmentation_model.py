"""Carregamento sob demanda do LR-ASPP oficial com pesos VOC/COCO em CPU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import streamlit as st

from neurovision.services.classification_model import TORCH_HOME

MODEL_NAME = "LR-ASPP MobileNetV3 Large"
WEIGHTS_NAME = "LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1"


class SegmentationModelLoadError(RuntimeError):
    """Falha ao importar TorchVision, baixar ou construir o segmentador."""


@dataclass(frozen=True)
class SegmentationModelBundle:
    model: Any
    weights: Any
    transform: Any
    categories: tuple[str, ...]
    model_name: str
    weights_name: str
    parameters: int
    metadata: dict[str, Any]
    load_seconds: float
    weights_fetch_seconds: float | None
    weights_cache_hit: bool
    weights_path: Path


def _segmentation_symbols() -> tuple[Any, Any, Any]:
    """Importa Torch/TorchVision apenas quando a segmentação é solicitada."""
    try:
        import torch
        from torchvision.models.segmentation import (
            LRASPP_MobileNet_V3_Large_Weights,
            lraspp_mobilenet_v3_large,
        )
    except Exception as error:
        raise SegmentationModelLoadError(
            "PyTorch/TorchVision não puderam carregar o modelo de segmentação. "
            "Confira as versões CPU instaladas e reinicie o ambiente."
        ) from error
    return torch, LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large


def get_segmentation_metadata() -> dict[str, Any]:
    """Retorna categorias e metadados oficiais sem criar modelo ou baixar pesos."""
    _torch, weights_enum, _factory = _segmentation_symbols()
    weights = weights_enum.COCO_WITH_VOC_LABELS_V1
    categories = tuple(str(name) for name in weights.meta["categories"])
    return {
        "name": MODEL_NAME,
        "weights": WEIGHTS_NAME,
        "categories": categories,
        "class_count": len(categories),
        "parameters": int(weights.meta["num_params"]),
        "file_size_mb": float(weights.meta["_file_size"]),
        "url": weights.url,
        "transforms": weights.transforms(),
        "meta": dict(weights.meta),
    }


@st.cache_resource(show_spinner=False)
def load_segmentation_model() -> SegmentationModelBundle:
    """Carrega apenas quando solicitado e mantém um cache independente em CPU."""
    torch, weights_enum, model_factory = _segmentation_symbols()
    started = perf_counter()
    try:
        TORCH_HOME.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(TORCH_HOME))
        weights = weights_enum.COCO_WITH_VOC_LABELS_V1
        path = TORCH_HOME / "checkpoints" / Path(urlparse(weights.url).path).name
        cache_hit = path.is_file()
        fetch_started = perf_counter()
        state_dict = weights.get_state_dict(progress=True, check_hash=True)
        fetch_seconds = perf_counter() - fetch_started
        model = model_factory(weights=None, weights_backbone=None)
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        model.to(torch.device("cpu"))
        model.eval()
        if next(model.parameters()).device.type != "cpu":
            raise RuntimeError("O segmentador não foi transferido para CPU.")
        categories = tuple(str(name) for name in weights.meta["categories"])
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if parameters != int(weights.meta["num_params"]):
            raise RuntimeError(
                "A contagem de parâmetros diverge dos metadados oficiais."
            )
        return SegmentationModelBundle(
            model=model,
            weights=weights,
            transform=weights.transforms(),
            categories=categories,
            model_name=MODEL_NAME,
            weights_name=WEIGHTS_NAME,
            parameters=parameters,
            metadata=dict(weights.meta),
            load_seconds=perf_counter() - started,
            weights_fetch_seconds=None if cache_hit else fetch_seconds,
            weights_cache_hit=cache_hit,
            weights_path=path,
        )
    except SegmentationModelLoadError:
        raise
    except Exception as error:
        raise SegmentationModelLoadError(
            "Não foi possível carregar os pesos oficiais LR-ASPP "
            "COCO_WITH_VOC_LABELS_V1. "
            "Prepare o cache com `uv run python scripts/download_models.py "
            "--model segmentation`; depois a segmentação funciona offline."
        ) from error
