"""Carregamento sob demanda do SSDLite oficial para detecção local em CPU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import streamlit as st

from neurovision.services.classification_model import TORCH_HOME

MODEL_NAME = "SSDLite320 MobileNetV3 Large"
WEIGHTS_NAME = "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1"


class DetectionModelLoadError(RuntimeError):
    """Falha ao carregar o detector ou obter os pesos oficiais."""


@dataclass(frozen=True)
class DetectionModelBundle:
    model: Any
    weights: Any
    transform: Any
    labels: tuple[str, ...]
    class_ids: tuple[int, ...]
    model_name: str
    weights_name: str
    parameters: int
    class_count: int
    metadata: dict[str, Any]
    load_seconds: float
    weights_fetch_seconds: float | None
    weights_cache_hit: bool
    weights_path: Path


def _detector_symbols() -> tuple[Any, Any, Any]:
    """Importa Torch e o construtor somente ao pedir metadados ou inferência."""
    try:
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )
    except Exception as error:
        raise DetectionModelLoadError(
            "PyTorch/TorchVision ou operadores de detecção não puderam ser "
            "carregados. Confira a instalação CPU e reinicie o ambiente."
        ) from error
    return torch, SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large


def _class_metadata(
    categories: tuple[str, ...],
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    pairs = tuple(
        (index, str(name))
        for index, name in enumerate(categories)
        if str(name) not in {"__background__", "N/A"}
    )
    if len(pairs) != 80:
        raise DetectionModelLoadError(
            "Os metadados COCO esperados têm 80 categorias reais; "
            f"obtidas {len(pairs)}."
        )
    ids, labels = zip(*pairs, strict=True)
    return tuple(ids), tuple(labels)


def get_detection_metadata() -> dict[str, Any]:
    """Devolve catálogo oficial sem criar modelo ou baixar checkpoints."""
    _torch, weight_enum, _factory = _detector_symbols()
    weights = weight_enum.COCO_V1
    categories = tuple(str(name) for name in weights.meta["categories"])
    class_ids, labels = _class_metadata(categories)
    return {
        "name": MODEL_NAME,
        "weights": WEIGHTS_NAME,
        "categories": categories,
        "class_ids": class_ids,
        "labels": labels,
        "parameters": int(weights.meta["num_params"]),
        "metadata_category_slots": len(categories),
        "class_count": len(labels),
        "file_size_mib": float(weights.meta["_file_size"]),
        "url": weights.url,
        "transforms": weights.transforms(),
        "meta": dict(weights.meta),
    }


@st.cache_resource(show_spinner=False)
def load_detection_model() -> DetectionModelBundle:
    """Baixa/verifica pesos COCO, cria detector e o mantém em CPU no cache."""
    torch, weight_enum, model_factory = _detector_symbols()
    started = perf_counter()
    try:
        TORCH_HOME.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(TORCH_HOME))
        weights = weight_enum.COCO_V1
        path = TORCH_HOME / "checkpoints" / Path(urlparse(weights.url).path).name
        cache_hit = path.is_file()
        download_started = perf_counter()
        state_dict = weights.get_state_dict(progress=True, check_hash=True)
        download_elapsed = perf_counter() - download_started
        model = model_factory(weights=None, weights_backbone=None)
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        model.to(torch.device("cpu"))
        model.eval()
        if next(model.parameters()).device.type != "cpu":
            raise RuntimeError("O detector não foi transferido para CPU.")
        categories = tuple(str(name) for name in weights.meta["categories"])
        class_ids, labels = _class_metadata(categories)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if parameters != int(weights.meta["num_params"]):
            raise RuntimeError(
                "A contagem de parâmetros diverge dos metadados oficiais."
            )
        return DetectionModelBundle(
            model=model,
            weights=weights,
            transform=weights.transforms(),
            labels=labels,
            class_ids=class_ids,
            model_name=MODEL_NAME,
            weights_name=WEIGHTS_NAME,
            parameters=parameters,
            class_count=len(labels),
            metadata=dict(weights.meta),
            load_seconds=perf_counter() - started,
            weights_fetch_seconds=None if cache_hit else download_elapsed,
            weights_cache_hit=cache_hit,
            weights_path=path,
        )
    except DetectionModelLoadError:
        raise
    except Exception as error:
        raise DetectionModelLoadError(
            "Não foi possível carregar os pesos oficiais SSDLite320 COCO_V1. "
            "Se o cache não estiver preparado, conecte-se à internet e execute "
            "`uv run python scripts/download_models.py --model detection`; depois "
            "a detecção funciona offline."
        ) from error
