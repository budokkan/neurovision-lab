"""Carregamento sob demanda de pesos oficiais MobileNetV3 em CPU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import streamlit as st

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TORCH_HOME = REPOSITORY_ROOT / ".cache" / "torch"
MODEL_NAME = "MobileNetV3 Small"
WEIGHTS_NAME = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"


class ModelLoadError(RuntimeError):
    """Falha ao importar Torch/Torchvision ou obter o modelo/pesos oficiais."""


@dataclass(frozen=True)
class ModelBundle:
    """Modelo e metadados da versão de pesos carregada."""

    model: Any
    weights: Any
    transform: Any
    labels: tuple[str, ...]
    model_name: str
    weights_name: str
    parameters: int
    classes: int
    load_seconds: float
    weights_fetch_seconds: float | None
    weights_cache_hit: bool
    weights_path: Path
    metadata: dict[str, Any]


def _model_symbols() -> tuple[Any, Any, Any]:
    """Importa bibliotecas ML só quando o serviço é chamado."""
    try:
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    except Exception as error:
        raise ModelLoadError(
            "PyTorch/Torchvision não puderam ser carregados. Confira as versões "
            "CPU instaladas e reinicie o ambiente virtual."
        ) from error
    return torch, MobileNet_V3_Small_Weights, mobilenet_v3_small


@st.cache_resource(show_spinner=False)
def load_classifier_model() -> ModelBundle:
    """Baixa/carrega pesos oficiais uma vez por processo e prepara modelo CPU.

    Os pesos são baixados pelo enum oficial Torchvision, com verificação do
    prefixo SHA-256 da URL e ficam em .cache/torch/checkpoints no repositório,
    diretório ignorado pelo Git.
    """
    torch, weight_enum, model_factory = _model_symbols()
    started = perf_counter()
    try:
        TORCH_HOME.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(TORCH_HOME))
        device = torch.device("cpu")
        weights = weight_enum.IMAGENET1K_V1
        filename = Path(urlparse(weights.url).path).name
        weights_path = TORCH_HOME / "checkpoints" / filename
        cache_hit = weights_path.is_file()
        fetch_started = perf_counter()
        state_dict = weights.get_state_dict(progress=True, check_hash=True)
        fetch_elapsed = perf_counter() - fetch_started

        model = model_factory(weights=None)
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        if next(model.parameters()).device.type != "cpu":
            raise RuntimeError("O modelo não foi transferido para CPU.")
        categories = tuple(str(label) for label in weights.meta["categories"])
        if len(categories) != 1000:
            raise RuntimeError(f"Esperadas 1000 classes; recebidas {len(categories)}.")
        parameters = sum(parameter.numel() for parameter in model.parameters())
        return ModelBundle(
            model=model,
            weights=weights,
            transform=weights.transforms(),
            labels=categories,
            model_name=MODEL_NAME,
            weights_name=WEIGHTS_NAME,
            parameters=parameters,
            classes=len(categories),
            load_seconds=perf_counter() - started,
            weights_fetch_seconds=None if cache_hit else fetch_elapsed,
            weights_cache_hit=cache_hit,
            weights_path=weights_path,
            metadata=dict(weights.meta),
        )
    except ModelLoadError:
        raise
    except Exception as error:
        raise ModelLoadError(
            "Não foi possível carregar os pesos oficiais MobileNetV3 Small. "
            "Verifique a conexão no primeiro uso ou prepare o cache com "
            "`uv run python scripts/download_models.py`."
        ) from error


def get_model_metadata() -> dict[str, Any]:
    """Lê metadados publicados sem inicializar ou baixar o modelo."""
    _torch, weight_enum, _factory = _model_symbols()
    weights = weight_enum.IMAGENET1K_V1
    return {
        "name": MODEL_NAME,
        "weights": WEIGHTS_NAME,
        "categories": tuple(weights.meta["categories"]),
        "parameters": int(weights.meta["num_params"]),
        "classes": len(weights.meta["categories"]),
        "file_size_mib": float(weights.meta["_file_size"]),
        "url": weights.url,
        "transforms": weights.transforms(),
        "meta": dict(weights.meta),
    }
