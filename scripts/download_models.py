"""Prepara os pesos verificados dos módulos 03 a 06."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse
from urllib.request import urlopen

from neurovision.services.classification_model import TORCH_HOME, _model_symbols
from neurovision.services.detection_model import _detector_symbols
from neurovision.services.segmentation_model import _segmentation_symbols
from neurovision.services.super_resolution_model import (
    WEIGHTS_PATH as SUPER_RESOLUTION_PATH,
)
from neurovision.services.super_resolution_model import (
    WEIGHTS_SHA256 as SUPER_RESOLUTION_SHA256,
)
from neurovision.services.super_resolution_model import (
    WEIGHTS_SIZE as SUPER_RESOLUTION_SIZE,
)
from neurovision.services.super_resolution_model import (
    WEIGHTS_URL as SUPER_RESOLUTION_URL,
)


def _download_classification() -> None:
    torch, weight_enum, _factory = _model_symbols()
    weights = weight_enum.IMAGENET1K_V1
    _fetch_weights(torch, weights, "Classificação · MobileNetV3 Small · ImageNet-1K")


def _download_detection() -> None:
    torch, weight_enum, _factory = _detector_symbols()
    weights = weight_enum.COCO_V1
    _fetch_weights(torch, weights, "Detecção · SSDLite320 MobileNetV3 Large · COCO")


def _download_segmentation() -> None:
    torch, weight_enum, _factory = _segmentation_symbols()
    weights = weight_enum.COCO_WITH_VOC_LABELS_V1
    _fetch_weights(
        torch,
        weights,
        "Segmentação · LR-ASPP MobileNetV3 Large · COCO com rótulos VOC",
    )


def _download_super_resolution() -> None:
    """Baixa checkpoint ESPCN fixado por tamanho e SHA-256, sem executar código."""
    SUPER_RESOLUTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    cached = SUPER_RESOLUTION_PATH.is_file()
    if cached:
        data = SUPER_RESOLUTION_PATH.read_bytes()
        if (
            len(data) == SUPER_RESOLUTION_SIZE
            and hashlib.sha256(data).hexdigest() == SUPER_RESOLUTION_SHA256
        ):
            print("ESPCN x2 já estava no cache e passou pela verificação SHA-256.")
            print(f"Arquivo: {SUPER_RESOLUTION_PATH} ({len(data):,} bytes)")
            return
    temporary_name: str | None = None
    try:
        with urlopen(SUPER_RESOLUTION_URL, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                dir=SUPER_RESOLUTION_PATH.parent, delete=False
            ) as temporary:
                temporary_name = temporary.name
                digest = hashlib.sha256()
                size = 0
                while chunk := response.read(64 * 1024):
                    size += len(chunk)
                    if size > SUPER_RESOLUTION_SIZE:
                        raise ValueError("O checkpoint excede o tamanho publicado.")
                    digest.update(chunk)
                    temporary.write(chunk)
        if (
            size != SUPER_RESOLUTION_SIZE
            or digest.hexdigest() != SUPER_RESOLUTION_SHA256
        ):
            raise ValueError("Tamanho ou SHA-256 do checkpoint ESPCN não confere.")
        os.replace(temporary_name, SUPER_RESOLUTION_PATH)
    except Exception:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
        raise
    print("Modelo: ESPCN x2 · luminância")
    print(f"Origem: {SUPER_RESOLUTION_URL}")
    print(f"SHA-256: {SUPER_RESOLUTION_SHA256}")
    print(f"Arquivo: {SUPER_RESOLUTION_PATH}")
    print(f"Tamanho: {SUPER_RESOLUTION_SIZE:,} bytes")
    print(f"Download e verificação: {perf_counter() - started:.2f} s")
    print("Cache preparado para execução offline.")


def _fetch_weights(torch: object, weights: object, description: str) -> None:
    TORCH_HOME.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(TORCH_HOME))  # type: ignore[attr-defined]
    filename = urlparse(weights.url).path.rsplit("/", maxsplit=1)[-1]  # type: ignore[attr-defined]
    path = TORCH_HOME / "checkpoints" / filename
    cached = path.is_file()
    start = perf_counter()
    state_dict = weights.get_state_dict(progress=True, check_hash=True)
    elapsed = perf_counter() - start
    del state_dict
    print(f"Modelo: {description}")
    print(f"Enum oficial: {weights}")
    print(f"Origem oficial: {weights.url}")
    print(f"Arquivo: {path}")
    print(f"Tamanho: {path.stat().st_size:,} bytes")
    if cached:
        print(f"Já estava em cache; leitura/verificação: {elapsed:.2f} s")
    else:
        print(f"Download e verificação SHA-256: {elapsed:.2f} s")
    print("Cache preparado para execução offline.")


def main() -> None:
    """Baixa pesos de um módulo específico ou todos os modelos do laboratório."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "all",
            "classification",
            "detection",
            "segmentation",
            "super_resolution",
        ),
        default="all",
        help="Modelos a preparar (padrão: all).",
    )
    args = parser.parse_args()
    if args.model in {"all", "classification"}:
        _download_classification()
    if args.model in {"all", "detection"}:
        _download_detection()
    if args.model in {"all", "segmentation"}:
        _download_segmentation()
    if args.model in {"all", "super_resolution"}:
        _download_super_resolution()


if __name__ == "__main__":
    main()
