"""Prepara os pesos oficiais de classificação, detecção e segmentação."""

from __future__ import annotations

import argparse
from time import perf_counter
from urllib.parse import urlparse

from neurovision.services.classification_model import TORCH_HOME, _model_symbols
from neurovision.services.detection_model import _detector_symbols
from neurovision.services.segmentation_model import _segmentation_symbols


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
        choices=("all", "classification", "detection", "segmentation"),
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


if __name__ == "__main__":
    main()
