"""Baixa os pesos oficiais MobileNetV3 Small para uso offline."""

from __future__ import annotations

from time import perf_counter
from urllib.parse import urlparse

from neurovision.services.classification_model import TORCH_HOME, _model_symbols


def main() -> None:
    """Usa a API de pesos Torchvision e verifica o hash disponível na URL."""
    torch, weight_enum, _factory = _model_symbols()
    TORCH_HOME.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(TORCH_HOME))
    weights = weight_enum.IMAGENET1K_V1
    filename = urlparse(weights.url).path.rsplit("/", maxsplit=1)[-1]
    path = TORCH_HOME / "checkpoints" / filename
    cached = path.is_file()
    start = perf_counter()
    state_dict = weights.get_state_dict(progress=True, check_hash=True)
    elapsed = perf_counter() - start
    del state_dict
    print(f"Pesos: {weights}")
    print(f"Origem oficial: {weights.url}")
    print(f"Arquivo: {path}")
    print(f"Tamanho: {path.stat().st_size:,} bytes")
    if cached:
        print(f"Já estava em cache; leitura/verificação: {elapsed:.2f} s")
    else:
        print(f"Download e verificação SHA-256: {elapsed:.2f} s")
    print("Cache preparado. A classificação pode funcionar offline neste ambiente.")


if __name__ == "__main__":
    main()
