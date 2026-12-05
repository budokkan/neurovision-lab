"""Composição alfa e efeitos locais guiados por máscaras semânticas."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageFilter

from neurovision.core.segmentation import validate_alpha


def _validate_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("A imagem deve ser RGB uint8 H×W×3.")
    return np.ascontiguousarray(array)


def alpha_composite_rgb(
    foreground: np.ndarray, background: np.ndarray, alpha: np.ndarray | float
) -> np.ndarray:
    """Calcula alfa×frente+(1−alfa)×fundo em RGB codificado e arredonda com rint."""
    front = _validate_rgb(foreground)
    back = _validate_rgb(background)
    if front.shape != back.shape:
        raise ValueError("Frente e fundo devem ter as mesmas dimensões.")
    opacity = np.asarray(alpha, dtype=np.float32)
    if opacity.ndim == 2:
        opacity = opacity[..., np.newaxis]
    if (
        opacity.ndim > 3
        or (opacity.ndim == 3 and opacity.shape[2] != 1)
        or not np.isfinite(opacity).all()
    ):
        raise ValueError("Alfa precisa ser finito e escalar, H×W ou H×W×1.")
    if opacity.ndim and opacity.shape[:2] != front.shape[:2]:
        raise ValueError("A máscara alfa deve corresponder à resolução da imagem.")
    if np.any((opacity < 0) | (opacity > 1)):
        raise ValueError("Valores alfa devem estar no intervalo [0, 1].")
    result = opacity * front.astype(np.float32) + (1 - opacity) * back.astype(
        np.float32
    )
    return np.rint(result).clip(0, 255).astype(np.uint8)


def mask_alpha(mask: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """Combina máscara binária (0/255) e opacidade constante entre zero e um."""
    value = validate_alpha(opacity)
    binary = np.asarray(mask)
    if binary.ndim != 2 or not np.isin(binary, (0, 1, 255)).all():
        raise ValueError("A máscara alfa precisa ser bidimensional.")
    return (binary.astype(np.float32) / 255.0 * value).clip(0, 1)


def semantic_overlay(
    image_rgb: np.ndarray,
    mask_rgb: np.ndarray,
    selected_mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Sobrepõe só as regiões selecionadas sem alterar pixels fora da máscara."""
    image = _validate_rgb(image_rgb)
    colors = _validate_rgb(mask_rgb)
    selected = np.asarray(selected_mask)
    if colors.shape != image.shape or selected.shape != image.shape[:2]:
        raise ValueError(
            "Imagem, máscara colorida e seleção devem ter mesma resolução."
        )
    return alpha_composite_rgb(image, colors, mask_alpha(selected, opacity))


def rgba_foreground(image_rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Cria imagem RGBA com as classes selecionadas opacas e o restante transparente."""
    rgb = _validate_rgb(image_rgb)
    alpha = np.asarray(mask)
    if alpha.shape != rgb.shape[:2]:
        raise ValueError("A máscara deve ter as dimensões da imagem principal.")
    if not np.isin(alpha, (0, 1, 255)).all():
        raise ValueError("A máscara de foreground deve ser binária.")
    alpha_channel = np.where(alpha > 0, 255, 0).astype(np.uint8)
    rgba = np.dstack((rgb, alpha_channel))
    return Image.fromarray(rgba, mode="RGBA")


def fit_background_cover(
    background_rgb: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """Ajusta o fundo em cover mantendo aspecto e recortando o centro."""
    background = _validate_rgb(background_rgb)
    width, height = target_size
    if width < 1 or height < 1:
        raise ValueError("As dimensões do resultado devem ser positivas.")
    image = Image.fromarray(background, mode="RGB")
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (
            max(width, round(image.width * scale)),
            max(height, round(image.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return np.asarray(resized.crop((left, top, left + width, top + height))).copy()


def solid_background(color: str, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("As dimensões do fundo devem ser positivas.")
    return np.asarray(Image.new("RGB", (width, height), color=color), dtype=np.uint8)


def gradient_background(
    first_color: Sequence[int], second_color: Sequence[int], size: tuple[int, int]
) -> np.ndarray:
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("As dimensões do fundo devem ser positivas.")
    first = np.asarray(first_color, dtype=np.float32)
    second = np.asarray(second_color, dtype=np.float32)
    if (
        first.shape != (3,)
        or second.shape != (3,)
        or not (np.isfinite(first).all() and np.isfinite(second).all())
    ):
        raise ValueError("As cores devem conter três valores RGB finitos.")
    if np.any((first < 0) | (first > 255)) or np.any((second < 0) | (second > 255)):
        raise ValueError("Os canais RGB devem estar entre zero e 255.")
    positions = np.linspace(0, 1, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
    rows = first + (second - first) * positions
    return np.rint(np.broadcast_to(rows, (height, width, 3))).astype(np.uint8)


def replace_background(
    image_rgb: np.ndarray,
    background_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    feather_radius: float = 0,
) -> np.ndarray:
    """Compõe o foreground semântico sobre novo fundo; feather é pós-processamento."""
    front = _validate_rgb(image_rgb)
    back = _validate_rgb(background_rgb)
    binary = np.asarray(mask)
    if (
        back.shape != front.shape
        or binary.shape != front.shape[:2]
        or not np.isin(binary, (0, 1, 255)).all()
    ):
        raise ValueError("Fundo e máscara devem ter a resolução da imagem principal.")
    if feather_radius < 0 or not np.isfinite(feather_radius):
        raise ValueError("O raio de suavização deve ser finito e não negativo.")
    alpha = Image.fromarray(np.where(binary > 0, 255, 0).astype(np.uint8), mode="L")
    if feather_radius:
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=feather_radius))
    return alpha_composite_rgb(front, back, np.asarray(alpha, dtype=np.float32) / 255)


def selective_background_blur(
    image_rgb: np.ndarray, foreground_mask: np.ndarray, radius: float
) -> np.ndarray:
    """Mantém classes selecionadas nítidas e desfoca o restante da imagem."""
    image = _validate_rgb(image_rgb)
    if radius < 0 or not np.isfinite(radius):
        raise ValueError("O raio de desfoque deve ser finito e não negativo.")
    blurred = np.asarray(
        Image.fromarray(image, mode="RGB").filter(ImageFilter.GaussianBlur(radius)),
        dtype=np.uint8,
    )
    return replace_background(image, blurred, foreground_mask)


def checkerboard(size: tuple[int, int], cell_size: int = 16) -> np.ndarray:
    """Cria fundo quadriculado local para visualizar transparência."""
    width, height = size
    if width < 1 or height < 1 or cell_size < 1:
        raise ValueError("Dimensões e tamanho da célula devem ser positivos.")
    y, x = np.indices((height, width))
    values = ((x // cell_size + y // cell_size) % 2).astype(bool)
    return np.where(values[..., None], 204, 242).astype(np.uint8).repeat(3, axis=2)


def preview_rgba_on_checkerboard(foreground: Image.Image) -> Image.Image:
    if foreground.mode != "RGBA":
        raise ValueError("A prévia precisa receber uma imagem RGBA.")
    rgba = np.asarray(foreground)
    checker = checkerboard((foreground.width, foreground.height))
    preview = alpha_composite_rgb(rgba[..., :3], checker, rgba[..., 3] / 255)
    return Image.fromarray(preview, mode="RGB")
