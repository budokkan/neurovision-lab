"""Operações determinísticas para representar e analisar imagens RGB."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

RGBImage = NDArray[np.uint8]
GrayImage = NDArray[np.uint8]


@dataclass(frozen=True)
class ImageInfo:
    """Metadados da matriz RGB em memória."""

    width: int
    height: int
    resolution: str
    pixel_count: int
    channels: int
    dtype: str
    value_range: tuple[int, int]
    raw_bytes: int


@dataclass(frozen=True)
class ChannelStatistics:
    """Estatísticas e frequências de um canal de intensidade."""

    histogram: NDArray[np.int64]
    mean: float
    standard_deviation: float
    minimum: int
    maximum: int


def _require_rgb8(image: NDArray[np.generic]) -> RGBImage:
    """Valida uma matriz RGB de 8 bits sem fazer conversões implícitas."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("A imagem deve ter formato H × W × 3 (RGB).")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("A imagem deve ter largura e altura maiores que zero.")
    if array.dtype != np.uint8:
        raise TypeError("A imagem RGB deve usar valores uint8 entre 0 e 255.")
    return array


def generate_demo_images(width: int = 320, height: int = 240) -> dict[str, RGBImage]:
    """Gera quatro imagens RGB simples sem acesso à rede."""
    if width < 1 or height < 1:
        raise ValueError("Largura e altura devem ser positivas.")

    x_gradient = np.linspace(0, 255, width, dtype=np.uint8)
    y_gradient = np.linspace(0, 255, height, dtype=np.uint8)
    x_grid, y_grid = np.meshgrid(x_gradient, y_gradient)
    gradient = np.stack((x_grid, y_grid, (x_grid // 2 + y_grid // 2)), axis=-1)

    shapes = np.zeros((height, width, 3), dtype=np.uint8)
    shapes[:] = (14, 26, 42)
    yy, xx = np.ogrid[:height, :width]
    circle = (xx - width * 0.28) ** 2 + (yy - height * 0.42) ** 2 < min(
        width, height
    ) ** 2 * 0.12
    shapes[circle] = (0, 196, 255)
    rect = (
        (xx >= width * 0.54)
        & (xx < width * 0.88)
        & (yy >= height * 0.22)
        & (yy < height * 0.78)
    )
    shapes[rect] = (255, 91, 111)
    diagonal = np.abs((xx / max(1, width)) - (yy / max(1, height))) < 0.025
    shapes[diagonal] = (255, 220, 90)

    checker_size = max(1, min(width, height) // 8)
    checker = ((xx // checker_size + yy // checker_size) % 2).astype(bool)
    checkerboard = np.empty((height, width, 3), dtype=np.uint8)
    checkerboard[checker] = (230, 242, 255)
    checkerboard[~checker] = (18, 43, 66)

    gray = np.broadcast_to(x_gradient, (height, width))
    grayscale_rgb = np.repeat(gray[:, :, np.newaxis], 3, axis=2).copy()

    return {
        "Gradiente RGB": gradient,
        "Formas geométricas": shapes,
        "Tabuleiro quadriculado": checkerboard,
        "Gradiente em escala de cinza": grayscale_rgb,
    }


def image_info(image: NDArray[np.generic]) -> ImageInfo:
    """Calcula dimensões e tamanho bruto de uma imagem RGB uint8."""
    rgb = _require_rgb8(image)
    height, width, channels = rgb.shape
    return ImageInfo(
        width=width,
        height=height,
        resolution=f"{width} × {height} pixels",
        pixel_count=width * height,
        channels=channels,
        dtype=str(rgb.dtype),
        value_range=(int(rgb.min()), int(rgb.max())),
        raw_bytes=width * height * channels,
    )


def pixel_rgb(image: NDArray[np.generic], x: int, y: int) -> tuple[int, int, int]:
    """Retorna os canais RGB de (x, y), considerando a origem no alto à esquerda."""
    rgb = _require_rgb8(image)
    height, width, _ = rgb.shape
    if not 0 <= x < width or not 0 <= y < height:
        raise IndexError(f"Coordenada fora da imagem: x={x}, y={y}.")
    return tuple(int(channel) for channel in rgb[y, x])


def rgb_to_hex(red: int, green: int, blue: int) -> str:
    """Converte três intensidades inteiras em uma cor hexadecimal."""
    values = (red, green, blue)
    if any(not isinstance(value, (int, np.integer)) for value in values):
        raise TypeError("Os canais RGB devem ser números inteiros.")
    if any(not 0 <= value <= 255 for value in values):
        raise ValueError("Os canais RGB devem estar entre 0 e 255.")
    return f"#{red:02X}{green:02X}{blue:02X}"


def split_rgb_channels(image: NDArray[np.generic]) -> tuple[GrayImage, ...]:
    """Devolve as matrizes R, G e B, sem alterar a imagem original."""
    rgb = _require_rgb8(image)
    return tuple(rgb[:, :, channel].copy() for channel in range(3))


def colorize_channel(channel: NDArray[np.generic], channel_index: int) -> RGBImage:
    """Representa uma intensidade usando somente o canal RGB indicado."""
    plane = np.asarray(channel)
    if plane.ndim != 2 or plane.dtype != np.uint8:
        raise ValueError("O canal deve ser uma matriz bidimensional uint8.")
    if channel_index not in (0, 1, 2):
        raise ValueError("O índice do canal deve ser 0 (R), 1 (G) ou 2 (B).")
    result = np.zeros((*plane.shape, 3), dtype=np.uint8)
    result[:, :, channel_index] = plane
    return result


def grayscale_mean(image: NDArray[np.generic]) -> GrayImage:
    """Converte RGB em cinza pela média, arredondando ao inteiro mais próximo."""
    rgb = _require_rgb8(image).astype(np.float32)
    return np.rint(rgb.mean(axis=2)).clip(0, 255).astype(np.uint8)


def grayscale_luma_bt601(image: NDArray[np.generic]) -> GrayImage:
    """Calcula luma BT.601 e arredonda ao inteiro mais próximo (empates pares)."""
    rgb = _require_rgb8(image).astype(np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return np.rint(luma).clip(0, 255).astype(np.uint8)


def extract_region(
    image: NDArray[np.generic], x: int, y: int, size: int
) -> tuple[int, int, RGBImage]:
    """Extrai uma janela quadrada centrada em (x, y), deslocando-a nas bordas.

    Imagens menores que a janela retornam toda a área disponível. O resultado
    inclui a coordenada inicial efetivamente usada e nunca preenche pixels
    artificiais fora da imagem.
    """
    rgb = _require_rgb8(image)
    if size < 1:
        raise ValueError("O tamanho da região deve ser positivo.")
    height, width, _ = rgb.shape
    if not 0 <= x < width or not 0 <= y < height:
        raise IndexError(f"Coordenada fora da imagem: x={x}, y={y}.")
    region_width = min(size, width)
    region_height = min(size, height)
    left = min(max(0, x - size // 2), width - region_width)
    top = min(max(0, y - size // 2), height - region_height)
    return top, left, rgb[top : top + region_height, left : left + region_width].copy()


def histogram_statistics(channel: NDArray[np.generic]) -> ChannelStatistics:
    """Calcula histograma de 256 níveis e estatísticas de um canal uint8."""
    plane = np.asarray(channel)
    if plane.ndim != 2 or plane.dtype != np.uint8 or plane.size == 0:
        raise ValueError("O canal deve ser uma matriz uint8 não vazia.")
    histogram = np.bincount(plane.ravel(), minlength=256).astype(np.int64)
    return ChannelStatistics(
        histogram=histogram,
        mean=float(plane.mean(dtype=np.float64)),
        standard_deviation=float(plane.std(dtype=np.float64)),
        minimum=int(plane.min()),
        maximum=int(plane.max()),
    )


def quantize_rgb(image: NDArray[np.generic], bits_per_channel: int) -> RGBImage:
    """Quantiza cada canal em níveis uniformes incluindo 0 e 255.

    Índices dos níveis: round(valor × (L − 1) / 255). Reconstrução: round(índice
    × 255 / (L − 1)). `np.rint` usa arredondamento ao inteiro mais próximo, com
    empates para o par. Em 8 bits, retorna exatamente a matriz original.
    """
    rgb = _require_rgb8(image)
    if not isinstance(bits_per_channel, (int, np.integer)):
        raise TypeError("A quantidade de bits deve ser inteira.")
    if not 1 <= bits_per_channel <= 8:
        raise ValueError("A quantidade de bits por canal deve estar entre 1 e 8.")
    if bits_per_channel == 8:
        return rgb.copy()
    levels = 2**bits_per_channel
    values = rgb.astype(np.float32)
    indices = np.rint(values * (levels - 1) / 255.0)
    reconstructed = np.rint(indices * 255.0 / (levels - 1))
    return reconstructed.clip(0, 255).astype(np.uint8)
