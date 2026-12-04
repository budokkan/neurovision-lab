"""Operações didáticas e vetorizadas de convolução em imagens."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

Operation = Literal["Correlação cruzada", "Convolução"]
Padding = Literal["valid", "zero", "replicate", "reflect"]


@dataclass(frozen=True)
class FilterInfo:
    """Definição e interpretação de um kernel predefinido."""

    name: str
    kernel: NDArray[np.float64]
    purpose: str
    math: str
    application: str
    limitation: str


def _filter(
    name: str,
    values: list[list[float]],
    scale: float,
    purpose: str,
    math: str,
    application: str,
    limitation: str,
) -> FilterInfo:
    return FilterInfo(
        name,
        np.asarray(values, dtype=np.float64) * scale,
        purpose,
        math,
        application,
        limitation,
    )


PREDEFINED_FILTERS: dict[str, FilterInfo] = {
    "Identidade": _filter(
        "Identidade",
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        1,
        "Preservar a imagem sem alteração.",
        "A amostra central tem peso 1 e as vizinhas peso 0.",
        "Referência para conferir o pipeline e o alinhamento.",
        "Não realça nem suaviza detalhes.",
    ),
    "Desfoque médio": _filter(
        "Desfoque médio",
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        1 / 9,
        "Suavizar variações locais e reduzir ruído de alta frequência.",
        "Média aritmética das nove amostras da vizinhança.",
        "Suavização simples antes de inspeção ou redução de ruído leve.",
        "Pode borrar bordas e detalhes; todas as amostras têm o mesmo peso.",
    ),
    "Desfoque gaussiano": _filter(
        "Desfoque gaussiano",
        [[1, 2, 1], [2, 4, 2], [1, 2, 1]],
        1 / 16,
        "Suavizar com mais peso para o centro da vizinhança.",
        "Média ponderada separável, aproximando uma gaussiana discreta.",
        "Redução de ruído antes de detectar bordas ou outras estruturas.",
        "Remove detalhes finos e não preserva bordas perfeitamente.",
    ),
    "Sobel X": _filter(
        "Sobel X",
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        1,
        "Estimar mudança horizontal de intensidade (resposta a bordas verticais).",
        "Diferença central horizontal combinada com suavização vertical.",
        "Componente horizontal do gradiente de intensidade.",
        "Amplifica ruído; sinal depende da convenção e orientação da borda.",
    ),
    "Sobel Y": _filter(
        "Sobel Y",
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        1,
        "Estimar mudança vertical de intensidade (resposta a bordas horizontais).",
        "Diferença central vertical combinada com suavização horizontal.",
        "Componente vertical do gradiente de intensidade.",
        "Amplifica ruído; sinal depende da convenção e orientação da borda.",
    ),
    "Laplaciano": _filter(
        "Laplaciano",
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        1,
        "Realçar mudanças rápidas em várias direções.",
        "Centro positivo e vizinhos negativos aproximam o Laplaciano 4-conexo.",
        "Realce e localização de regiões com variação de segunda ordem.",
        "Sensível a ruído; sinais são invertidos se o kernel todo for negado.",
    ),
    "Realce de nitidez": _filter(
        "Realce de nitidez",
        [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
        1,
        "Aumentar contraste local e enfatizar detalhes.",
        "Combina a amostra central amplificada com diferenças dos vizinhos.",
        "Realce visual de bordas e texturas.",
        "Pode acentuar ruído e criar valores fora do intervalo de exibição.",
    ),
}

ASYMMETRIC_KERNEL = np.array([[1, 2, 0], [-1, 3, 4], [0, 2, -2]], dtype=np.float64)
MAX_DIDACTIC_OPERATIONS = 1_000_000


def validate_image(image: NDArray[np.generic]) -> NDArray[np.float64]:
    """Valida imagem escalar ou multicanal finita e devolve cópia float64."""
    array = np.asarray(image)
    if array.ndim not in (2, 3) or any(size < 1 for size in array.shape[:2]):
        raise ValueError("A imagem deve ser uma matriz H × W ou H × W × C não vazia.")
    if array.ndim == 3 and not 1 <= array.shape[2] <= 4:
        raise ValueError("A imagem deve ter entre 1 e 4 canais.")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError("A imagem deve conter valores reais numéricos.")
    result = array.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("A imagem deve conter somente valores finitos.")
    return result


def validate_kernel(kernel: NDArray[np.generic]) -> NDArray[np.float64]:
    """Valida kernel quadrado ímpar de tamanho 3 ou 5, sem NaN/infinitos."""
    array = np.asarray(kernel)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("O kernel deve ser uma matriz quadrada.")
    if array.shape[0] not in (3, 5):
        raise ValueError("O kernel deve ter tamanho 3 × 3 ou 5 × 5.")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError("Os coeficientes do kernel devem ser números reais.")
    result = array.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Os coeficientes devem ser finitos (sem NaN ou infinito).")
    return result


def normalize_kernel(kernel: NDArray[np.generic]) -> NDArray[np.float64]:
    """Divide o kernel pela soma; rejeita soma zero para não inventar escala."""
    values = validate_kernel(kernel)
    total = float(values.sum(dtype=np.float64))
    if total == 0.0:
        raise ValueError("Não é possível normalizar um kernel cuja soma é zero.")
    return values / total


def output_shape(
    image_shape: tuple[int, ...], kernel_size: int, padding: Padding, stride: int
) -> tuple[int, int]:
    """Calcula dimensões com O=floor((N+2P-K)/S)+1 em cada eixo."""
    if len(image_shape) < 2:
        raise ValueError("A forma da imagem precisa incluir altura e largura.")
    height, width = image_shape[:2]
    if kernel_size not in (3, 5):
        raise ValueError("O kernel deve ter tamanho 3 ou 5.")
    if stride not in (1, 2, 3):
        raise ValueError("O stride deve ser 1, 2 ou 3.")
    if padding not in ("valid", "zero", "replicate", "reflect"):
        raise ValueError("Tipo de padding desconhecido.")
    pad = kernel_size // 2 if padding != "valid" else 0
    out_h = (height + 2 * pad - kernel_size) // stride + 1
    out_w = (width + 2 * pad - kernel_size) // stride + 1
    if out_h < 1 or out_w < 1:
        raise ValueError("A imagem é menor que o kernel para esta configuração.")
    return out_h, out_w


def _pad_image(image: NDArray[np.float64], kernel_size: int, padding: Padding):
    if padding == "valid":
        return image
    amount = kernel_size // 2
    pad_width = ((amount, amount), (amount, amount))
    if image.ndim == 3:
        pad_width += ((0, 0),)
    mode = {"zero": "constant", "replicate": "edge", "reflect": "reflect"}[padding]
    if mode == "reflect" and min(image.shape[:2]) < 2:
        raise ValueError("Padding por reflexão requer ao menos 2 pixels por eixo.")
    return np.pad(image, pad_width, mode=mode)


def correlate_reference(
    image: NDArray[np.generic],
    kernel: NDArray[np.generic],
    *,
    padding: Padding = "valid",
    stride: int = 1,
) -> NDArray[np.float64]:
    """Correlação cruzada explícita para regiões pequenas e cálculos didáticos.

    Limite em 1.000.000 de multiplicações para evitar loops custosos na UI.
    """
    values = validate_image(image)
    weights = validate_kernel(kernel)
    out_h, out_w = output_shape(values.shape, weights.shape[0], padding, stride)
    operations = (
        out_h * out_w * weights.size * (1 if values.ndim == 2 else values.shape[2])
    )
    if operations > MAX_DIDACTIC_OPERATIONS:
        raise ValueError("A demonstração manual está limitada a 1 milhão de operações.")
    padded = _pad_image(values, weights.shape[0], padding)
    out_shape = (out_h, out_w) + (() if values.ndim == 2 else (values.shape[2],))
    output = np.empty(out_shape, dtype=np.float64)
    for row in range(out_h):
        for col in range(out_w):
            region = padded[
                row * stride : row * stride + weights.shape[0],
                col * stride : col * stride + weights.shape[1],
            ]
            if values.ndim == 2:
                output[row, col] = np.sum(region * weights, dtype=np.float64)
            else:
                output[row, col] = np.sum(region * weights[:, :, None], axis=(0, 1))
    return output


def filter_optimized(
    image: NDArray[np.generic],
    kernel: NDArray[np.generic],
    *,
    operation: Operation = "Correlação cruzada",
    padding: Padding = "valid",
    stride: int = 1,
) -> NDArray[np.float64]:
    """Aplica operação por OpenCV em float64 e amostra os centros pelo stride."""
    values = validate_image(image)
    weights = validate_kernel(kernel)
    if operation not in ("Correlação cruzada", "Convolução"):
        raise ValueError("Escolha convolução ou correlação cruzada.")
    out_h, out_w = output_shape(values.shape, weights.shape[0], padding, stride)
    if operation == "Convolução":
        weights = np.flip(weights, axis=(0, 1)).copy()
    padded = _pad_image(values, weights.shape[0], padding)
    filtered = cv2.filter2D(
        padded,
        ddepth=cv2.CV_64F,
        kernel=weights,
        borderType=cv2.BORDER_CONSTANT,
    )
    radius = weights.shape[0] // 2
    result = filtered[
        radius : radius + out_h * stride : stride,
        radius : radius + out_w * stride : stride,
    ]
    return np.asarray(result, dtype=np.float64).copy()


def apply_filter(
    image: NDArray[np.generic],
    kernel: NDArray[np.generic],
    *,
    operation: Operation = "Correlação cruzada",
    padding: Padding = "valid",
    stride: int = 1,
    implementation: Literal["optimized", "reference"] = "optimized",
) -> NDArray[np.float64]:
    """Aplica correlação/convolução conforme convenção e padding escolhidos."""
    if implementation == "reference":
        weights = validate_kernel(kernel)
        if operation == "Convolução":
            weights = np.flip(weights, axis=(0, 1))
        elif operation != "Correlação cruzada":
            raise ValueError("Escolha convolução ou correlação cruzada.")
        return correlate_reference(image, weights, padding=padding, stride=stride)
    if implementation != "optimized":
        raise ValueError("Implementação desconhecida.")
    return filter_optimized(
        image, kernel, operation=operation, padding=padding, stride=stride
    )


def step_by_step(
    image: NDArray[np.generic],
    kernel: NDArray[np.generic],
    row: int,
    col: int,
    *,
    operation: Operation = "Correlação cruzada",
    padding: Padding = "valid",
) -> dict[str, NDArray[np.float64] | float]:
    """Devolve região, kernel orientado, produtos e soma de uma saída escalar."""
    values = validate_image(image)
    weights = validate_kernel(kernel)
    if values.ndim != 2:
        raise ValueError(
            "O cálculo passo a passo recebe uma imagem em escala de cinza."
        )
    if operation == "Convolução":
        weights = np.flip(weights, axis=(0, 1)).copy()
    elif operation != "Correlação cruzada":
        raise ValueError("Escolha convolução ou correlação cruzada.")
    out_h, out_w = output_shape(values.shape, weights.shape[0], padding, 1)
    if not 0 <= row < out_h or not 0 <= col < out_w:
        raise IndexError("A posição selecionada está fora das dimensões de saída.")
    padded = _pad_image(values, weights.shape[0], padding)
    region = padded[row : row + weights.shape[0], col : col + weights.shape[1]]
    products = region * weights
    raw = float(products.sum(dtype=np.float64))
    return {
        "region": region.copy(),
        "kernel": weights,
        "products": products,
        "sum": raw,
        "raw": raw,
    }


def visualize_response(
    response: NDArray[np.generic], strategy: str = "Min-max"
) -> NDArray[np.uint8]:
    """Converte resposta em uint8 só para exibição, preservando o original."""
    values = np.asarray(response, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("A resposta deve ser não vazia e finita.")
    if strategy == "Clipping 0–255":
        shown = np.clip(values, 0, 255)
    elif strategy == "Min-max":
        low, high = float(values.min()), float(values.max())
        shown = (
            np.zeros_like(values)
            if high == low
            else (values - low) * (255 / (high - low))
        )
    elif strategy == "Magnitude absoluta":
        magnitude = np.abs(values)
        peak = float(magnitude.max())
        shown = np.zeros_like(values) if peak == 0 else magnitude * (255 / peak)
    else:
        raise ValueError("Estratégia de visualização desconhecida.")
    return np.rint(shown).clip(0, 255).astype(np.uint8)


def visualize_diverging(response: NDArray[np.generic]) -> NDArray[np.uint8]:
    """Mapa divergente azul-negativo, cinza-zero, vermelho-positivo."""
    values = np.asarray(response, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("A resposta deve ser não vazia e finita.")
    peak = float(np.abs(values).max())
    scaled = np.zeros_like(values) if peak == 0 else values / peak
    rgb = np.full((*values.shape, 3), 127, dtype=np.uint8)
    positive = np.clip(scaled, 0, 1)
    negative = np.clip(-scaled, 0, 1)
    rgb[..., 0] = np.rint(127 + 128 * positive).astype(np.uint8)
    rgb[..., 2] = np.rint(127 + 128 * negative).astype(np.uint8)
    return rgb


def gradient_magnitude(
    image: NDArray[np.generic],
    *,
    padding: Padding = "replicate",
    stride: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Calcula respostas Sobel X/Y e magnitude euclidiana do gradiente."""
    gray = validate_image(image)
    if gray.ndim != 2:
        raise ValueError("A magnitude do gradiente requer imagem em escala de cinza.")
    gx = filter_optimized(
        gray, PREDEFINED_FILTERS["Sobel X"].kernel, padding=padding, stride=stride
    )
    gy = filter_optimized(
        gray, PREDEFINED_FILTERS["Sobel Y"].kernel, padding=padding, stride=stride
    )
    return gx, gy, np.hypot(gx, gy)


def relu(values: NDArray[np.generic]) -> NDArray[np.float64]:
    """Ativação ReLU: max(0, x), mantendo o mapa em ponto flutuante."""
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError("A entrada ReLU deve conter valores reais numéricos.")
    result = array.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("A entrada ReLU deve conter somente valores finitos.")
    return np.maximum(0.0, result)


def benchmark_filter(
    image: NDArray[np.generic],
    kernel: NDArray[np.generic],
    *,
    operation: Operation = "Correlação cruzada",
    padding: Padding = "zero",
    stride: int = 1,
) -> tuple[NDArray[np.float64], float]:
    """Mede uma aplicação otimizada com relógio monotônico, sem incluir upload."""
    start = time.perf_counter()
    output = filter_optimized(
        image, kernel, operation=operation, padding=padding, stride=stride
    )
    return output, time.perf_counter() - start
