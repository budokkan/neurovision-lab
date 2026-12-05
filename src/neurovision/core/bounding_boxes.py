"""Operações puras de geometria para caixas delimitadoras."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    """Caixa contínua XYXY na escala da imagem, com área estritamente positiva."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        values = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Coordenadas da caixa devem ser finitas.")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("A caixa deve ter largura e altura positivas.")

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)


def clip_box(
    box: BoundingBox, image_width: int, image_height: int
) -> BoundingBox | None:
    """Limita uma caixa à imagem; retorna None se ficar sem área após o corte."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("A imagem deve ter dimensões positivas.")
    x_min = min(max(box.x_min, 0.0), float(image_width))
    y_min = min(max(box.y_min, 0.0), float(image_height))
    x_max = min(max(box.x_max, 0.0), float(image_width))
    y_max = min(max(box.y_max, 0.0), float(image_height))
    if x_max <= x_min or y_max <= y_min:
        return None
    return BoundingBox(x_min, y_min, x_max, y_max)


def intersection_area(first: BoundingBox, second: BoundingBox) -> float:
    """Área de interseção de duas caixas XYXY válidas."""
    width = max(0.0, min(first.x_max, second.x_max) - max(first.x_min, second.x_min))
    height = max(0.0, min(first.y_max, second.y_max) - max(first.y_min, second.y_min))
    return width * height


def intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    """Retorna IoU em [0, 1]; caixas degeneradas são rejeitadas."""
    overlap = intersection_area(first, second)
    union = first.area + second.area - overlap
    if union <= 0 or not math.isfinite(union):
        raise ValueError("A união deve possuir área positiva e finita.")
    return min(1.0, max(0.0, overlap / union))


@dataclass(frozen=True)
class NmsCandidate:
    """Candidato sintético usado somente para explicar o algoritmo NMS."""

    identifier: str
    label: str
    score: float
    box: BoundingBox

    def __post_init__(self) -> None:
        if not self.identifier or not self.label:
            raise ValueError("Candidato precisa de identificador e classe.")
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("Pontuação deve ser finita e estar entre 0 e 1.")


@dataclass(frozen=True)
class NmsComparison:
    selected_id: str
    compared_id: str
    iou: float
    suppressed: bool
    compared_class: bool


@dataclass(frozen=True)
class NmsResult:
    sorted_candidates: tuple[NmsCandidate, ...]
    kept: tuple[NmsCandidate, ...]
    suppressed: tuple[NmsCandidate, ...]
    comparisons: tuple[NmsComparison, ...]


def non_maximum_suppression(
    candidates: Iterable[NmsCandidate],
    iou_threshold: float,
    *,
    class_aware: bool = True,
) -> NmsResult:
    """NMS guloso; suprime somente quando IoU é estritamente maior ao limiar."""
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("O limiar de IoU deve estar entre 0 e 1.")
    ordered = tuple(sorted(candidates, key=lambda item: item.score, reverse=True))
    if len({item.identifier for item in ordered}) != len(ordered):
        raise ValueError("Os identificadores dos candidatos devem ser únicos.")
    pending = list(ordered)
    kept: list[NmsCandidate] = []
    suppressed: list[NmsCandidate] = []
    comparisons: list[NmsComparison] = []
    while pending:
        selected = pending.pop(0)
        kept.append(selected)
        survivors: list[NmsCandidate] = []
        for candidate in pending:
            same_class = selected.label == candidate.label
            overlap = intersection_over_union(selected.box, candidate.box)
            should_compare = not class_aware or same_class
            remove = should_compare and overlap > iou_threshold
            comparisons.append(
                NmsComparison(
                    selected.identifier,
                    candidate.identifier,
                    overlap,
                    remove,
                    should_compare,
                )
            )
            if remove:
                suppressed.append(candidate)
            else:
                survivors.append(candidate)
        pending = survivors
    return NmsResult(ordered, tuple(kept), tuple(suppressed), tuple(comparisons))
