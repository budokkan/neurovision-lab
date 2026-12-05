import math

import pytest

from neurovision.core.bounding_boxes import (
    BoundingBox,
    NmsCandidate,
    clip_box,
    intersection_over_union,
    non_maximum_suppression,
)


def test_box_dimensions_area_and_center_follow_xyxy_convention() -> None:
    box = BoundingBox(2, 3, 12, 18)
    assert box.width == 10
    assert box.height == 15
    assert box.area == 150
    assert box.center == (7, 10.5)


@pytest.mark.parametrize(
    "coordinates",
    [
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (3, 0, 1, 1),
        (0, 3, 1, 1),
        (math.nan, 0, 1, 1),
        (0, 0, math.inf, 1),
    ],
)
def test_degenerate_or_nonfinite_boxes_are_rejected(
    coordinates: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        BoundingBox(*coordinates)


def test_clip_limits_coordinates_and_discards_boxes_outside_image() -> None:
    assert clip_box(BoundingBox(-4, 5, 14, 25), 10, 20) == BoundingBox(0, 5, 10, 20)
    assert clip_box(BoundingBox(-8, -8, -1, -1), 10, 20) is None
    with pytest.raises(ValueError):
        clip_box(BoundingBox(0, 0, 1, 1), 0, 20)


def test_iou_identical_disjoint_partial_and_contained_boxes() -> None:
    box = BoundingBox(0, 0, 10, 10)
    assert intersection_over_union(box, box) == pytest.approx(1)
    assert intersection_over_union(box, BoundingBox(11, 11, 15, 15)) == 0
    assert intersection_over_union(box, BoundingBox(5, 5, 15, 15)) == pytest.approx(
        1 / 7
    )
    assert intersection_over_union(box, BoundingBox(2, 2, 8, 8)) == pytest.approx(0.36)


def _nms_examples() -> tuple[NmsCandidate, ...]:
    return (
        NmsCandidate("high", "person", 0.9, BoundingBox(0, 0, 10, 10)),
        NmsCandidate("same", "person", 0.8, BoundingBox(1, 1, 11, 11)),
        NmsCandidate("other", "car", 0.7, BoundingBox(1, 1, 11, 11)),
        NmsCandidate("far", "person", 0.6, BoundingBox(20, 20, 30, 30)),
    )


def test_nms_orders_by_score_suppresses_overlap_and_preserves_far_box() -> None:
    result = non_maximum_suppression(_nms_examples(), 0.5, class_aware=True)
    assert [candidate.identifier for candidate in result.sorted_candidates] == [
        "high",
        "same",
        "other",
        "far",
    ]
    assert {candidate.identifier for candidate in result.kept} == {
        "high",
        "other",
        "far",
    }
    assert [candidate.identifier for candidate in result.suppressed] == ["same"]
    assert any(
        step.suppressed and step.selected_id == "high" for step in result.comparisons
    )


def test_nms_class_agnostic_suppresses_other_class_and_threshold_is_inclusive() -> None:
    class_agnostic = non_maximum_suppression(_nms_examples(), 0.5, class_aware=False)
    assert {candidate.identifier for candidate in class_agnostic.kept} == {
        "high",
        "far",
    }
    exact_overlap = non_maximum_suppression(
        _nms_examples()[:2],
        intersection_over_union(_nms_examples()[0].box, _nms_examples()[1].box),
    )
    assert len(exact_overlap.kept) == 2


@pytest.mark.parametrize("threshold", [-0.1, 1.1, math.nan])
def test_nms_rejects_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError):
        non_maximum_suppression(_nms_examples(), threshold)
