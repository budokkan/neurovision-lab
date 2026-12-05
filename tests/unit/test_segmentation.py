import csv
import json
from io import BytesIO, StringIO

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights

from neurovision.core.segmentation import (
    SegmentationResult,
    binary_class_mask,
    class_color,
    colorize_mask,
    compare_binary_masks,
    decode_segmentation_output,
    segmentation_fingerprint,
    segmentation_json,
    semantic_statistics,
    softmax_class_axis,
    statistics_csv,
    sync_segmentation_result_state,
)
from neurovision.services.segmentation_model import (
    MODEL_NAME,
    WEIGHTS_NAME,
    SegmentationModelLoadError,
    get_segmentation_metadata,
)


def test_official_lraspp_metadata_uses_pascal_voc_categories_from_coco_subset():
    metadata = get_segmentation_metadata()
    assert metadata["weights"] == WEIGHTS_NAME
    assert metadata["name"] == MODEL_NAME
    assert metadata["class_count"] == 21
    assert metadata["categories"][0] == "__background__"
    assert len(metadata["categories"][1:]) == 20
    assert "dog" in metadata["categories"]
    assert "person" in metadata["categories"]
    assert metadata["parameters"] == 3_221_538
    assert (
        metadata["url"] == LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1.url
    )
    assert metadata["file_size_mb"] == pytest.approx(12.49)
    assert metadata["meta"]["_metrics"]["COCO-val2017-VOC-labels"]["miou"] == 57.9


def test_segmentation_transform_has_official_shape_normalization_and_cpu():
    metadata = get_segmentation_metadata()
    image = np.full((960, 1280, 3), 128, dtype=np.uint8)
    from neurovision.core.segmentation import prepare_segmentation_tensor

    tensor = prepare_segmentation_tensor(image, metadata["transforms"])
    assert tensor.shape == (3, 520, 693)
    assert tensor.device.type == "cpu"
    assert tensor.is_floating_point()
    assert torch.isfinite(tensor).all()
    assert tensor.min().item() == pytest.approx(0.0741, abs=0.001)
    assert tensor.max().item() == pytest.approx(0.4265, abs=0.001)


def test_segmentation_transform_caps_long_side_after_official_transform():
    metadata = get_segmentation_metadata()
    image = np.zeros((960, 4000, 3), dtype=np.uint8)
    from neurovision.core.segmentation import prepare_segmentation_tensor

    tensor = prepare_segmentation_tensor(image, metadata["transforms"], max_side=600)
    assert max(tensor.shape[-2:]) == 600


def test_argmax_uses_class_axis_and_categorical_resize_preserves_ids():
    logits = torch.tensor([[[[3.0, 0.0], [0.0, 3.0]], [[0.0, 3.0], [3.0, 0.0]]]])
    mask, output_width, output_height = decode_segmentation_output(
        {"out": logits}, image_width=4, image_height=4, class_count=2
    )
    assert (output_width, output_height) == (2, 2)
    assert mask.shape == (4, 4)
    assert set(np.unique(mask)) == {0, 1}
    assert np.array_equal(mask[:2, :2], np.zeros((2, 2), dtype=np.uint8))
    assert np.array_equal(mask[:2, 2:], np.ones((2, 2), dtype=np.uint8))


@pytest.mark.parametrize(
    "output",
    [
        {},
        {"out": torch.zeros((2, 2, 4, 4))},
        {"out": torch.zeros((1, 3, 4, 4))},
        {"out": torch.full((1, 2, 4, 4), float("nan"))},
    ],
)
def test_segmentation_output_rejects_invalid_shape_or_values(output):
    with pytest.raises(ValueError):
        decode_segmentation_output(output, image_width=4, image_height=4, class_count=2)


def test_softmax_is_stable_per_pixel_and_sums_to_one():
    logits = np.asarray([[[10_000.0, 1.0]], [[9_999.0, 2.0]]])
    probabilities = softmax_class_axis(logits)
    assert probabilities.shape == logits.shape
    assert np.isfinite(probabilities).all()
    assert probabilities.sum(axis=0) == pytest.approx(np.ones((1, 2)))
    assert np.argmax(probabilities, axis=0).tolist() == [[0, 1]]


def test_softmax_rejects_nonfinite_or_wrong_rank_input():
    with pytest.raises(ValueError):
        softmax_class_axis(np.asarray([1.0, np.nan]))
    with pytest.raises(ValueError):
        softmax_class_axis(np.asarray(1.0))


def test_statistics_count_all_pixels_and_percentages_sum_to_one_hundred():
    mask = np.asarray([[0, 1, 1], [2, 2, 2]], dtype=np.uint8)
    stats = semantic_statistics(mask, ("background", "cat", "dog"))
    assert stats["total_pixels"] == 6
    assert sum(row["pixels"] for row in stats["by_class"]) == 6
    assert sum(row["percentage"] for row in stats["by_class"]) == pytest.approx(100)
    assert stats["background_percentage"] == pytest.approx(100 / 6)
    assert stats["predominant_class"] == "dog"
    assert stats["class_count"] == 3


def test_statistics_reject_invalid_masks_and_unknown_ids():
    with pytest.raises(ValueError):
        semantic_statistics(np.zeros((0, 2), dtype=np.uint8), ("background",))
    with pytest.raises(ValueError):
        semantic_statistics(np.asarray([[2]], dtype=np.uint8), ("background",))


def test_palette_is_stable_and_colorization_preserves_mask_dimensions():
    mask = np.asarray([[0, 1], [2, 1]], dtype=np.uint8)
    first = colorize_mask(mask, ("background", "cat", "dog"))
    second = colorize_mask(mask, ("background", "cat", "dog"))
    assert first.size == (2, 2)
    assert first.mode == "RGB"
    assert np.array_equal(first, second)
    assert class_color(2) == class_color(2)
    assert class_color(0) == (36, 42, 54)


def test_binary_mask_supports_multiple_classes_and_inversion():
    mask = np.asarray([[0, 1, 2], [2, 0, 1]], dtype=np.uint8)
    selected = binary_class_mask(mask, {1, 2})
    inverse = binary_class_mask(mask, {1, 2}, invert=True)
    assert selected.tolist() == [[0, 255, 255], [255, 0, 255]]
    assert inverse.tolist() == [[255, 0, 0], [0, 255, 0]]
    assert not np.any(binary_class_mask(mask, {8}))
    with pytest.raises(ValueError):
        binary_class_mask(mask, {-1})


def test_binary_segmentation_metrics_partial_empty_and_perfect_cases():
    reference = np.asarray([[1, 1, 0], [0, 0, 0]], dtype=bool)
    prediction = np.asarray([[1, 0, 1], [0, 0, 0]], dtype=bool)
    metrics = compare_binary_masks(reference, prediction)
    assert (metrics.true_positive, metrics.false_positive, metrics.false_negative) == (
        1,
        1,
        1,
    )
    assert metrics.iou == pytest.approx(1 / 3)
    assert metrics.dice == pytest.approx(0.5)
    empty = compare_binary_masks(np.zeros((2, 2)), np.zeros((2, 2)))
    assert empty.iou == empty.dice == 1.0
    perfect = compare_binary_masks(reference, reference)
    assert perfect.iou == perfect.dice == 1.0
    with pytest.raises(ValueError):
        compare_binary_masks(np.zeros((2, 2)), np.zeros((3, 3)))


def test_result_invalidation_discards_old_timing_and_mask():
    state = {
        "segmentation_current_fingerprint": "old",
        "segmentation_result": object(),
        "segmentation_result_fingerprint": "old",
        "segmentation_model_load_seconds": 1.0,
    }
    sync_segmentation_result_state(state, "new")
    assert "segmentation_result" not in state
    assert "segmentation_model_load_seconds" not in state
    state["segmentation_result"] = object()
    sync_segmentation_result_state(state, None)
    assert "segmentation_result" not in state
    assert state["segmentation_current_fingerprint"] is None


def test_fingerprint_changes_when_image_pixels_change():
    first = np.zeros((2, 2, 3), dtype=np.uint8)
    second = first.copy()
    second[0, 0, 0] = 1
    assert segmentation_fingerprint(first) != segmentation_fingerprint(second)


def test_exports_csv_json_and_categorical_png_are_consistent():
    mask = np.asarray([[0, 1], [1, 0]], dtype=np.uint8)
    stats = semantic_statistics(mask, ("background", "person"))
    csv_text = statistics_csv(stats).decode("utf-8-sig")
    rows = list(csv.reader(StringIO(csv_text)))
    assert rows[0] == ["id_classe", "classe", "pixels", "percentual"]
    assert rows[1][1:] == ["background", "2", "50.000000"]
    result = SegmentationResult(
        mask, 2, 2, 2, 2, 0.01, 0.02, 0.003, MODEL_NAME, WEIGHTS_NAME
    )
    payload = json.loads(segmentation_json(result, stats, {1}))
    assert payload["weights"] == WEIGHTS_NAME
    assert payload["image"] == {"width": 2, "height": 2}
    assert payload["mask"] == {"width": 2, "height": 2}
    assert payload["statistics"]["total_pixels"] == 4
    png = BytesIO()
    Image.fromarray(mask, mode="L").save(png, format="PNG")
    reopened = Image.open(BytesIO(png.getvalue()))
    assert np.array(reopened).tolist() == mask.tolist()


def test_model_import_errors_are_reported(monkeypatch):
    import builtins

    import neurovision.services.segmentation_model as service

    original_import = builtins.__import__

    def fail_segmentation_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torchvision.models.segmentation":
            raise ImportError("indisponível")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fail_segmentation_import)
    with pytest.raises(SegmentationModelLoadError):
        service._segmentation_symbols()
