import csv
import json
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from neurovision.core.bounding_boxes import BoundingBox
from neurovision.core.object_detection import (
    DetectedObject,
    DetectionResult,
    decode_model_output,
    detections_csv,
    detections_json,
    filter_detections,
    image_png_bytes,
    preprocess_detection_image,
    render_detections,
    summarize_detections,
    sync_detection_result_state,
)
from neurovision.services.detection_model import (
    DetectionModelLoadError,
    _class_metadata,
)


def test_official_metadata_maps_only_eighty_coco_classes() -> None:
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    categories = tuple(weights.meta["categories"])
    ids, names = _class_metadata(categories)
    assert weights.meta["num_params"] == 3_440_060
    assert len(categories) == 91
    assert len(ids) == len(names) == 80
    assert (1, "person") in tuple(zip(ids, names, strict=True))
    assert 12 not in ids
    assert weights.url.endswith("a79551df.pth")

    from torchvision.ops import nms

    kept_indices = nms(
        torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]]),
        torch.tensor([0.9, 0.8]),
        0.5,
    )
    assert kept_indices.tolist() == [0]


def test_detector_preprocess_uses_official_transform_and_keeps_rgb_scale() -> None:
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights

    image = np.zeros((23, 31, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    transform = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()
    tensor = preprocess_detection_image(image, transform)
    assert tuple(tensor.shape) == (3, 23, 31)
    assert tensor.dtype == torch.float32
    assert tensor[0].min().item() == pytest.approx(1.0)
    assert tensor[1:].max().item() == pytest.approx(0.0)
    with pytest.raises(ValueError):
        preprocess_detection_image(image.astype(np.float32), transform)


def test_decode_model_output_validates_ids_clips_boxes_and_preserves_original_space():
    labels = ("__background__", "person", "N/A", "car")
    output = {
        "boxes": torch.tensor([[-5.0, 2.0, 12.0, 25.0], [2, 2, 3, 3], [1, 1, 9, 9]]),
        "labels": torch.tensor([1, 2, 3]),
        "scores": torch.tensor([0.9, 0.8, 0.7]),
    }
    found = decode_model_output(output, labels, 10, 20)
    assert len(found) == 2
    assert found[0].label == "person"
    assert found[0].box.xyxy == (0, 2, 10, 20)
    assert found[0].box.area == 180
    assert found[1].label == "car"


def test_decode_model_output_handles_empty_output_and_rejects_bad_shapes() -> None:
    empty = decode_model_output(
        {
            "boxes": torch.empty((0, 4)),
            "labels": torch.empty(0, dtype=torch.int64),
            "scores": torch.empty(0),
        },
        ("__background__", "person"),
        10,
        12,
    )
    assert empty == ()
    with pytest.raises(ValueError, match="comprimento"):
        decode_model_output(
            {
                "boxes": torch.zeros((1, 4)),
                "labels": torch.empty(0, dtype=torch.int64),
                "scores": torch.zeros(1),
            },
            ("__background__", "person"),
            10,
            10,
        )


@pytest.mark.parametrize(
    "output",
    [
        {
            "boxes": torch.tensor([[float("nan"), 0, 2, 2]]),
            "labels": torch.tensor([1]),
            "scores": torch.tensor([0.8]),
        },
        {
            "boxes": torch.tensor([[0, 0, 2, 2]]),
            "labels": torch.tensor([2]),
            "scores": torch.tensor([0.8]),
        },
        {
            "boxes": torch.tensor([[0, 0, 2, 2]]),
            "labels": torch.tensor([1]),
            "scores": torch.tensor([1.2]),
        },
    ],
)
def test_model_results_reject_nonfinite_scores_or_unknown_category_ids(
    output: dict[str, torch.Tensor],
) -> None:
    with pytest.raises(ValueError):
        decode_model_output(output, ("__background__", "person"), 10, 10)


def _detections() -> tuple[DetectedObject, ...]:
    return (
        DetectedObject(1, 1, "person", 0.95, BoundingBox(0, 0, 10, 10)),
        DetectedObject(2, 3, "car", 0.75, BoundingBox(10, 20, 30, 40)),
        DetectedObject(3, 1, "person", 0.25, BoundingBox(40, 50, 60, 70)),
    )


def test_visual_filters_do_not_change_raw_detections_and_summary_counts_classes() -> (
    None
):
    raw = _detections()
    selected = filter_detections(
        raw, confidence_threshold=0.5, selected_classes={"person"}, max_detections=1
    )
    assert selected == (raw[0],)
    assert len(raw) == 3
    assert summarize_detections(raw) == {
        "total": 3,
        "by_class": {"person": 2, "car": 1},
        "most_frequent": "person",
    }
    assert summarize_detections(()) == {
        "total": 0,
        "by_class": {},
        "most_frequent": None,
    }
    with pytest.raises(ValueError):
        filter_detections(raw, confidence_threshold=-1)
    with pytest.raises(ValueError):
        filter_detections(raw, confidence_threshold=0.2, max_detections=0)


def test_exports_csv_json_and_png_are_in_memory_and_keep_image_coordinates() -> None:
    detection = _detections()[0]
    result = DetectionResult(
        (detection,), 80, 60, 0.01, 0.02, 0.003, "SSDLite", "COCO_V1"
    )
    csv_data = detections_csv((detection,)).decode("utf-8-sig")
    rows = list(csv.DictReader(StringIO(csv_data)))
    assert rows[0]["classe"] == "person"
    assert float(rows[0]["x_max"]) == 10
    assert float(rows[0]["area"]) == 100
    payload = json.loads(detections_json(result, (detection,), 0.4))
    assert payload["model"] == "SSDLite"
    assert payload["weights"] == "COCO_V1"
    assert payload["image"] == {"width": 80, "height": 60}
    assert payload["detections"][0]["box_xyxy"] == [0, 0, 10, 10]
    annotated = render_detections(np.zeros((60, 80, 3), dtype=np.uint8), (detection,))
    png = Image.open(BytesIO(image_png_bytes(annotated)))
    assert png.format == "PNG"
    assert png.size == (80, 60)


def test_render_without_labels_and_scores_still_returns_original_dimensions() -> None:
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    rendered = render_detections(
        image, _detections(), show_labels=False, show_scores=False
    )
    assert rendered.size == (40, 30)


def test_detection_session_result_is_invalidated_after_image_change_or_clear() -> None:
    state = {
        "detection_current_fingerprint": "a",
        "detection_result_fingerprint": "a",
        "detection_result": object(),
        "detection_model_load_seconds": 1.0,
    }
    sync_detection_result_state(state, "b")
    assert "detection_result" not in state
    assert "detection_model_load_seconds" not in state
    state["detection_result"] = object()
    sync_detection_result_state(state, None)
    assert "detection_result" not in state


def test_public_demo_attribution_is_present_and_image_respects_shared_loader_limits():
    from neurovision.services.image_loader import load_public_demo_image

    demo = load_public_demo_image()
    assert demo.rgb.shape == (960, 1280, 3)
    attribution = Path(__file__).resolve().parents[2] / "assets/demo/ATTRIBUTION.md"
    assert "Doriguzzi" in attribution.read_text(encoding="utf-8")
    assert "CC BY 4.0" in attribution.read_text(encoding="utf-8")


def test_detection_model_import_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neurovision.services import detection_model

    def fail_import() -> None:
        raise DetectionModelLoadError("operador indisponível")

    monkeypatch.setattr(detection_model, "_detector_symbols", fail_import)
    with pytest.raises(DetectionModelLoadError, match="operador indisponível"):
        detection_model.load_detection_model.clear()
        detection_model.load_detection_model()
    detection_model.load_detection_model.clear()
