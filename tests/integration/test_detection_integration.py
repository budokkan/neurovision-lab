from pathlib import Path

import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest

from neurovision.core.object_detection import detect_objects
from neurovision.services.detection_model import (
    load_detection_model,
)
from neurovision.services.image_loader import load_public_demo_image

pytestmark = pytest.mark.integration


def test_official_ssdlite_detects_dog_in_licensed_photograph_on_cpu() -> None:
    bundle = load_detection_model()
    assert bundle.weights_name.endswith("COCO_V1")
    assert bundle.parameters == 3_440_060
    assert bundle.class_count == 80
    assert bundle.weights_path.is_file()
    assert bundle.model.training is False
    assert next(bundle.model.parameters()).device.type == "cpu"
    assert torch.cuda.is_available() is False

    image = load_public_demo_image().rgb
    result = detect_objects(
        image,
        model=bundle.model,
        transform=bundle.transform,
        labels=bundle.weights.meta["categories"],
        model_name=bundle.model_name,
        weights_name=bundle.weights_name,
    )
    assert result.image_width == image.shape[1]
    assert result.image_height == image.shape[0]
    assert result.detections
    dog = next(item for item in result.detections if item.label == "dog")
    assert dog.score > 0.5
    assert len(dog.box.xyxy) == 4
    assert np.isfinite(dog.box.xyxy).all()
    assert 0 <= dog.box.x_min < dog.box.x_max <= image.shape[1]
    assert 0 <= dog.box.y_min < dog.box.y_max <= image.shape[0]
    assert 0 <= dog.score <= 1
    assert bundle.weights.meta["categories"][dog.category_id] == "dog"


def test_streamlit_detection_page_loads_on_demand_and_renders_real_result() -> None:
    root = Path(__file__).resolve().parents[2]
    app_test = AppTest.from_file(str(root / "app.py")).run()
    app_test.radio[0].set_value("04 · Detecção de objetos").run(timeout=30)
    assert not app_test.exception
    assert "detection_result" not in app_test.session_state
    button = next(
        item
        for item in app_test.button
        if item.label == "Detectar objetos com SSDLite320"
    )
    button.click().run(timeout=90)
    assert not app_test.exception
    result = app_test.session_state["detection_result"]
    assert any(item.label == "dog" and item.score > 0.5 for item in result.detections)
    assert any("Resultados do modelo" in item.label for item in app_test.metric)
    assert any(
        item.label == "Baixar resultados estruturados (JSON)"
        for item in app_test.get("download_button")
    )
