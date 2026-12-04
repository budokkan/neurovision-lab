"""Integração real offline com checkpoints oficiais se já pré-baixados."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from neurovision.core.classification import classify_image
from neurovision.services.classification_model import (
    TORCH_HOME,
    load_classifier_model,
)

pytestmark = pytest.mark.integration


def test_official_mobilenet_v3_small_inference_on_cpu() -> None:
    from torchvision.models import MobileNet_V3_Small_Weights

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    path = TORCH_HOME / "checkpoints" / Path(weights.url).name
    if not path.is_file():
        pytest.skip(
            "Pesos oficiais ausentes; execute scripts/download_models.py para "
            "rodar a integração real. O teste unitário não requer rede."
        )

    bundle = load_classifier_model()
    assert bundle.weights_name.endswith("IMAGENET1K_V1")
    assert bundle.model.training is False
    assert next(bundle.model.parameters()).device.type == "cpu"
    assert bundle.classes == 1000
    assert bundle.parameters == 2_542_856
    assert bundle.weights_path.is_file()

    pixels = np.zeros((320, 480, 3), dtype=np.uint8)
    pixels[40:280, 120:360] = (220, 145, 40)
    image = Image.fromarray(pixels, mode="RGB")
    result = classify_image(
        image,
        model=bundle.model,
        transform=bundle.transform,
        labels=bundle.labels,
    )

    assert result.input_shape == (1, 3, 224, 224)
    assert len(result.logits) == 1000
    assert len(result.probabilities) == 1000
    assert np.isfinite(result.logits).all()
    assert np.isfinite(result.probabilities).all()
    assert sum(result.probabilities) == pytest.approx(1.0, abs=1e-6)
    assert len(result.predictions) == 5
    assert [p.probability for p in result.predictions] == sorted(
        (p.probability for p in result.predictions), reverse=True
    )
    assert all(bundle.labels[p.index] == p.label for p in result.predictions)
    assert torch.cuda.is_available() is False


def test_streamlit_real_classification_and_result_invalidation() -> None:
    root = Path(__file__).resolve().parents[2]
    image_data = BytesIO()
    Image.new("RGB", (160, 120), (110, 55, 190)).save(image_data, format="PNG")
    first = ("test-pattern.png", image_data.getvalue(), "image/png")
    app_test = AppTest.from_file(str(root / "app.py")).run()
    app_test.radio[0].set_value("03 · Classificação de imagens com IA").run(timeout=30)
    app_test.file_uploader[0].set_value(first).run(timeout=30)
    app_test.session_state["image_classification_tabs"] = "Classificação"
    app_test.run(timeout=30)
    button = next(
        item
        for item in app_test.button
        if item.label == "Classificar imagem com MobileNetV3 Small"
    )
    button.click().run(timeout=60)

    assert not app_test.exception
    assert "classification_result" in app_test.session_state
    assert any("Carregamento inicial" in item.label for item in app_test.metric)
    assert any("Inferência CPU" in item.label for item in app_test.metric)
    assert app_test.session_state["classification_result"].input_shape == (
        1,
        3,
        224,
        224,
    )

    changed = BytesIO()
    Image.new("RGB", (160, 120), (20, 210, 80)).save(changed, format="PNG")
    app_test.file_uploader[0].set_value(
        ("changed-pattern.png", changed.getvalue(), "image/png")
    ).run(timeout=30)
    assert "classification_result" not in app_test.session_state
