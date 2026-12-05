from pathlib import Path

import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest

from neurovision.core.segmentation import segment_image, semantic_statistics
from neurovision.services.image_loader import load_public_demo_image
from neurovision.services.segmentation_model import load_segmentation_model

pytestmark = pytest.mark.integration


def test_official_lraspp_segments_licensed_dog_photo_on_cpu():
    bundle = load_segmentation_model()
    assert bundle.weights_name.endswith("COCO_WITH_VOC_LABELS_V1")
    assert bundle.parameters == 3_221_538
    assert len(bundle.categories) == 21
    assert bundle.model.training is False
    assert next(bundle.model.parameters()).device.type == "cpu"
    assert bundle.weights_path.is_file()
    assert torch.cuda.is_available() is False

    image = load_public_demo_image().rgb
    result = segment_image(
        image,
        model=bundle.model,
        transform=bundle.transform,
        categories=bundle.categories,
        model_name=bundle.model_name,
        weights_name=bundle.weights_name,
    )
    assert result.mask.shape == image.shape[:2]
    assert result.mask.dtype == np.uint8
    assert np.isfinite(result.mask).all()
    assert int(result.mask.max()) < len(bundle.categories)
    assert bundle.categories[12] == "dog"
    assert np.count_nonzero(result.mask == 12) > 0
    stats = semantic_statistics(result.mask, bundle.categories)
    assert stats["total_pixels"] == image.shape[0] * image.shape[1]
    assert sum(row["pixels"] for row in stats["by_class"]) == stats["total_pixels"]


def test_streamlit_segmentation_page_runs_real_model_and_exports():
    root = Path(__file__).resolve().parents[2]
    app_test = AppTest.from_file(str(root / "app.py")).run()
    app_test.radio[0].set_value("05 · Segmentação de imagens").run(timeout=30)
    assert not app_test.exception
    assert "segmentation_result" not in app_test.session_state
    button = next(
        element
        for element in app_test.button
        if element.label == "Segmentar imagem com LR-ASPP"
    )
    button.click().run(timeout=90)
    assert not app_test.exception
    result = app_test.session_state["segmentation_result"]
    assert result.mask.shape == (960, 1280)
    assert np.any(result.mask == 12)
    labels = [element.label for element in app_test.get("download_button")]
    assert "Baixar foreground transparente (PNG)" in labels
    assert any("Máscara colorida" in label for label in labels)
