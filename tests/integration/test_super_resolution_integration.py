"""Inferência ESPCN real no checkpoint verificado e CPU local."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from neurovision.services.image_loader import load_public_demo_image
from neurovision.services.super_resolution_model import (
    WEIGHTS_PATH,
    load_super_resolution_model,
    upscale_espcn,
)

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.integration


def test_espcn_weights_load_and_infer_on_cpu() -> None:
    assert WEIGHTS_PATH.is_file(), (
        "Prepare o checkpoint com scripts/download_models.py --model super_resolution."
    )
    image = load_public_demo_image().rgb[:128, :128]
    bundle = load_super_resolution_model.__wrapped__()
    original_weights = WEIGHTS_PATH.read_bytes()
    adapted_graph = bundle.graph_path.read_bytes()
    from neurovision.services.super_resolution_model import _rewrite_graph_attribute

    restored_graph = _rewrite_graph_attribute(
        adapted_graph, b"blocksize", b"block_size"
    )
    assert restored_graph == original_weights
    output, metadata = upscale_espcn(image, bundle)
    assert output.shape == (256, 256, 3)
    assert output.dtype == np.uint8
    assert np.isfinite(output).all()
    assert metadata["input_tensor_shape"] == (1, 1, 128, 128)
    assert metadata["output_tensor_shape"] == (1, 1, 256, 256)
    assert metadata["input_min"] >= 0
    assert metadata["input_max"] <= 1


def test_super_resolution_page_renders_without_loading_model() -> None:
    app_test = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app_test.exception
    app_test.radio[0].set_value("06 · Super-resolução de imagens")
    app_test.run(timeout=20)
    assert not app_test.exception
    assert len(app_test.tabs) == 8
    assert "superres_ai" not in app_test.session_state
    app_test.radio("superres_source").set_value("Imagem gerada localmente")
    app_test.run(timeout=20)
    app_test.button("run_superres_ai").click().run(timeout=20)
    assert not app_test.exception
    assert app_test.session_state["superres_ai"].shape == (480, 640, 3)
    assert app_test.session_state["superres_ai_info"]["output_tensor_shape"] == (
        1,
        1,
        480,
        640,
    )
    assert app_test.download_button("superres_export_bilinear")
    assert app_test.download_button("superres_export_json")
    app_test.button("run_superres_eval").click().run(timeout=20)
    assert not app_test.exception
    assert set(app_test.session_state["superres_eval"].outputs) == {
        "Vizinho mais próximo",
        "Bilinear",
        "Bicúbica",
        "ESPCN",
    }
