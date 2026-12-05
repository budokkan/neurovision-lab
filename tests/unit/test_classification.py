"""Testes unitários sem baixar ou depender dos pesos MobileNet."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest
from torchvision.models import MobileNet_V3_Small_Weights

from neurovision.core.classification import (
    classify_image,
    image_fingerprint,
    postprocess_logits,
    prepare_image,
    sync_image_result_state,
)
from neurovision.core.config import MODULES


def test_torch_torchvision_cpu_compatibility_and_weight_metadata() -> None:
    import torchvision

    assert torch.__version__.startswith("2.14.")
    assert torchvision.__version__.startswith("0.29.")
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    assert weights.meta["num_params"] == 2_542_856
    assert len(weights.meta["categories"]) == 1000
    assert weights.meta["_file_size"] == pytest.approx(9.829)
    assert weights.url.startswith("https://download.pytorch.org/models/")


def test_official_preprocess_exposes_resize_crop_tensor_and_normalization() -> None:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    source = Image.new("RGB", (640, 480), (24, 90, 170))
    trace = prepare_image(source, weights.transforms())

    assert trace.original_size == (640, 480)
    assert trace.resize_size == (256,)
    assert trace.cropped.size == (224, 224)
    assert tuple(trace.rgb_tensor.shape) == (3, 224, 224)
    assert tuple(trace.normalized_tensor.shape) == (3, 224, 224)
    assert tuple(trace.batched_tensor.shape) == (1, 3, 224, 224)
    assert trace.mean == pytest.approx((0.485, 0.456, 0.406))
    assert trace.std == pytest.approx((0.229, 0.224, 0.225))
    assert float(trace.rgb_tensor.min()) >= 0
    assert float(trace.rgb_tensor.max()) <= 1
    assert float(trace.normalized_tensor[0, 0, 0]) == pytest.approx(
        (24 / 255 - trace.mean[0]) / trace.std[0], abs=0.02
    )


def test_softmax_is_finite_sums_to_one_and_top_five_are_sorted_and_labeled() -> None:
    logits = torch.linspace(-10, 10, 1000, dtype=torch.float32).reshape(1, 1000)
    labels = [f"class-{index}" for index in range(1000)]
    raw_logits, probabilities, top = postprocess_logits(logits, labels)

    assert len(raw_logits) == len(probabilities) == 1000
    assert all(np.isfinite(probabilities))
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-12)
    assert len(top) == 5
    assert [prediction.index for prediction in top] == [999, 998, 997, 996, 995]
    assert [prediction.label for prediction in top] == [
        labels[index] for index in range(999, 994, -1)
    ]
    assert [p.probability for p in top] == sorted(
        (p.probability for p in top), reverse=True
    )


def test_softmax_handles_large_logits_and_rejects_invalid_shapes_or_values() -> None:
    logits = torch.tensor([[10_000.0, 9_999.0, -10_000.0]])
    _, probabilities, top = postprocess_logits(logits, ["a", "b", "c"], top_k=3)
    assert all(np.isfinite(probabilities))
    assert sum(probabilities) == pytest.approx(1)
    assert top[0].label == "a"
    with pytest.raises(ValueError, match="forma 1"):
        postprocess_logits(torch.ones(3), ["a", "b", "c"])
    with pytest.raises(ValueError, match="quantidade de rótulos"):
        postprocess_logits(torch.ones((1, 2)), ["a"])
    with pytest.raises(ValueError, match="finitos"):
        postprocess_logits(torch.tensor([[float("inf")]]), ["a"], top_k=1)
    with pytest.raises(ValueError, match="top_k"):
        postprocess_logits(torch.ones((1, 2)), ["a", "b"], top_k=3)
    with pytest.raises(TypeError, match="torch.Tensor"):
        postprocess_logits([[1.0]], ["a"])


def test_classify_image_runs_eval_forward_and_returns_real_logits() -> None:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1

    class FixedLogitModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_shape: tuple[int, ...] | None = None
            self.was_eval = False

        def eval(self):
            self.was_eval = True
            return super().eval()

        def forward(self, tensor: torch.Tensor) -> torch.Tensor:
            self.seen_shape = tuple(tensor.shape)
            output = torch.zeros((1, 1000), dtype=torch.float32)
            output[0, 17] = 8.0
            return output

    model = FixedLogitModel()
    result = classify_image(
        Image.new("RGB", (320, 240), (80, 40, 20)),
        model=model,
        transform=weights.transforms(),
        labels=weights.meta["categories"],
    )
    assert model.was_eval
    assert model.seen_shape == (1, 3, 224, 224)
    assert result.input_shape == model.seen_shape
    assert len(result.logits) == len(result.probabilities) == 1000
    assert result.predictions[0].index == 17
    assert result.predictions[0].label == weights.meta["categories"][17]
    assert sum(result.probabilities) == pytest.approx(1.0, abs=1e-12)
    assert result.inference_seconds >= 0
    assert result.preprocess_seconds >= 0
    assert result.postprocess_seconds >= 0


def test_prepare_image_rejects_invalid_input() -> None:
    transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    with pytest.raises(TypeError, match="Pillow"):
        prepare_image(np.zeros((10, 10, 3)), transform)  # type: ignore[arg-type]


def test_image_fingerprint_changes_with_image_pixels_and_shape() -> None:
    first = np.zeros((3, 4, 3), dtype=np.uint8)
    changed = first.copy()
    changed[0, 0, 0] = 1
    reshaped = np.zeros((4, 3, 3), dtype=np.uint8)
    assert image_fingerprint(first) != image_fingerprint(changed)
    assert image_fingerprint(first) != image_fingerprint(reshaped)
    with pytest.raises(ValueError, match="RGB uint8"):
        image_fingerprint(first.astype(np.float32))


def test_session_result_is_invalidated_on_image_change_or_clear() -> None:
    old = np.zeros((4, 5, 3), dtype=np.uint8)
    new = old.copy()
    new[0, 0, 0] = 1
    state: dict[str, object] = {
        "classification_current_fingerprint": image_fingerprint(old),
        "classification_fingerprint": image_fingerprint(old),
        "classification_result": object(),
    }

    sync_image_result_state(state, image_fingerprint(old))
    assert "classification_result" in state
    sync_image_result_state(state, image_fingerprint(new))
    assert "classification_result" not in state
    assert state["classification_current_fingerprint"] == image_fingerprint(new)
    state["classification_result"] = object()
    sync_image_result_state(state, None)
    assert "classification_result" not in state
    assert "classification_current_fingerprint" not in state


def test_model_loader_reports_import_or_construction_failure(monkeypatch) -> None:
    from neurovision.services import classification_model

    classification_model.load_classifier_model.clear()

    def fail_symbols():
        raise classification_model.ModelLoadError("torch indisponível")

    monkeypatch.setattr(classification_model, "_model_symbols", fail_symbols)
    with pytest.raises(classification_model.ModelLoadError, match="indisponível"):
        classification_model.load_classifier_model()
    classification_model.load_classifier_model.clear()


def test_classification_module_renders_without_loading_model_and_navigation_works() -> (
    None
):
    root = Path(__file__).resolve().parents[2]
    app_test = AppTest.from_file(str(root / "app.py")).run()
    app_test.radio[0].set_value("03 · Classificação de imagens com IA")
    app_test.run(timeout=30)

    assert not app_test.exception
    assert len(app_test.tabs) == 7
    assert "classification_result" not in app_test.session_state
    assert MODULES[2].status == "Implementado"
    assert MODULES[3].status == "Implementado"
    assert MODULES[4].status == "Implementado"
    assert MODULES[5].status == "Em desenvolvimento"

    app_test.session_state["image_classification_tabs"] = "MobileNetV3"
    app_test.run(timeout=30)
    assert not app_test.exception
    assert any("Parâmetros" in metric.label for metric in app_test.metric)
    assert "classification_result" not in app_test.session_state
