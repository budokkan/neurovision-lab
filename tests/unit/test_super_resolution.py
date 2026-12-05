"""Testes matemáticos, determinísticos e de limites para o módulo 06."""

import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from neurovision.core.super_resolution import (
    MAX_OUTPUT_PIXELS,
    bilinear_demo,
    controlled_experiment,
    mse_psnr,
    nearest_neighbor_demo,
    pixel_shuffle_demo,
    resize_rgb,
    validate_output_size,
)
from neurovision.modules.image_super_resolution import (
    _comparison_png,
    _evaluation_metadata,
    _png_bytes,
)


def test_nearest_neighbor_demo_selects_pixel_and_forms_blocks() -> None:
    result = nearest_neighbor_demo()
    assert result["selected_value"] == 10
    np.testing.assert_array_equal(
        result["enlarged"],
        [[10, 10, 20, 20], [10, 10, 20, 20], [30, 30, 40, 40], [30, 30, 40, 40]],
    )


def test_bilinear_demo_reports_weighted_sum() -> None:
    result = bilinear_demo(0.25, 0.75)
    assert result["weights"].sum() == pytest.approx(1.0)
    assert result["value"] == pytest.approx(80.0)
    with pytest.raises(ValueError, match="entre 0 e 1"):
        bilinear_demo(1.2, 0.5)


def test_pixel_shuffle_demo_matches_expected_rearrangement() -> None:
    result = pixel_shuffle_demo()
    assert result["input"].shape == (1, 4, 2, 2)
    assert result["output"].shape == (1, 1, 4, 4)
    np.testing.assert_array_equal(
        result["output"][0, 0],
        [[0, 4, 1, 5], [8, 12, 9, 13], [2, 6, 3, 7], [10, 14, 11, 15]],
    )


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("vizinho mais próximo", (4, 4)),
        ("bilinear", (4, 4)),
        ("bicúbica", (4, 4)),
    ],
)
def test_classic_methods_return_same_factor_two_dimensions(method, expected) -> None:
    image = np.array(
        [[[0, 20, 40], [100, 120, 140]], [[200, 220, 240], [255, 240, 220]]],
        dtype=np.uint8,
    )
    output = resize_rgb(image, method)
    assert output.shape[:2] == expected
    assert output.dtype == np.uint8


def test_output_limit_is_checked_before_processing() -> None:
    image = np.zeros((1501, 1000, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="6 milhões"):
        validate_output_size(image)
    with pytest.raises(ValueError, match="fator 2"):
        validate_output_size(np.zeros((2, 2, 3), dtype=np.uint8), factor=3)
    assert MAX_OUTPUT_PIXELS == 6_000_000


def test_mse_psnr_known_values_and_dimension_validation() -> None:
    reference = np.zeros((2, 2, 3), dtype=np.uint8)
    same = mse_psnr(reference, reference.copy())
    assert same["mse"] == 0
    assert np.isinf(same["psnr_db"])
    one = np.ones_like(reference)
    different = mse_psnr(reference, one)
    assert different["mse"] == 1
    assert different["psnr_db"] == pytest.approx(10 * np.log10(255**2))
    with pytest.raises(ValueError, match="mesmas dimensões"):
        mse_psnr(reference, np.zeros((3, 2, 3), dtype=np.uint8))


def test_controlled_experiment_uses_common_reference_and_dimensions() -> None:
    reference = np.zeros((8, 10, 3), dtype=np.uint8)
    reference[:, 5:] = 255
    result = controlled_experiment(
        reference, lambda image: resize_rgb(image, "bilinear")
    )
    assert result.reference.shape == (8, 10, 3)
    assert result.low_resolution.shape == (4, 5, 3)
    assert set(result.outputs) == {
        "Vizinho mais próximo",
        "Bilinear",
        "Bicúbica",
        "ESPCN",
    }
    assert all(
        image.shape == result.reference.shape for image in result.outputs.values()
    )
    assert set(result.metrics) == set(result.outputs)


def test_controlled_experiment_crops_non_divisible_reference() -> None:
    reference = np.zeros((9, 11, 3), dtype=np.uint8)
    result = controlled_experiment(
        reference, lambda image: resize_rgb(image, "bilinear")
    )
    assert result.reference.shape == (8, 10, 3)


def test_png_exports_are_decodable_and_contact_sheet_has_labels_area() -> None:
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    exported = Image.open(BytesIO(_png_bytes(image)))
    assert exported.format == "PNG"
    assert exported.size == (6, 4)
    sheet = Image.open(BytesIO(_comparison_png({"entrada": image})))
    assert sheet.format == "PNG"
    assert sheet.width == 1536
    assert sheet.height == 544


def test_evaluation_json_metadata_encodes_infinite_psnr_as_null() -> None:
    reference = np.zeros((4, 4, 3), dtype=np.uint8)
    result = controlled_experiment(
        reference, lambda image: np.zeros((4, 4, 3), dtype=np.uint8)
    )
    metadata = _evaluation_metadata(result, "test-sha")
    parsed = json.loads(json.dumps(metadata, allow_nan=False))
    assert parsed["methods"]["ESPCN"]["psnr_db"] is None
    assert parsed["methods"]["ESPCN"]["psnr_infinite"] is True
