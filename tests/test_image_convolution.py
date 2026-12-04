"""Casos matemáticos conhecidos para o módulo de convolução."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from neurovision.core.config import MODULES
from neurovision.core.convolution import (
    ASYMMETRIC_KERNEL,
    MAX_DIDACTIC_OPERATIONS,
    PREDEFINED_FILTERS,
    apply_filter,
    correlate_reference,
    filter_optimized,
    gradient_magnitude,
    normalize_kernel,
    output_shape,
    relu,
    step_by_step,
    validate_image,
    validate_kernel,
    visualize_diverging,
    visualize_response,
)


def test_identity_average_gaussian_and_sharpen_have_known_values() -> None:
    image = np.arange(1, 10, dtype=np.float64).reshape(3, 3)
    identity = apply_filter(image, PREDEFINED_FILTERS["Identidade"].kernel)
    average = apply_filter(image, PREDEFINED_FILTERS["Desfoque médio"].kernel)
    gaussian = apply_filter(image, PREDEFINED_FILTERS["Desfoque gaussiano"].kernel)
    sharpen = apply_filter(image, PREDEFINED_FILTERS["Realce de nitidez"].kernel)

    assert identity.item() == 5
    assert average.item() == 5
    assert gaussian.item() == 5
    assert sharpen.item() == 5


def test_sobel_x_y_and_laplacian_use_documented_sign_convention() -> None:
    horizontal_ramp = np.tile(np.array([0, 1, 2], dtype=float), (3, 1))
    vertical_ramp = np.tile(np.array([0, 1, 2], dtype=float)[:, None], (1, 3))
    gx = apply_filter(horizontal_ramp, PREDEFINED_FILTERS["Sobel X"].kernel)
    gy = apply_filter(vertical_ramp, PREDEFINED_FILTERS["Sobel Y"].kernel)
    impulse = np.zeros((3, 3), dtype=float)
    impulse[1, 1] = 1
    laplacian = apply_filter(impulse, PREDEFINED_FILTERS["Laplaciano"].kernel)

    assert gx.item() == 8
    assert gy.item() == 8
    assert laplacian.item() == 4


def test_custom_kernel_normalization_and_zero_sum_validation() -> None:
    custom = np.ones((3, 3), dtype=np.float64)
    normalized = normalize_kernel(custom)
    assert normalized.sum() == pytest.approx(1.0)
    assert normalized[0, 0] == pytest.approx(1 / 9)
    tiny_nonzero_sum = np.zeros((3, 3))
    tiny_nonzero_sum[0, 0] = 1e-15
    assert normalize_kernel(tiny_nonzero_sum)[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="soma é zero"):
        normalize_kernel(PREDEFINED_FILTERS["Sobel X"].kernel)
    with pytest.raises(ValueError, match="soma é zero"):
        normalize_kernel(np.zeros((3, 3)))


def test_convolution_flips_asymmetric_kernel_and_differs_from_correlation() -> None:
    image = np.arange(1, 26, dtype=float).reshape(5, 5)
    correlation = apply_filter(
        image, ASYMMETRIC_KERNEL, padding="valid", operation="Correlação cruzada"
    )
    convolution = apply_filter(
        image, ASYMMETRIC_KERNEL, padding="valid", operation="Convolução"
    )
    assert not np.array_equal(correlation, convolution)
    assert np.array_equal(
        convolution,
        correlate_reference(image, np.flip(ASYMMETRIC_KERNEL), padding="valid"),
    )


@pytest.mark.parametrize(
    ("padding", "expected"),
    [
        ("valid", np.array([[45.0]])),
        (
            "zero",
            np.array([[12.0, 21.0, 16.0], [27.0, 45.0, 33.0], [24.0, 39.0, 28.0]]),
        ),
        (
            "replicate",
            np.array([[21.0, 27.0, 33.0], [39.0, 45.0, 51.0], [57.0, 63.0, 69.0]]),
        ),
        (
            "reflect",
            np.array([[33.0, 36.0, 39.0], [42.0, 45.0, 48.0], [51.0, 54.0, 57.0]]),
        ),
    ],
)
def test_padding_values_are_applied_as_defined(
    padding: str, expected: np.ndarray
) -> None:
    image = np.arange(1, 10, dtype=float).reshape(3, 3)
    kernel = np.ones((3, 3), dtype=float)
    result = filter_optimized(image, kernel, padding=padding)  # type: ignore[arg-type]
    assert np.array_equal(result, expected)


def test_stride_and_output_dimensions_follow_formula_on_both_axes() -> None:
    image = np.arange(8 * 11, dtype=float).reshape(8, 11)
    assert output_shape(image.shape, 3, "valid", 2) == (3, 5)
    assert output_shape(image.shape, 3, "zero", 1) == (8, 11)
    result = filter_optimized(image, np.ones((3, 3)), padding="valid", stride=3)
    assert result.shape == (2, 3)


def test_small_images_invalid_values_and_invalid_configurations_are_rejected() -> None:
    with pytest.raises(ValueError, match="menor que o kernel"):
        filter_optimized(np.ones((2, 3)), np.ones((5, 5)))
    with pytest.raises(ValueError, match="stride"):
        filter_optimized(np.ones((5, 5)), np.ones((3, 3)), stride=4)
    with pytest.raises(ValueError, match="finitos"):
        validate_kernel(np.array([[np.nan] * 3] * 3))
    with pytest.raises(ValueError, match="finitos"):
        validate_image(np.array([[np.inf]]))
    with pytest.raises(ValueError, match="quadrada"):
        validate_kernel(np.ones((3, 5)))
    with pytest.raises(ValueError, match="soma é zero"):
        normalize_kernel(np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]]))


def test_float_responses_preserve_negatives_and_prevent_uint8_overflow() -> None:
    image = np.array([[0, 0, 255], [0, 0, 255], [0, 0, 255]], dtype=np.uint8)
    result = filter_optimized(image, PREDEFINED_FILTERS["Sobel X"].kernel)
    assert result.dtype == np.float64
    assert result.item() == 1020
    falling = np.flip(image, axis=1)
    negative = filter_optimized(falling, PREDEFINED_FILTERS["Sobel X"].kernel)
    assert negative.item() == -1020


def test_visualization_handles_minmax_constant_magnitude_and_diverging() -> None:
    constant = np.full((2, 2), -4.5)
    assert not visualize_response(constant, "Min-max").any()
    assert visualize_response(
        np.array([-10.0, 0.0, 10.0]), "Magnitude absoluta"
    ).tolist() == [255, 0, 255]
    diverging = visualize_diverging(np.array([[-1.0, 0.0, 1.0]]))
    assert diverging.shape == (1, 3, 3)
    assert diverging[0, 0, 2] > diverging[0, 0, 0]
    assert diverging[0, 2, 0] > diverging[0, 2, 2]
    assert visualize_response(np.full((2, 2), 300.0), "Clipping 0–255").max() == 255


def test_gradient_magnitude_and_relu_match_known_values() -> None:
    image = np.tile(np.array([0, 1, 2], dtype=float), (3, 1))
    gx, gy, magnitude = gradient_magnitude(image)
    assert gx.shape == gy.shape == magnitude.shape == image.shape
    assert gx[1, 1] == 8
    assert gy[1, 1] == 0
    assert magnitude[1, 1] == 8
    assert np.array_equal(relu(np.array([-4, 0, 2.5])), [0, 0, 2.5])


def test_reference_optimized_equivalence_for_operations_padding_and_stride() -> None:
    rng = np.random.default_rng(17)
    image = rng.normal(size=(12, 10))
    kernel = rng.normal(size=(5, 5))
    for padding in ("valid", "zero", "replicate", "reflect"):
        for operation in ("Convolução", "Correlação cruzada"):
            reference = apply_filter(
                image,
                kernel,
                operation=operation,
                padding=padding,
                stride=2,
                implementation="reference",
            )
            optimized = apply_filter(
                image, kernel, operation=operation, padding=padding, stride=2
            )
            np.testing.assert_allclose(optimized, reference, rtol=1e-12, atol=1e-12)


def test_step_by_step_matches_full_result_and_exposes_padding_values() -> None:
    image = np.arange(1, 26, dtype=float).reshape(5, 5)
    kernel = ASYMMETRIC_KERNEL
    for padding in ("valid", "zero", "replicate", "reflect"):
        for operation in ("Convolução", "Correlação cruzada"):
            output = apply_filter(
                image,
                kernel,
                operation=operation,
                padding=padding,
                implementation="reference",
            )
            detail = step_by_step(
                image, kernel, 0, 0, operation=operation, padding=padding
            )
            assert detail["raw"] == pytest.approx(output[0, 0])
            assert np.array_equal(
                detail["products"], detail["region"] * detail["kernel"]
            )
    zero_detail = step_by_step(np.ones((3, 3)), np.ones((3, 3)), 0, 0, padding="zero")
    assert (zero_detail["region"] == 0).sum() == 5


def test_didactic_calculation_has_operation_limit() -> None:
    image = np.ones((210, 210))
    with pytest.raises(ValueError, match="1 milhão"):
        correlate_reference(image, np.ones((5, 5)))
    assert MAX_DIDACTIC_OPERATIONS == 1_000_000


def test_navigation_marks_only_modules_one_and_two_as_implemented() -> None:
    assert [module.status for module in MODULES] == [
        "Implementado",
        "Implementado",
        "Em desenvolvimento",
        "Em desenvolvimento",
        "Em desenvolvimento",
        "Em desenvolvimento",
    ]


def test_streamlit_module_two_renders_tabs_and_editor() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    app_test = AppTest.from_file(str(root / "app.py")).run()
    app_test.radio[0].set_value("02 · Convolução e filtros de imagens")
    app_test.run(timeout=30)
    assert not app_test.exception
    assert len(app_test.tabs) == 7
    app_test.session_state["image_convolution_tabs"] = "Editor de kernel"
    app_test.run(timeout=30)
    assert any("Editor interativo" in item.value for item in app_test.subheader)
    assert len(app_test.number_input) == 9
    app_test.session_state["image_convolution_tabs"] = "Filtros de imagens"
    app_test.run(timeout=30)
    assert not app_test.exception
    assert any(item.label == "Tempo de processamento" for item in app_test.metric)
