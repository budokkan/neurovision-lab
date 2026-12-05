from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from neurovision.core.image_compositing import (
    alpha_composite_rgb,
    checkerboard,
    fit_background_cover,
    gradient_background,
    mask_alpha,
    preview_rgba_on_checkerboard,
    replace_background,
    rgba_foreground,
    selective_background_blur,
    solid_background,
)
from neurovision.core.segmentation import png_bytes


def test_alpha_compositing_handles_zero_one_and_intermediate_values():
    front = np.full((2, 2, 3), 200, dtype=np.uint8)
    back = np.full((2, 2, 3), 40, dtype=np.uint8)
    assert np.all(alpha_composite_rgb(front, back, 0.0) == 40)
    assert np.all(alpha_composite_rgb(front, back, 1.0) == 200)
    assert np.all(alpha_composite_rgb(front, back, 0.5) == 120)
    alpha = np.asarray([[0.0, 1.0], [0.5, 0.25]])
    result = alpha_composite_rgb(front, back, alpha)
    assert result[:, :, 0].tolist() == [[40, 200], [120, 80]]


@pytest.mark.parametrize(
    "alpha",
    [-0.1, 1.1, float("nan"), np.asarray([[0, 1, 2, 0]])],
)
def test_alpha_compositing_rejects_out_of_range_or_wrong_shape(alpha):
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        alpha_composite_rgb(image, image, alpha)


def test_mask_alpha_and_rgba_export_keep_transparency_channel():
    mask = np.asarray([[0, 255], [255, 0]], dtype=np.uint8)
    assert mask_alpha(mask, 0.5).tolist() == [[0.0, 0.5], [0.5, 0.0]]
    source = np.full((2, 2, 3), 100, dtype=np.uint8)
    rgba = rgba_foreground(source, mask)
    assert rgba.mode == "RGBA"
    assert np.asarray(rgba)[..., 3].tolist() == [[0, 255], [255, 0]]
    exported = Image.open(BytesIO(png_bytes(rgba)))
    assert exported.mode == "RGBA"
    assert np.asarray(exported)[0, 0, 3] == 0
    assert np.asarray(exported)[0, 1, 3] == 255


def test_rgba_checkerboard_preview_and_checker_dimensions():
    source = np.full((3, 4, 3), 80, dtype=np.uint8)
    rgba = rgba_foreground(source, np.zeros((3, 4), dtype=np.uint8))
    preview = preview_rgba_on_checkerboard(rgba)
    assert preview.mode == "RGB"
    assert preview.size == (4, 3)
    board = checkerboard((12, 8), cell_size=4)
    assert board.shape == (8, 12, 3)
    assert len(np.unique(board.reshape(-1, 3), axis=0)) == 2


def test_background_generation_and_cover_fit_preserve_aspect_without_distortion():
    solid = solid_background("#123456", (3, 2))
    assert solid.shape == (2, 3, 3)
    assert tuple(solid[0, 0]) == (18, 52, 86)
    gradient = gradient_background((0, 0, 0), (100, 150, 200), (2, 3))
    assert gradient.shape == (3, 2, 3)
    assert tuple(gradient[0, 0]) == (0, 0, 0)
    assert tuple(gradient[-1, 0]) == (100, 150, 200)
    wide = np.zeros((2, 4, 3), dtype=np.uint8)
    wide[:, :2] = (255, 0, 0)
    fitted = fit_background_cover(wide, (2, 2))
    assert fitted.shape == (2, 2, 3)
    assert tuple(fitted[0, 0]) == (255, 0, 0)
    assert tuple(fitted[0, 1]) == (0, 0, 0)


def test_background_replacement_and_feathered_mask():
    foreground = np.full((10, 10, 3), 200, dtype=np.uint8)
    background = np.full((10, 10, 3), 20, dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:8, 2:8] = 255
    result = replace_background(foreground, background, mask)
    assert np.all(result[0, 0] == 20)
    assert np.all(result[4, 4] == 200)
    feathered = replace_background(foreground, background, mask, feather_radius=1.0)
    assert np.all(feathered[4, 4] >= 199)
    assert np.any(feathered[0, 0] != result[0, 0])


def test_selective_blur_keeps_selected_foreground_and_blurs_background():
    image = np.zeros((31, 31, 3), dtype=np.uint8)
    image[15, 15] = (255, 255, 255)
    mask = np.zeros((31, 31), dtype=np.uint8)
    mask[14:17, 14:17] = 255
    result = selective_background_blur(image, mask, radius=4.0)
    assert np.array_equal(result[15, 15], image[15, 15])
    assert result[15, 11, 0] > 0
    assert not np.array_equal(result[15, 11], image[15, 11])


def test_background_helpers_reject_invalid_dimensions_and_mask_shapes():
    with pytest.raises(ValueError):
        solid_background("#000000", (0, 1))
    with pytest.raises(ValueError):
        gradient_background((0, 0, 0), (1, 1, 1), (1, 0))
    with pytest.raises(ValueError):
        fit_background_cover(np.zeros((2, 2, 3), dtype=np.uint8), (0, 2))
    with pytest.raises(ValueError):
        replace_background(
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((3, 3), dtype=np.uint8),
        )
