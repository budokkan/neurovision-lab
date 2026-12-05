"""Testes numéricos e de segurança para o módulo de representação."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from neurovision.core.image_processing import (
    colorize_channel,
    extract_region,
    generate_demo_images,
    grayscale_luma_bt601,
    grayscale_mean,
    histogram_statistics,
    image_info,
    pixel_rgb,
    quantize_rgb,
    rgb_to_hex,
    split_rgb_channels,
)
from neurovision.services.image_loader import (
    MAX_FILE_BYTES,
    ImageLoadError,
    load_demo_image,
    load_uploaded_image,
)


def encode_image(image: Image.Image, image_format: str = "PNG") -> bytes:
    """Codifica uma imagem Pillow em memória para testes de upload."""
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def test_demo_images_are_local_rgb_matrices_with_expected_patterns() -> None:
    demos = generate_demo_images(width=16, height=12)

    assert set(demos) == {
        "Gradiente RGB",
        "Formas geométricas",
        "Tabuleiro quadriculado",
        "Gradiente em escala de cinza",
    }
    assert all(image.shape == (12, 16, 3) for image in demos.values())
    assert all(image.dtype == np.uint8 for image in demos.values())
    assert np.array_equal(
        demos["Gradiente em escala de cinza"][:, :, 0],
        demos["Gradiente em escala de cinza"][:, :, 2],
    )
    assert load_demo_image("Gradiente RGB").original_file_size is None
    with pytest.raises(ValueError):
        generate_demo_images(width=0)


def test_upload_normalizes_grayscale_and_transparent_images_to_rgb() -> None:
    gray = Image.fromarray(np.array([[0, 127], [200, 255]], dtype=np.uint8), mode="L")
    loaded_gray = load_uploaded_image(encode_image(gray), "gray.png", "image/png")
    assert loaded_gray.rgb.shape == (2, 2, 3)
    assert np.array_equal(loaded_gray.rgb[:, :, 0], loaded_gray.rgb[:, :, 1])

    rgba = Image.new("RGBA", (2, 1))
    rgba.putdata([(255, 0, 0, 255), (0, 0, 0, 0)])
    loaded_alpha = load_uploaded_image(encode_image(rgba), "alpha.png", "image/png")
    assert tuple(loaded_alpha.rgb[0, 0]) == (255, 0, 0)
    assert tuple(loaded_alpha.rgb[0, 1]) == (255, 255, 255)
    assert loaded_alpha.original_file_size == len(encode_image(rgba))


def test_upload_applies_exif_orientation_and_accepts_jpeg() -> None:
    source = Image.new("RGB", (2, 3), color=(30, 80, 120))
    exif = Image.Exif()
    exif[274] = 6
    oriented = BytesIO()
    source.save(oriented, format="JPEG", exif=exif)

    loaded = load_uploaded_image(oriented.getvalue(), "rotated.jpg", "image/jpeg")
    assert loaded.source_format == "JPEG"
    assert loaded.rgb.shape == (2, 3, 3)


def test_upload_rejects_filename_extension_that_disagrees_with_image() -> None:
    png = encode_image(Image.new("RGB", (2, 2)), "PNG")
    jpeg = encode_image(Image.new("RGB", (2, 2)), "JPEG")

    with pytest.raises(ImageLoadError, match="extensão.*formato"):
        load_uploaded_image(png, "photo.jpg", "image/png")
    with pytest.raises(ImageLoadError, match="extensão.*formato"):
        load_uploaded_image(jpeg, "photo.png", "image/jpeg")


@pytest.mark.parametrize(
    ("data", "filename", "content_type", "message"),
    [
        (b"", "empty.png", "image/png", "vazio"),
        (b"not an image", "broken.png", "image/png", "(?i)não foi possível"),
        (b"anything", "wrong.txt", "text/plain", "não foi identificado"),
    ],
)
def test_upload_rejects_empty_invalid_and_non_image_content(
    data: bytes, filename: str, content_type: str, message: str
) -> None:
    with pytest.raises(ImageLoadError, match=message):
        load_uploaded_image(data, filename, content_type)


def test_upload_enforces_file_dimension_and_pixel_limits() -> None:
    with pytest.raises(ImageLoadError, match="12 MiB"):
        load_uploaded_image(b"x" * (MAX_FILE_BYTES + 1), "large.png")

    wide = encode_image(Image.new("RGB", (8193, 1)))
    with pytest.raises(ImageLoadError, match="8192"):
        load_uploaded_image(wide, "wide.png")

    too_many_pixels = encode_image(Image.new("RGB", (2900, 2800)))
    with pytest.raises(ImageLoadError, match="8 milhões"):
        load_uploaded_image(too_many_pixels, "many_pixels.png")


def test_image_information_uses_rgb8_memory_formula() -> None:
    image = np.array(
        [[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]],
        dtype=np.uint8,
    )
    info = image_info(image)

    assert info.width == 2
    assert info.height == 2
    assert info.resolution == "2 × 2 pixels"
    assert info.pixel_count == 4
    assert info.channels == 3
    assert info.dtype == "uint8"
    assert info.value_range == (10, 120)
    assert info.raw_bytes == 2 * 2 * 3


def test_pixel_coordinates_and_hex_conversion() -> None:
    image = np.array([[[1, 2, 3], [250, 128, 0]]], dtype=np.uint8)
    assert pixel_rgb(image, 1, 0) == (250, 128, 0)
    assert rgb_to_hex(250, 128, 0) == "#FA8000"
    with pytest.raises(IndexError):
        pixel_rgb(image, 2, 0)
    with pytest.raises(IndexError):
        pixel_rgb(image, 0, -1)
    with pytest.raises(ValueError):
        rgb_to_hex(256, 0, 0)
    with pytest.raises(TypeError):
        rgb_to_hex(1.5, 0, 0)


def test_channel_split_and_colorization_preserve_channel_positions() -> None:
    image = np.array([[[5, 80, 240]]], dtype=np.uint8)
    red, green, blue = split_rgb_channels(image)

    assert (int(red[0, 0]), int(green[0, 0]), int(blue[0, 0])) == (5, 80, 240)
    assert tuple(colorize_channel(green, 1)[0, 0]) == (0, 80, 0)
    assert tuple(image[0, 0]) == (5, 80, 240)


def test_grayscale_methods_match_known_values_and_use_safe_rounding() -> None:
    image = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]],
        dtype=np.uint8,
    )

    assert grayscale_mean(image).tolist() == [[85, 85, 85, 255]]
    assert grayscale_luma_bt601(image).tolist() == [[76, 150, 29, 255]]
    tie_values = np.array([[[0, 1, 1], [0, 0, 1]]], dtype=np.uint8)
    assert grayscale_mean(tie_values).tolist() == [[1, 0]]


def test_grayscale_handles_single_pixel_without_uint8_overflow() -> None:
    white = np.full((1, 1, 3), 255, dtype=np.uint8)
    assert grayscale_mean(white).tolist() == [[255]]
    assert grayscale_luma_bt601(white).tolist() == [[255]]


def test_region_extraction_shifts_at_borders_and_handles_tiny_images() -> None:
    image = np.arange(5 * 5 * 3, dtype=np.uint8).reshape(5, 5, 3)
    top, left, region = extract_region(image, 0, 0, 3)
    assert (top, left) == (0, 0)
    assert region.shape == (3, 3, 3)
    assert np.array_equal(region, image[:3, :3])

    top, left, region = extract_region(image, 4, 4, 3)
    assert (top, left) == (2, 2)
    assert np.array_equal(region, image[2:5, 2:5])

    single = np.array([[[7, 8, 9]]], dtype=np.uint8)
    _, _, region = extract_region(single, 0, 0, 9)
    assert region.shape == (1, 1, 3)
    with pytest.raises(IndexError):
        extract_region(single, 1, 0, 3)
    with pytest.raises(ValueError):
        extract_region(single, 0, 0, 0)


def test_histogram_has_256_bins_correct_statistics_and_pixel_sum() -> None:
    channel = np.array([[0, 1, 1], [255, 10, 10]], dtype=np.uint8)
    stats = histogram_statistics(channel)

    assert stats.histogram.shape == (256,)
    assert stats.histogram.sum() == channel.size
    assert stats.histogram[0] == 1
    assert stats.histogram[1] == 2
    assert stats.histogram[10] == 2
    assert stats.histogram[255] == 1
    assert stats.mean == pytest.approx(channel.mean())
    assert stats.standard_deviation == pytest.approx(channel.std())
    assert stats.minimum == 0
    assert stats.maximum == 255


def test_quantization_has_expected_levels_and_preserves_eight_bit_values() -> None:
    image = np.array([[[0, 85, 128], [170, 200, 255]]], dtype=np.uint8)
    one_bit = quantize_rgb(image, 1)
    assert one_bit.tolist() == [[[0, 0, 255], [255, 255, 255]]]

    eight_bit = quantize_rgb(image, 8)
    assert np.array_equal(eight_bit, image)
    assert eight_bit is not image
    with pytest.raises(ValueError):
        quantize_rgb(image, 0)
    with pytest.raises(ValueError):
        quantize_rgb(image, 9)


def test_gray_image_and_one_by_one_rgb_are_supported() -> None:
    one_pixel = np.array([[[12, 34, 56]]], dtype=np.uint8)
    assert image_info(one_pixel).pixel_count == 1
    assert pixel_rgb(one_pixel, 0, 0) == (12, 34, 56)
    gray_rgb = np.array([[[90, 90, 90], [180, 180, 180]]], dtype=np.uint8)
    assert grayscale_mean(gray_rgb).tolist() == [[90, 180]]
