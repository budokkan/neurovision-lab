"""Carregamento local, validado e seguro de imagens para a demonstração."""

import warnings
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from neurovision.core.image_processing import RGBImage, generate_demo_images

MAX_FILE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 8_000_000
MAX_IMAGE_DIMENSION = 8192
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
FORMAT_SUFFIXES = {
    "PNG": {".png"},
    "JPEG": {".jpg", ".jpeg"},
    "WEBP": {".webp"},
}
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class ImageLoadError(ValueError):
    """Erro de validação ou leitura de imagem fornecida pelo usuário."""


@dataclass(frozen=True)
class LoadedImage:
    """Imagem normalizada e metadados da entrada original."""

    rgb: RGBImage
    source_name: str
    source_format: str
    original_file_size: int | None


def _pil_to_rgb_array(image: Image.Image) -> RGBImage:
    """Corrige orientação, compõe transparência em branco e normaliza para RGB."""
    oriented = ImageOps.exif_transpose(image)
    rgba = oriented.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composed = Image.alpha_composite(background, rgba).convert("RGB")
    return np.asarray(composed, dtype=np.uint8).copy()


def load_uploaded_image(
    data: bytes, filename: str, content_type: str | None = None
) -> LoadedImage:
    """Valida e decodifica upload em memória, sem criar ou alterar arquivos.

    São aceitos PNG, JPEG e WebP estáticos, até 12 MiB e 8 milhões de pixels,
    com lado máximo de 8192 pixels. Quando houver alpha, o fundo branco opaco é
    composto antes da conversão RGB. A orientação EXIF é aplicada. Para imagens
    animadas, o Pillow fornece o primeiro quadro. A ordem final dos canais é RGB.
    """
    if not data:
        raise ImageLoadError("O arquivo enviado está vazio.")
    if len(data) > MAX_FILE_BYTES:
        raise ImageLoadError("O arquivo excede o limite de 12 MiB.")
    if content_type and not content_type.lower().startswith("image/"):
        raise ImageLoadError("O conteúdo enviado não foi identificado como imagem.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                source_format = (source.format or "").upper()
                if source_format not in ALLOWED_FORMATS:
                    raise ImageLoadError("Formato não permitido. Use PNG, JPG ou WEBP.")
                if Path(filename).suffix.lower() not in FORMAT_SUFFIXES[source_format]:
                    raise ImageLoadError(
                        "A extensão do arquivo não corresponde ao formato da imagem."
                    )
                width, height = source.size
                if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                    raise ImageLoadError(
                        "Cada dimensão deve ter no máximo 8192 pixels."
                    )
                if width * height > MAX_IMAGE_PIXELS:
                    raise ImageLoadError(
                        "A imagem excede o limite de 8 milhões de pixels."
                    )
                source.load()
                rgb = _pil_to_rgb_array(source)
    except ImageLoadError:
        raise
    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as error:
        raise ImageLoadError(
            "Não foi possível ler a imagem. Verifique o arquivo."
        ) from error

    return LoadedImage(
        rgb=rgb,
        source_name=filename,
        source_format=source_format,
        original_file_size=len(data),
    )


def load_demo_image(name: str) -> LoadedImage:
    """Gera e seleciona uma imagem de demonstração local."""
    demos = generate_demo_images()
    if name not in demos:
        raise ImageLoadError(f"Demonstração desconhecida: {name}.")
    return LoadedImage(
        rgb=demos[name],
        source_name=name,
        source_format="PNG (gerada localmente)",
        original_file_size=None,
    )


def load_public_demo_image() -> LoadedImage:
    """Carrega a fotografia pública licenciada incluída para validar detecção."""
    path = REPOSITORY_ROOT / "assets" / "demo" / "dog_by_the_pool_1280.jpg"
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ImageLoadError(
            "A imagem de demonstração licenciada não está disponível."
        ) from error
    return load_uploaded_image(data, path.name, "image/jpeg")
