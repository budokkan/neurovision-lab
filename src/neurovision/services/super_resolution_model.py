"""Checkpoint ESPCN verificado e inferência OpenCV DNN local em CPU."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import streamlit as st

from neurovision.core.super_resolution import RGBImage, _rgb8, validate_output_size
from neurovision.services.classification_model import TORCH_HOME

MODEL_NAME = "ESPCN x2 · luminância"
WEIGHTS_NAME = "TF-ESPCN export/ESPCN_x2.pb"
WEIGHTS_URL = (
    "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x2.pb"
)
WEIGHTS_SHA256 = "59f77351e1d7c0057bf6fe088b4a8a07e42c468c8c8aebb674a6b4ea1823221d"
WEIGHTS_SIZE = 86_446
WEIGHTS_PATH = TORCH_HOME / "checkpoints" / "neurovision-espcn-x2.pb"
OPENCV_GRAPH_PATH = TORCH_HOME / "checkpoints" / "neurovision-espcn-x2-opencv.pb"


class SuperResolutionModelLoadError(RuntimeError):
    """Falha de pesos, compatibilidade do grafo ou inferência ESPCN."""


@dataclass
class SuperResolutionModelBundle:
    net: Any
    weights_path: Path
    graph_path: Path
    weights_sha256: str
    load_seconds: float
    lock: threading.Lock


def _opencv_compatible_graph(data: bytes) -> bytes:
    """Renomeia o atributo TF `block_size` para o nome esperado pelo OpenCV.

    O export TensorFlow original continua intacto. A transformação recursiva
    recompõe os comprimentos protobuf dos nós e campos que contêm o atributo.
    """

    def read_varint(payload: bytes, offset: int) -> tuple[int, int]:
        value = shift = 0
        while offset < len(payload):
            byte = payload[offset]
            offset += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value, offset
            shift += 7
            if shift > 63:
                break
        raise ValueError("varint inválido")

    def encode_varint(value: int) -> bytes:
        encoded = bytearray()
        while value > 127:
            encoded.append((value & 127) | 128)
            value >>= 7
        encoded.append(value)
        return bytes(encoded)

    def rewrite(message: bytes, depth: int = 0) -> bytes:
        if depth > 40:
            raise ValueError("profundidade protobuf inesperada")
        offset = 0
        output = bytearray()
        while offset < len(message):
            start = offset
            tag, offset = read_varint(message, offset)
            field_number, wire_type = tag >> 3, tag & 7
            if wire_type == 0:
                _, offset = read_varint(message, offset)
                output.extend(message[start:offset])
            elif wire_type == 1:
                offset += 8
                output.extend(message[start:offset])
            elif wire_type == 2:
                size, payload_start = read_varint(message, offset)
                end = payload_start + size
                if end > len(message):
                    raise ValueError("campo protobuf truncado")
                payload = message[payload_start:end]
                rewritten = payload
                if payload == b"block_size" and field_number == 1:
                    rewritten = b"blocksize"
                elif b"block_size" in payload:
                    try:
                        rewritten = rewrite(payload, depth + 1)
                    except ValueError:
                        pass
                output.extend(encode_varint(tag))
                output.extend(encode_varint(len(rewritten)))
                output.extend(rewritten)
                offset = end
            elif wire_type == 5:
                offset += 4
                output.extend(message[start:offset])
            else:
                raise ValueError("tipo protobuf não suportado")
        return bytes(output)

    try:
        transformed = rewrite(data)
    except ValueError as error:
        raise SuperResolutionModelLoadError(
            "O grafo ESPCN não pôde ser adaptado para o importador OpenCV instalado."
        ) from error
    if data.count(b"block_size") != 1 or transformed.count(b"blocksize") != 1:
        raise SuperResolutionModelLoadError(
            "O checkpoint não contém o atributo DepthToSpace esperado pelo ESPCN x2."
        )
    return transformed


def _verify_weights(path: Path = WEIGHTS_PATH) -> str:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise SuperResolutionModelLoadError(
            "Pesos ESPCN ausentes. Prepare-os com `uv run python "
            "scripts/download_models.py --model super_resolution`."
        ) from error
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != WEIGHTS_SIZE or digest != WEIGHTS_SHA256:
        raise SuperResolutionModelLoadError(
            "O checkpoint ESPCN não corresponde ao tamanho e SHA-256 publicados. "
            "Remova o arquivo do cache e baixe-o novamente."
        )
    return digest


@st.cache_resource(show_spinner=False)
def load_super_resolution_model() -> SuperResolutionModelBundle:
    """Valida pesos, adapta grafo e carrega ESPCN sob demanda para CPU."""
    started = perf_counter()
    digest = _verify_weights()
    try:
        data = WEIGHTS_PATH.read_bytes()
        graph = _opencv_compatible_graph(data)
        OPENCV_GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = OPENCV_GRAPH_PATH.with_suffix(".tmp")
        temporary.write_bytes(graph)
        temporary.replace(OPENCV_GRAPH_PATH)
        net = cv2.dnn.readNetFromTensorflow(str(OPENCV_GRAPH_PATH))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return SuperResolutionModelBundle(
            net=net,
            weights_path=WEIGHTS_PATH,
            graph_path=OPENCV_GRAPH_PATH,
            weights_sha256=digest,
            load_seconds=perf_counter() - started,
            lock=threading.Lock(),
        )
    except SuperResolutionModelLoadError:
        raise
    except Exception as error:
        raise SuperResolutionModelLoadError(
            "OpenCV DNN não conseguiu carregar os pesos ESPCN verificados."
        ) from error


def get_super_resolution_metadata() -> dict[str, object]:
    return {
        "name": MODEL_NAME,
        "weights": WEIGHTS_NAME,
        "url": WEIGHTS_URL,
        "sha256": WEIGHTS_SHA256,
        "size_bytes": WEIGHTS_SIZE,
        "factor": 2,
        "input": "luminância Y em NHWC convertido para NCHW float32, intervalo 0..1",
        "output": "luminância Y em float32, convertida por clip 0..1 e escala 255",
    }


def upscale_espcn(
    image_rgb: np.ndarray, bundle: SuperResolutionModelBundle
) -> tuple[RGBImage, dict[str, float | tuple[int, ...]]]:
    """Executa ESPCN no canal Y e amplia Cb/Cr com bilinear."""
    rgb = _rgb8(image_rgb)
    output_width, output_height = validate_output_size(rgb)
    height, width = rgb.shape[:2]
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0
    blob = np.ascontiguousarray(y[np.newaxis, np.newaxis, :, :])
    started = perf_counter()
    try:
        with bundle.lock:
            bundle.net.setInput(blob)
            prediction = bundle.net.forward()
    except Exception as error:
        raise SuperResolutionModelLoadError("A inferência ESPCN falhou.") from error
    elapsed_ms = (perf_counter() - started) * 1000
    if prediction.shape != (1, 1, output_height, output_width):
        raise SuperResolutionModelLoadError(
            "A saída ESPCN não corresponde ao fator x2 e às dimensões solicitadas."
        )
    predicted_y = prediction[0, 0]
    if not np.isfinite(predicted_y).all():
        raise SuperResolutionModelLoadError("A saída ESPCN contém NaN ou infinito.")
    predicted_y_u8 = np.rint(np.clip(predicted_y, 0.0, 1.0) * 255.0).astype(np.uint8)
    chroma = cv2.resize(
        ycrcb[:, :, 1:], (output_width, output_height), interpolation=cv2.INTER_LINEAR
    )
    reconstructed = cv2.cvtColor(
        np.dstack((predicted_y_u8, chroma)), cv2.COLOR_YCrCb2RGB
    )
    return reconstructed, {
        "elapsed_ms": elapsed_ms,
        "input_tensor_shape": tuple(int(value) for value in blob.shape),
        "output_tensor_shape": tuple(int(value) for value in prediction.shape),
        "input_min": float(blob.min()),
        "input_max": float(blob.max()),
    }
