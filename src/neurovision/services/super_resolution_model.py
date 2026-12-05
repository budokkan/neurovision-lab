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


def _rewrite_graph_attribute(data: bytes, old: bytes, new: bytes) -> bytes:
    """Reescreve somente uma chave de atributo em `GraphDef.node[].attr`.

    Os campos de pesos e valores de `AttrValue` são mantidos como bytes opacos.
    Só são reconstruídos os comprimentos protobuf dos nós/entradas de mapa que
    contêm a chave substituída. Essa estrutura delimitada evita interpretar
    bytes de tensores treinados como mensagens protobuf aninhadas.
    """

    def read_varint(payload: bytes, offset: int) -> tuple[int, int]:
        value = shift = 0
        while offset < len(payload) and shift <= 63:
            byte = payload[offset]
            offset += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value, offset
            shift += 7
        raise ValueError("varint protobuf inválido ou truncado")

    def encode_varint(value: int) -> bytes:
        encoded = bytearray()
        while value > 127:
            encoded.append((value & 127) | 128)
            value >>= 7
        encoded.append(value)
        return bytes(encoded)

    def fields(message: bytes):
        offset = 0
        while offset < len(message):
            start = offset
            tag, offset = read_varint(message, offset)
            number, wire = tag >> 3, tag & 7
            if number == 0:
                raise ValueError("número de campo protobuf inválido")
            payload = None
            payload_start = offset
            if wire == 0:
                _, offset = read_varint(message, offset)
            elif wire == 1:
                offset += 8
            elif wire == 2:
                size, payload_start = read_varint(message, offset)
                offset = payload_start + size
                if offset > len(message):
                    raise ValueError("campo protobuf truncado")
                payload = message[payload_start:offset]
            elif wire == 5:
                offset += 4
            else:
                raise ValueError("tipo protobuf não suportado no GraphDef")
            if offset > len(message):
                raise ValueError("campo protobuf truncado")
            yield number, wire, tag, start, offset, payload

    def wrap(tag: int, payload: bytes) -> bytes:
        return encode_varint(tag) + encode_varint(len(payload)) + payload

    changed_count = 0

    def rewrite_entry(entry: bytes) -> bytes:
        nonlocal changed_count
        output = bytearray()
        for number, wire, tag, start, end, payload in fields(entry):
            if number == 1 and wire == 2 and payload == old:
                output.extend(wrap(tag, new))
                changed_count += 1
            else:
                output.extend(entry[start:end])
        return bytes(output)

    def rewrite_node(node: bytes) -> bytes:
        output = bytearray()
        for number, wire, tag, start, end, payload in fields(node):
            if number == 5 and wire == 2 and payload is not None:
                output.extend(wrap(tag, rewrite_entry(payload)))
            else:
                output.extend(node[start:end])
        return bytes(output)

    try:
        output = bytearray()
        for number, wire, tag, start, end, payload in fields(data):
            if number == 1 and wire == 2 and payload is not None:
                output.extend(wrap(tag, rewrite_node(payload)))
            else:
                output.extend(data[start:end])
    except ValueError as error:
        raise SuperResolutionModelLoadError(
            "O grafo ESPCN não pôde ser adaptado para o importador OpenCV instalado."
        ) from error
    if changed_count != 1:
        raise SuperResolutionModelLoadError(
            "Era esperada uma chave DepthToSpace no checkpoint ESPCN; "
            f"foram encontradas {changed_count}."
        )
    return bytes(output)


def _opencv_compatible_graph(data: bytes) -> bytes:
    """Adapta a chave do checkpoint TF sem alterar valores ou pesos do grafo."""
    return _rewrite_graph_attribute(data, b"block_size", b"blocksize")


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
