"""Módulo 06: interpolação clássica e super-resolução ESPCN x2."""

from __future__ import annotations

import csv
import json
from io import BytesIO, StringIO
from time import perf_counter

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from neurovision.core.image_processing import generate_demo_images
from neurovision.core.super_resolution import (
    EvaluationResult,
    bilinear_demo,
    controlled_experiment,
    image_fingerprint,
    nearest_neighbor_demo,
    pixel_shuffle_demo,
    resize_rgb,
    validate_output_size,
)
from neurovision.services.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_demo_image,
    load_public_demo_image,
    load_uploaded_image,
)
from neurovision.services.super_resolution_model import (
    MODEL_NAME,
    WEIGHTS_NAME,
    WEIGHTS_PATH,
    SuperResolutionModelLoadError,
    get_super_resolution_metadata,
    load_super_resolution_model,
    upscale_espcn,
)

METHODS = ("Vizinho mais próximo", "Bilinear", "Bicúbica")


def _evaluation_metadata(
    result: EvaluationResult, weights_sha256: str | None
) -> dict[str, object]:
    methods = {}
    for name, metric in result.metrics.items():
        psnr_infinite = bool(np.isinf(metric["psnr_db"]))
        height, width = result.outputs[name].shape[:2]
        methods[name] = {
            "dimensions": [width, height],
            "mse_rgb": metric["mse"],
            "psnr_db": None if psnr_infinite else metric["psnr_db"],
            "psnr_infinite": psnr_infinite,
            "elapsed_ms": result.timings_ms[name],
        }
    return {
        "experiment": "INTER_AREA x2 controlado",
        "factor": 2,
        "reference_dimensions": [
            result.reference.shape[1],
            result.reference.shape[0],
        ],
        "low_resolution_dimensions": [
            result.low_resolution.shape[1],
            result.low_resolution.shape[0],
        ],
        "model": MODEL_NAME,
        "weights": WEIGHTS_NAME,
        "weights_sha256": weights_sha256,
        "methods": methods,
    }


def _select_image() -> LoadedImage | None:
    source = st.radio(
        "Origem da imagem",
        ("Foto licenciada", "Imagem gerada localmente", "Enviar imagem"),
        horizontal=True,
        key="superres_source",
    )
    if source == "Foto licenciada":
        try:
            image = load_public_demo_image()
        except ImageLoadError as error:
            st.error(str(error))
            return None
        st.caption(
            "Cão junto à piscina. Foto de Doriguzzi, Wikimedia Commons, CC BY 4.0. "
            "Crédito completo em assets/demo/ATTRIBUTION.md."
        )
        return image
    if source == "Imagem gerada localmente":
        choice = st.selectbox(
            "Exemplo", tuple(generate_demo_images()), key="superres_demo_choice"
        )
        try:
            return load_demo_image(choice)
        except ImageLoadError as error:
            st.error(str(error))
            return None
    upload = st.file_uploader(
        "PNG, JPG, JPEG ou WEBP (até 12 MiB)",
        type=("png", "jpg", "jpeg", "webp"),
        key="superres_upload",
    )
    if upload is None:
        st.info("Envie uma imagem para usar este modo.")
        return None
    try:
        return load_uploaded_image(upload.getvalue(), upload.name, upload.type)
    except ImageLoadError as error:
        st.error(str(error))
        return None


def _image(rgb: np.ndarray, caption: str, key: str | None = None) -> None:
    st.image(Image.fromarray(rgb), caption=caption, use_container_width=True)


def _png_bytes(rgb: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _comparison_png(images: dict[str, np.ndarray]) -> bytes:
    """Gera miniaturas rotuladas em memória para exportação comparativa."""
    tile_width, tile_height, label_height = 512, 512, 32
    names = list(images)
    columns = 3
    rows = (len(names) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + label_height)),
        "#111827",
    )
    draw = ImageDraw.Draw(sheet)
    for index, name in enumerate(names):
        row, column = divmod(index, columns)
        x, y = column * tile_width, row * (tile_height + label_height)
        thumbnail = Image.fromarray(images[name])
        thumbnail.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
        draw.text((x + 4, y + 8), name, fill="#ffffff")
        sheet.paste(thumbnail, (x, y + label_height))
    buffer = BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue()


def _render_fundamentals() -> None:
    st.subheader("Aumentar uma imagem não é recuperar a cena original")
    st.markdown(
        "Uma imagem digital amostra uma cena em uma grade de pixels. Subamostrar "
        "remove amostras e pode introduzir aliasing; ampliar cria posições novas. "
        "Interpolação calcula valores a partir dos pixels disponíveis. Uma rede "
        "aprendida estima detalhes plausíveis com base nos padrões dos pesos, mas "
        "não sabe quais detalhes reais foram perdidos."
    )
    st.dataframe(
        [
            {
                "Método": "Vizinho mais próximo",
                "Cálculo": "Copia a amostra mais próxima",
                "Vantagem": "Rápido e preserva valores",
                "Limitação": "Blocos e degraus",
            },
            {
                "Método": "Bilinear",
                "Cálculo": "Média ponderada de 4 pixels",
                "Vantagem": "Suave e rápido",
                "Limitação": "Suaviza bordas e texturas",
            },
            {
                "Método": "Bicúbica",
                "Cálculo": "Kernel cúbico em uma vizinhança 4×4",
                "Vantagem": "Boa nitidez aparente",
                "Limitação": "Pode gerar overshoot",
            },
            {
                "Método": "ESPCN x2",
                "Cálculo": "CNN + convolução subpixel",
                "Vantagem": "Detalhes estimados por pesos",
                "Limitação": "Pode inventar textura e só possui fator x2",
            },
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "OpenCV INTER_CUBIC usa kernel bicúbico com a = −0,75 nesta implementação; "
        "outras bibliotecas podem adotar kernels e alinhamentos diferentes."
    )
    st.subheader("Usos em computação gráfica")
    st.write(
        "Ampliação pode ajudar a visualizar fotografias pequenas, preparar "
        "texturas para cenas 3D, jogos digitais e etapas de renderização. ESPCN "
        "trabalha com uma imagem isolada. Super-resolução temporal pode combinar "
        "quadros, movimento, profundidade ou dados da renderização. ESPCN não "
        "reproduz a arquitetura nem o pipeline completo de tecnologias como DLSS."
    )


def _render_nearest() -> None:
    example = nearest_neighbor_demo()
    st.subheader("Vizinho mais próximo: copiar a amostra selecionada")
    st.latex(r"I_{out}(x,y)=I_{in}(\operatorname{round}(x),\operatorname{round}(y))")
    st.write("Matriz de origem", example["source"])
    st.write(
        f"Destino {example['destination_coordinate']} seleciona a coordenada "
        f"de origem {example['source_coordinate']}, valor {example['selected_value']}."
    )
    st.write("Matriz ampliada 2×", example["enlarged"])
    st.caption(
        "A demonstração usa centros de pixel alinhados e repete cada amostra em "
        "um bloco 2×2. A mesma convenção não é necessariamente usada por todas as APIs."
    )


def _render_bilinear() -> None:
    st.subheader("Bilinear: média ponderada dos quatro vizinhos")
    a = st.slider("Distância horizontal a", 0.0, 1.0, 0.25, 0.01, key="superres_a")
    b = st.slider("Distância vertical b", 0.0, 1.0, 0.75, 0.01, key="superres_b")
    result = bilinear_demo(a, b)
    st.latex(r"I(x,y)=(1-a)(1-b)I_{00}+a(1-b)I_{10}+(1-a)bI_{01}+abI_{11}")
    st.write("Matriz 2×2 de intensidades", result["pixels"])
    st.write("Pesos I₀₀, I₁₀, I₀₁, I₁₁", result["weights"])
    st.write("Produtos ponderados", result["products"])
    st.metric("Intensidade interpolada", f"{result['value']:.2f}")


def _render_pixel_shuffle() -> None:
    st.subheader("PixelShuffle reorganiza canais em posições")
    example = pixel_shuffle_demo()
    st.markdown("**Tensor de entrada N×(C·r²)×H×W:**")
    st.code(np.array2string(example["input"]))
    st.markdown("**Saída N×C×(H·r)×(W·r):**")
    st.code(np.array2string(example["output"]))
    st.code("(1, 4, 2, 2) → PixelShuffle(r=2) → (1, 1, 4, 4)")
    st.caption(
        "A operação é demonstrativa e usa valores conhecidos, não pesos treinados. "
        "No ESPCN, convoluções aprendidas produzem os canais que PixelShuffle "
        "reorganiza."
    )


def _run_classic(image: np.ndarray) -> dict[str, np.ndarray]:
    results: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    for method in METHODS:
        started = perf_counter()
        results[method] = resize_rgb(image, method.lower())
        timings[method] = (perf_counter() - started) * 1000
    st.session_state["superres_classic"] = results
    st.session_state["superres_classic_times"] = timings
    return results


def _render_processing(image: LoadedImage | None, fingerprint: str | None) -> None:
    st.subheader("Interpolação e inferência")
    if image is None or fingerprint is None:
        st.info("Selecione uma imagem para conferir dimensões e resultados.")
        return
    source = image.rgb
    h, w = source.shape[:2]
    try:
        out_width, out_height = validate_output_size(source)
    except ValueError as error:
        st.error(str(error))
        return
    st.write(
        f"Entrada: **{w} × {h}** · ESPCN x2: **{out_width} × {out_height}** "
        f"({out_width * out_height:,} pixels). Limite de saída: 6 milhões de pixels."
    )
    if st.session_state.get("superres_current_fingerprint") != fingerprint:
        for key in (
            "superres_classic",
            "superres_classic_times",
            "superres_ai",
            "superres_ai_info",
            "superres_ai_fingerprint",
            "superres_eval",
            "superres_eval_fingerprint",
            "superres_eval_elapsed",
        ):
            st.session_state.pop(key, None)
        st.session_state["superres_current_fingerprint"] = fingerprint
    if st.button("Ampliar com métodos tradicionais", key="run_superres_classic"):
        _run_classic(source)
    classic = st.session_state.get("superres_classic")
    if classic is not None:
        cols = st.columns(3)
        for col, method in zip(cols, METHODS, strict=True):
            with col:
                _image(
                    classic[method],
                    f"{method} · "
                    f"{st.session_state['superres_classic_times'][method]:.1f} ms",
                )
    if not WEIGHTS_PATH.is_file():
        st.info(
            "Os pesos ESPCN ainda não estão preparados. Execute `uv run python "
            "scripts/download_models.py --model super_resolution`. O download é "
            "validado por SHA-256; depois a inferência funciona offline."
        )
    if st.button("Executar super-resolução ESPCN x2", key="run_superres_ai"):
        try:
            with st.spinner("Carregando pesos verificados e inferindo em CPU…"):
                bundle = load_super_resolution_model()
                output, info = upscale_espcn(source, bundle)
        except SuperResolutionModelLoadError as error:
            st.error(str(error))
        else:
            if "superres_classic" not in st.session_state:
                _run_classic(source)
            st.session_state["superres_ai"] = output
            st.session_state["superres_ai_info"] = info
            st.session_state["superres_ai_fingerprint"] = fingerprint
            st.session_state["superres_model_sha256"] = bundle.weights_sha256
    output = st.session_state.get("superres_ai")
    if (
        output is not None
        and st.session_state.get("superres_ai_fingerprint") == fingerprint
    ):
        _image(output, "ESPCN x2 · luminância Y aprendida e crominância bilinear")
        info = st.session_state["superres_ai_info"]
        classic = st.session_state.get("superres_classic")
        st.write(
            f"Tensor de entrada {info['input_tensor_shape']} · tensor de saída "
            f"{info['output_tensor_shape']} · intervalo de entrada "
            f"[{info['input_min']:.3f}, {info['input_max']:.3f}] · inferência "
            f"{info['elapsed_ms']:.1f} ms."
        )
        st.caption(
            f"{MODEL_NAME} · fator x2 · pesos {WEIGHTS_NAME} · CPU · SHA-256 "
            f"{st.session_state['superres_model_sha256']}"
        )
        _render_roi(source, classic, output)
    if classic is not None or (
        output is not None
        and st.session_state.get("superres_ai_fingerprint") == fingerprint
    ):
        _render_image_exports(
            source,
            classic,
            output
            if st.session_state.get("superres_ai_fingerprint") == fingerprint
            else None,
            st.session_state.get("superres_ai_info"),
            st.session_state.get("superres_model_sha256"),
        )


def _render_image_exports(
    source: np.ndarray,
    classic: dict[str, np.ndarray] | None,
    ai: np.ndarray | None,
    info: dict[str, object] | None,
    weights_sha256: str | None,
) -> None:
    st.subheader("Exportar resultados")
    images = {"Entrada LR": source}
    if classic:
        images.update(classic)
    if ai is not None:
        images["ESPCN x2"] = ai
    columns = st.columns(min(4, len(images)))
    for index, (name, image) in enumerate(images.items()):
        safe_name = (
            name.lower()
            .replace(" ", "-")
            .replace("ú", "u")
            .replace("ó", "o")
            .replace("ã", "a")
        )
        with columns[index % len(columns)]:
            st.download_button(
                f"PNG · {name}",
                _png_bytes(image),
                f"neurovision-{safe_name}.png",
                "image/png",
                key=f"superres_export_{safe_name}",
            )
    if classic:
        st.download_button(
            "Baixar comparação visual PNG",
            _comparison_png(images),
            "neurovision-comparacao-super-resolucao.png",
            "image/png",
            key="superres_export_comparison",
        )
    metadata = {
        "method": "ESPCN x2" if ai is not None else "interpolação tradicional",
        "model": MODEL_NAME if ai is not None else None,
        "weights": WEIGHTS_NAME if ai is not None else None,
        "weights_sha256": weights_sha256,
        "factor": 2,
        "input_dimensions": [int(source.shape[1]), int(source.shape[0])],
        "output_dimensions": {
            name: [int(image.shape[1]), int(image.shape[0])]
            for name, image in images.items()
        },
        "timings_ms": {
            **st.session_state.get("superres_classic_times", {}),
            **({"ESPCN x2": info["elapsed_ms"]} if info else {}),
        },
        "input_tensor_shape": info["input_tensor_shape"] if info else None,
        "output_tensor_shape": info["output_tensor_shape"] if info else None,
        "inference_ms": info["elapsed_ms"] if info else None,
        "reference_metrics": None,
    }
    st.download_button(
        "Baixar metadados JSON",
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        "neurovision-super-resolucao.json",
        "application/json",
        key="superres_export_json",
    )


def _render_roi(
    source: np.ndarray, classic: dict[str, np.ndarray] | None, ai: np.ndarray
) -> None:
    st.subheader("Mesma região em cada método")
    h, w = source.shape[:2]
    x = st.slider("Posição horizontal (%)", 0, 90, 25, key="superres_roi_x")
    y = st.slider("Posição vertical (%)", 0, 90, 25, key="superres_roi_y")
    cw, ch = max(1, w // 4), max(1, h // 4)
    x0, y0 = min(w - cw, w * x // 100), min(h - ch, h * y // 100)

    def crop(array: np.ndarray) -> np.ndarray:
        return array[y0 * 2 : (y0 + ch) * 2, x0 * 2 : (x0 + cw) * 2]

    columns = st.columns(5)
    with columns[0]:
        _image(source[y0 : y0 + ch, x0 : x0 + cw], "Baixa resolução")
    methods = list(METHODS) + ["ESPCN"]
    enlarged = [classic.get(name) if classic else None for name in METHODS] + [ai]
    for col, name, result in zip(columns[1:], methods, enlarged, strict=True):
        with col:
            if result is None:
                st.caption(f"{name}: execute a interpolação tradicional")
            else:
                _image(crop(result), name)


def _render_evaluation(image: LoadedImage | None, fingerprint: str | None) -> None:
    st.subheader("Experimento controlado com referência de alta resolução")
    st.markdown(
        "A imagem selecionada é a referência. Suas dimensões são aparadas para "
        "ser divisíveis por 2; INTER_AREA gera a imagem de baixa resolução pela "
        "metade. Os quatro resultados são comparados à mesma referência RGB."
    )
    if image is None or fingerprint is None:
        st.info("Selecione uma imagem para iniciar o experimento.")
        return
    if st.button("Executar experimento controlado", key="run_superres_eval"):
        try:
            bundle = load_super_resolution_model()
            started = perf_counter()
            result = controlled_experiment(
                image.rgb, lambda low: upscale_espcn(low, bundle)[0]
            )
            st.session_state["superres_model_sha256"] = bundle.weights_sha256
            st.session_state["superres_eval"] = result
            st.session_state["superres_eval_fingerprint"] = fingerprint
            st.session_state["superres_eval_elapsed"] = (
                perf_counter() - started
            ) * 1000
        except (SuperResolutionModelLoadError, ValueError) as error:
            st.error(str(error))
    result = st.session_state.get("superres_eval")
    if (
        result is None
        or st.session_state.get("superres_eval_fingerprint") != fingerprint
    ):
        return
    _image(result.low_resolution, "Baixa resolução (metade em cada eixo)")
    columns = st.columns(4)
    names = list(result.outputs)
    for col, name in zip(columns, names, strict=True):
        with col:
            _image(result.outputs[name], name)
            metric = result.metrics[name]
            psnr = "∞" if np.isinf(metric["psnr_db"]) else f"{metric['psnr_db']:.2f} dB"
            height, width = result.outputs[name].shape[:2]
            st.caption(f"{width} × {height} px")
            st.metric("MSE RGB", f"{metric['mse']:.2f}")
            st.metric("PSNR RGB", psnr)
            st.metric("Tempo", f"{result.timings_ms[name]:.1f} ms")
    best_mse = min(result.metrics, key=lambda name: result.metrics[name]["mse"])
    best_psnr = max(result.metrics, key=lambda name: result.metrics[name]["psnr_db"])
    st.caption(f"Menor MSE observado: {best_mse}. Maior PSNR observado: {best_psnr}.")
    st.caption(
        f"Tempo total do experimento, incluindo quatro ampliações: "
        f"{st.session_state['superres_eval_elapsed']:.1f} ms. PSNR/MSE medem "
        "diferença numérica, não qualidade perceptual; a referência simulada "
        "também não representa o processo de captura original."
    )
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(("metodo", "largura", "altura", "mse_rgb", "psnr_db", "tempo_ms"))
    for name, metric in result.metrics.items():
        height, width = result.outputs[name].shape[:2]
        writer.writerow(
            (
                name,
                width,
                height,
                metric["mse"],
                metric["psnr_db"],
                result.timings_ms[name],
            )
        )
    st.download_button(
        "Baixar métricas CSV",
        buffer.getvalue(),
        "neurovision-super-resolucao.csv",
        "text/csv",
    )
    evaluation_json = _evaluation_metadata(
        result, st.session_state.get("superres_model_sha256")
    )
    st.download_button(
        "Baixar metadados e métricas JSON",
        json.dumps(evaluation_json, ensure_ascii=False, indent=2, allow_nan=False),
        "neurovision-metricas-super-resolucao.json",
        "application/json",
        key="superres_export_eval_json",
    )


def _render_model_details() -> None:
    st.subheader("Checkpoint, pré-processamento e limites")
    metadata = get_super_resolution_metadata()
    st.write(f"**Modelo:** {metadata['name']} · **pesos:** {metadata['weights']}")
    st.write(
        f"**Fator:** x{metadata['factor']} · "
        f"**tamanho:** {metadata['size_bytes']:,} bytes"
    )
    st.code(f"SHA-256: {metadata['sha256']}")
    st.markdown(
        "A rede recebe o canal Y de YCrCb, em NCHW float32 e intervalo [0,1]. "
        "Ela aplica três convoluções e produz r² canais para a reconstrução "
        "subpixel; DepthToSpace/PixelShuffle reorganiza esses canais. Os canais "
        "Cr e Cb são ampliados por bilinear e reunidos com o Y estimado, como no "
        "pipeline ESPCN. A saída Y é limitada a [0,1], escalada por 255 e "
        "arredondada para uint8."
    )
    st.markdown(
        "Código e arquivo publicado no repositório TF-ESPCN, cujo LICENSE declara "
        "Apache-2.0. O checkpoint está incluído no repositório, sem licença de "
        "pesos separada; confira os termos do projeto e as condições associadas "
        "ao conjunto DIV2K antes de redistribuir modelos derivados."
    )
    st.markdown(
        "O arquivo original é preservado e validado por tamanho e SHA-256. Para "
        "compatibilidade com OpenCV DNN, um alias protobuf de `block_size` é "
        "reescrito como `blocksize` em uma cópia local do cache. O original não "
        "é executado como código e nenhum checkpoint pode ser enviado pelo usuário."
    )
    st.write(
        f"Cache esperado: `{WEIGHTS_PATH}`. Fator x2, CPU e entrada até 1,5 milhão "
        "de pixels para manter a saída abaixo de 6 milhões."
    )
    st.caption(
        f"Modelo aplicado: {MODEL_NAME} · {WEIGHTS_NAME}. Pixels estimados podem "
        "ser plausíveis sem corresponder ao detalhe real da cena."
    )


def render() -> None:
    st.title("06 · Super-resolução de imagens")
    st.markdown(
        "Compare interpolação determinística e uma rede ESPCN pré-treinada que "
        "estima detalhes em luminância. O processamento ocorre localmente em CPU."
    )
    tabs = st.tabs(
        [
            "Visão geral",
            "Vizinho mais próximo",
            "Bilinear",
            "Bicúbica",
            "PixelShuffle",
            "Imagem",
            "Experimento",
            "Modelo e limites",
        ]
    )
    with tabs[0]:
        _render_fundamentals()
    with tabs[1]:
        _render_nearest()
    with tabs[2]:
        _render_bilinear()
    with tabs[3]:
        st.subheader("Bicúbica: combinação ponderada da vizinhança 4×4")
        st.latex(r"I(x)=\sum_{i=-1}^{2} w_i(x) I_i")
        st.write(
            "Pesos de uma função cúbica combinam até 16 amostras por canal. "
            "O kernel pode produzir valores fora da faixa local (overshoot); "
            "OpenCV limita a conversão final à faixa uint8."
        )
        st.code("cv2.resize(..., interpolation=cv2.INTER_CUBIC) · a = −0,75")
    with tabs[4]:
        _render_pixel_shuffle()
    image = _select_image()
    fingerprint = image_fingerprint(image.rgb) if image else None
    with tabs[5]:
        _render_processing(image, fingerprint)
    with tabs[6]:
        _render_evaluation(image, fingerprint)
    with tabs[7]:
        _render_model_details()
