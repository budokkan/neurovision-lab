"""Interface educacional do módulo 01: imagem digital e pixels."""

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from neurovision.core.image_processing import (
    colorize_channel,
    extract_region,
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
    ImageLoadError,
    LoadedImage,
    load_demo_image,
    load_uploaded_image,
)

CHANNEL_NAMES = ("Vermelho (R)", "Verde (G)", "Azul (B)")


def _select_image() -> LoadedImage | None:
    """Renderiza as entradas de demonstração e upload."""
    source = st.radio(
        "Fonte da imagem",
        ("Demonstração local", "Enviar imagem"),
        horizontal=True,
        key="image_source",
    )
    if source == "Demonstração local":
        demo_name = st.selectbox(
            "Imagem de demonstração",
            (
                "Gradiente RGB",
                "Formas geométricas",
                "Tabuleiro quadriculado",
                "Gradiente em escala de cinza",
            ),
        )
        return load_demo_image(demo_name)

    upload = st.file_uploader(
        "Escolha uma imagem PNG, JPG, JPEG ou WEBP (até 12 MiB)",
        type=("png", "jpg", "jpeg", "webp"),
        key="representation_upload",
        help=(
            "Limites: 12 MiB, 8 milhões de pixels e 8192 pixels por lado. "
            "A imagem é processada em memória nesta sessão."
        ),
    )
    if upload is None:
        st.info("Envie uma imagem para explorar suas propriedades.")
        return None
    try:
        return load_uploaded_image(upload.getvalue(), upload.name, upload.type)
    except ImageLoadError as error:
        st.error(str(error))
        return None


def _render_fundamentals() -> None:
    """Apresenta fundamentos conceituais e relações matemáticas."""
    st.subheader("O que é uma imagem digital?")
    st.write(
        "Uma imagem digital representa uma cena por uma grade finita de amostras. "
        "Cada amostra é um pixel. A **amostragem espacial** escolhe posições nessa "
        "grade; a **quantização** limita os valores possíveis para cada amostra."
    )
    st.markdown(
        "- **Resolução:** quantidade de amostras, descrita por largura × altura.\n"
        "- **Pixel:** menor elemento endereçável da grade digital.\n"
        "- **Canal:** uma componente de cor ou intensidade por pixel.\n"
        "- **Matriz:** organização dos valores em linhas e colunas, adequada a "
        "operações de álgebra linear."
    )
    st.latex(r"N = \text{largura} \times \text{altura}")
    st.latex(r"I(x,y) = [R(x,y), G(x,y), B(x,y)]")
    st.latex(r"\text{RGB uint8: } R,G,B \in \{0,1,\ldots,255\}")
    st.latex(r"256^3 = 16.777.216\text{ combinações RGB}")

    with st.expander("Tensores, álgebra linear e redes convolucionais"):
        st.write(
            "Uma imagem RGB pode ser organizada como um tensor **H × W × 3** "
            "(altura, largura, canais). Alguns frameworks de Deep Learning usam "
            "**C × H × W**. Matrizes e tensores permitem operações vetorizadas, "
            "como somas ponderadas em pequenas vizinhanças, usadas por redes "
            "neurais convolucionais."
        )
        st.write(
            "Processamento digital de imagens inclui operações determinísticas "
            "definidas por regras explícitas. Inteligência artificial usa modelos "
            "cujos parâmetros são aprendidos a partir de dados. As demonstrações "
            "deste módulo são determinísticas e **não usam modelos treinados**."
        )


def _render_image_info(image: np.ndarray, loaded: LoadedImage) -> None:
    """Mostra metadados da matriz e tamanho do arquivo de origem."""
    info = image_info(image)
    st.image(image, caption=loaded.source_name, width="stretch")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Largura", f"{info.width} px")
    metric_columns[1].metric("Altura", f"{info.height} px")
    metric_columns[2].metric("Resolução", info.resolution)
    metric_columns[3].metric("Pixels (N)", f"{info.pixel_count:,}".replace(",", "."))

    st.markdown(
        f"**Canais:** {info.channels} (RGB) · **Tipo:** `{info.dtype}` · "
        f"**Intervalo observado:** {info.value_range[0]}–{info.value_range[1]}"
    )
    raw_mib = info.raw_bytes / (1024**2)
    st.markdown(
        f"**Memória bruta da matriz RGB:** {info.raw_bytes:,} bytes "
        f"({raw_mib:.2f} MiB), calculada por "
        f"`{info.width} × {info.height} × 3`."
    )
    if loaded.original_file_size is None:
        st.markdown(
            "**Arquivo comprimido original:** não se aplica (gerado localmente)."
        )
    else:
        st.markdown(
            f"**Arquivo comprimido original:** {loaded.original_file_size:,} bytes "
            f"({loaded.original_file_size / (1024**2):.2f} MiB) · "
            f"formato {loaded.source_format}."
        )
    st.caption(
        "O tamanho comprimido do arquivo pode ser diferente da memória bruta da "
        "matriz. A fórmula não inclui metadados, buffers temporários nem overhead "
        "de objetos Python. A resolução mostrada é dimensão em pixels, não DPI."
    )


def _render_pixel_explorer(image: np.ndarray) -> None:
    """Exibe valores e ampliação nearest-neighbor de um pixel."""
    height, width, _ = image.shape
    controls = st.columns(2)
    x = controls[0].slider("Coordenada X", 0, width - 1, width // 2, key="pixel_x")
    y = controls[1].slider("Coordenada Y", 0, height - 1, height // 2, key="pixel_y")
    red, green, blue = pixel_rgb(image, x, y)
    hex_color = rgb_to_hex(red, green, blue)

    values = st.columns(5)
    values[0].metric("X", str(x))
    values[1].metric("Y", str(y))
    values[2].metric("R", str(red))
    values[3].metric("G", str(green))
    values[4].metric("B", str(blue))
    st.markdown(
        f'<div style="height:3rem;border-radius:8px;border:1px solid #8ca3b8;'
        f'background:{hex_color};"></div>'
        f"<p>Cor selecionada: <code>{hex_color}</code></p>",
        unsafe_allow_html=True,
    )

    top, left, region = extract_region(image, x, y, 9)
    zoom_scale = max(4, min(24, 480 // max(region.shape[:2])))
    enlarged = Image.fromarray(region).resize(
        (region.shape[1] * zoom_scale, region.shape[0] * zoom_scale),
        resample=Image.Resampling.NEAREST,
    )
    marker_x = (x - left) * zoom_scale
    marker_y = (y - top) * zoom_scale
    draw = ImageDraw.Draw(enlarged)
    draw.rectangle(
        (marker_x, marker_y, marker_x + zoom_scale - 1, marker_y + zoom_scale - 1),
        outline=(0, 255, 255),
        width=max(1, zoom_scale // 8),
    )
    st.image(enlarged, caption="Vizinhança ampliada por vizinho mais próximo")
    st.caption(
        "A posição digital costuma começar no canto superior esquerdo: x cresce "
        "para a direita e y para baixo. Coordenadas são escritas (x, y), enquanto "
        "o NumPy indexa linhas antes de colunas: imagem[y, x]."
    )


def _render_channels(image: np.ndarray) -> None:
    """Permite examinar um canal como intensidade ou cor isolada."""
    channels = split_rgb_channels(image)
    channel_name = st.selectbox(
        "Canal para visualizar", CHANNEL_NAMES, key="channel_view"
    )
    channel_index = CHANNEL_NAMES.index(channel_name)
    channel = channels[channel_index]
    columns = st.columns(3)
    columns[0].image(image, caption="Imagem RGB original", width="stretch")
    columns[1].image(
        channel, caption=f"{channel_name} em tons de cinza", width="stretch"
    )
    columns[2].image(
        colorize_channel(channel, channel_index),
        caption=f"Imagem colorida somente com {channel_name}",
        width="stretch",
    )
    st.latex(r"I(x,y) = [R(x,y), G(x,y), B(x,y)]")
    st.write(
        "Cada canal é uma matriz de intensidades de 0 a 255. Pillow fornece pixels "
        "na ordem RGB; algumas rotinas do OpenCV usam BGR, portanto a ordem deve "
        "ser convertida explicitamente ao combinar as bibliotecas."
    )


def _render_grayscale(image: np.ndarray) -> None:
    """Compara a média RGB e a luma ponderada BT.601."""
    mean_gray = grayscale_mean(image)
    luma_gray = grayscale_luma_bt601(image)
    columns = st.columns(3)
    columns[0].image(image, caption="Original RGB", width="stretch")
    columns[1].image(mean_gray, caption="Média aritmética", width="stretch")
    columns[2].image(luma_gray, caption="Luma ponderada BT.601", width="stretch")
    st.latex(r"I_{média} = \operatorname{round}((R + G + B)/3)")
    st.latex(r"Y' = \operatorname{round}(0{,}299R + 0{,}587G + 0{,}114B)")
    st.write(
        "A média dá o mesmo peso aos três canais. A luma BT.601 dá maior peso ao "
        "verde para aproximar a resposta visual convencional. Os cálculos usam "
        "ponto flutuante antes da combinação, evitando overflow de uint8; o "
        "resultado é arredondado ao inteiro mais próximo (`np.rint`, empates para "
        "o par) e limitado ao intervalo 0–255. Y' é luma de sinais codificados, "
        "não luminância linear física."
    )


def _render_matrices(image: np.ndarray) -> None:
    """Mostra pequenas regiões visuais e suas matrizes de intensidade."""
    height, width, _ = image.shape
    controls = st.columns(3)
    size = controls[0].select_slider("Tamanho da região", (3, 5, 7, 9), value=5)
    x = controls[1].slider("Centro X", 0, width - 1, width // 2, key="matrix_x")
    y = controls[2].slider("Centro Y", 0, height - 1, height // 2, key="matrix_y")
    top, left, region = extract_region(image, x, y, size)
    gray = grayscale_luma_bt601(region)
    preview = Image.fromarray(image).copy()
    draw = ImageDraw.Draw(preview)
    draw.rectangle(
        (left, top, left + region.shape[1] - 1, top + region.shape[0] - 1),
        outline=(0, 255, 255),
        width=3,
    )
    st.image(preview, caption="Imagem completa com a região selecionada em ciano")
    st.image(region, caption=f"Recorte: {region.shape[1]} × {region.shape[0]} pixels")
    st.caption(
        f"A região começa em x={left}, y={top}; nas bordas ela é deslocada para caber."
    )

    red, green, blue = split_rgb_channels(region)
    for title, matrix in (
        ("Canal vermelho (R)", red),
        ("Canal verde (G)", green),
        ("Canal azul (B)", blue),
        ("Luma BT.601 (cinza)", gray),
    ):
        with st.expander(title, expanded=title == "Canal vermelho (R)"):
            st.code(np.array2string(matrix, separator="  "), language="text")


def _render_histograms(image: np.ndarray) -> None:
    """Plota histogramas RGB e de luma com estatísticas descritivas."""
    red, green, blue = split_rgb_channels(image)
    channels = (
        ("Vermelho (R)", red),
        ("Verde (G)", green),
        ("Azul (B)", blue),
        ("Cinza (luma BT.601)", grayscale_luma_bt601(image)),
    )
    columns = st.columns(2)
    for index, (name, channel) in enumerate(channels):
        stats = histogram_statistics(channel)
        with columns[index % 2]:
            st.markdown(f"**{name}**")
            st.bar_chart({"Frequência": stats.histogram})
            metrics = st.columns(4)
            metrics[0].metric("Média", f"{stats.mean:.2f}")
            metrics[1].metric("Desvio-padrão", f"{stats.standard_deviation:.2f}")
            metrics[2].metric("Mínimo", str(stats.minimum))
            metrics[3].metric("Máximo", str(stats.maximum))
            st.caption(f"Soma das frequências: {int(stats.histogram.sum()):,} pixels")
    st.write(
        "O histograma conta quantos pixels têm cada intensidade entre 0 e 255. "
        "Ele descreve a distribuição, mas não informa onde os pixels aparecem "
        "na imagem; imagens diferentes podem compartilhar o mesmo histograma."
    )


def _render_quantization(image: np.ndarray) -> None:
    """Compara RGB original com quantização uniforme por canal."""
    bits = st.slider("Bits por canal", 1, 8, 3, key="quantization_bits")
    levels = 2**bits
    combinations = levels**3
    quantized = quantize_rgb(image, bits)
    columns = st.columns(2)
    columns[0].image(image, caption="Imagem original", use_container_width=True)
    columns[1].image(
        quantized,
        caption=f"Quantizada a {bits} bits por canal",
        use_container_width=True,
    )
    metrics = st.columns(2)
    metrics[0].metric("Níveis por canal (L)", f"{levels}")
    metrics[1].metric("Combinações RGB teóricas", f"{combinations:,}".replace(",", "."))
    st.latex(r"L = 2^b")
    st.write(
        "O algoritmo mapeia cada valor ao nível uniforme mais próximo entre 0 e "
        "255 e reconstrói a intensidade por `round(índice × 255/(L−1))`. O "
        "arredondamento usa `np.rint` (empates para o par). Em 8 bits a matriz é "
        "preservada exatamente. Quantização reduz níveis representáveis; não é a "
        "mesma operação que comprimir ou reduzir o tamanho de um arquivo."
    )


def render() -> None:
    """Renderiza o laboratório interativo de representação de imagens."""
    st.title("01 · Representação digital de imagens e pixels")
    st.write(
        "Explore uma imagem como uma grade de pixels, canais e valores. "
        "As operações são locais, determinísticas e executadas em CPU."
    )
    try:
        loaded = _select_image()
    except ImageLoadError as error:
        st.error(str(error))
        return
    if loaded is None:
        return

    image = loaded.rgb
    tab_names = (
        "Fundamentos",
        "Informações",
        "Explorador de pixels",
        "Canais RGB",
        "Escala de cinza",
        "Matrizes",
        "Histogramas",
        "Quantização",
    )
    tabs = st.tabs(
        tab_names,
        key="image_representation_tabs",
        on_change="rerun",
    )
    active_tab = st.session_state["image_representation_tabs"]
    renderers = (
        _render_fundamentals,
        lambda: _render_image_info(image, loaded),
        lambda: _render_pixel_explorer(image),
        lambda: _render_channels(image),
        lambda: _render_grayscale(image),
        lambda: _render_matrices(image),
        lambda: _render_histograms(image),
        lambda: _render_quantization(image),
    )
    for tab_name, tab, renderer in zip(tab_names, tabs, renderers, strict=True):
        if active_tab == tab_name:
            with tab:
                renderer()
