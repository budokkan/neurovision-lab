"""Interface Streamlit para convolução, filtros e mapas de características."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neurovision.core.convolution import (
    ASYMMETRIC_KERNEL,
    PREDEFINED_FILTERS,
    FilterInfo,
    Operation,
    Padding,
    apply_filter,
    benchmark_filter,
    filter_optimized,
    gradient_magnitude,
    normalize_kernel,
    output_shape,
    relu,
    step_by_step,
    validate_kernel,
    visualize_diverging,
    visualize_response,
)
from neurovision.core.image_processing import grayscale_luma_bt601
from neurovision.services.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_demo_image,
    load_uploaded_image,
)

DEMO_NAMES = (
    "Gradiente RGB",
    "Formas geométricas",
    "Tabuleiro quadriculado",
    "Gradiente em escala de cinza",
)
KNOWN_MATRIX = np.array(
    [
        [5, 5, 5, 5, 5],
        [5, 10, 20, 30, 5],
        [5, 40, 50, 60, 5],
        [5, 70, 80, 90, 5],
        [5, 5, 5, 5, 5],
    ],
    dtype=np.float64,
)


def _select_image() -> LoadedImage | None:
    """Usa o carregador seguro compartilhado pelo módulo 01."""
    source = st.radio(
        "Fonte da imagem",
        ("Demonstração local", "Enviar imagem"),
        horizontal=True,
        key="convolution_image_source",
    )
    if source == "Demonstração local":
        return load_demo_image(
            st.selectbox("Imagem de demonstração", DEMO_NAMES, key="convolution_demo")
        )
    upload = st.file_uploader(
        "Imagem PNG, JPG, JPEG ou WEBP (limites do módulo 01)",
        type=("png", "jpg", "jpeg", "webp"),
        key="convolution_upload",
        help="Até 12 MiB, 8 milhões de pixels e 8192 px por dimensão.",
    )
    if upload is None:
        st.info("Envie uma imagem para explorar os filtros.")
        return None
    try:
        return load_uploaded_image(upload.getvalue(), upload.name, upload.type)
    except ImageLoadError as error:
        st.error(str(error))
        return None


def _kernel_for_choice(size: int, preset: str) -> np.ndarray:
    if preset in PREDEFINED_FILTERS:
        base = PREDEFINED_FILTERS[preset].kernel
    elif preset == "Personalizado assimétrico":
        base = ASYMMETRIC_KERNEL
    else:
        base = np.zeros((3, 3), dtype=np.float64)
        base[1, 1] = 1.0
    if size == 3:
        return base.copy()
    result = np.zeros((5, 5), dtype=np.float64)
    result[1:4, 1:4] = base
    return result


def _render_kernel_editor() -> tuple[np.ndarray, Operation, Padding, int, bool]:
    """Editor numérico, seleção de convenção, padding, stride e normalização."""
    st.subheader("Editor interativo de kernel")
    controls = st.columns(4)
    size = controls[0].selectbox("Dimensão do kernel", (3, 5), key="kernel_size")
    presets = (*PREDEFINED_FILTERS, "Personalizado assimétrico")
    preset = controls[1].selectbox("Filtro inicial", presets, key="kernel_preset")
    operation: Operation = controls[2].selectbox(
        "Operação",
        ("Correlação cruzada", "Convolução"),
        key="kernel_operation",
    )  # type: ignore[assignment]
    padding_choice = controls[3].selectbox(
        "Padding",
        (
            "valid · sem padding",
            "zero · mesma dimensão no stride 1",
            "replicate · replicação das bordas",
            "reflect · reflexão das bordas",
        ),
        key="kernel_padding",
    )
    padding_map: dict[str, Padding] = {
        "valid · sem padding": "valid",
        "zero · mesma dimensão no stride 1": "zero",
        "replicate · replicação das bordas": "replicate",
        "reflect · reflexão das bordas": "reflect",
    }
    padding = padding_map[padding_choice]
    stride = st.select_slider(
        "Stride (passo entre posições)", (1, 2, 3), value=1, key="kernel_stride"
    )

    normalize = st.checkbox(
        "Normalizar kernel pela soma dos coeficientes", key="kernel_normalize"
    )
    if normalize:
        st.caption(
            "Divide cada coeficiente pela soma para preservar a intensidade média "
            "em filtros de suavização. Soma zero não é normalizada."
        )

    revision = st.session_state.get("kernel_revision", 0)
    editor_key = f"kernel_values_{size}_{preset}_{revision}"
    if st.button("Restaurar valores iniciais do filtro", key="restore_kernel"):
        st.session_state["kernel_revision"] = revision + 1
        st.rerun()

    initial = _kernel_for_choice(size, preset)
    rows: list[list[float]] = []
    for row in range(size):
        cols = st.columns(size)
        values = [
            cols[col].number_input(
                f"k{row + 1},{col + 1}",
                value=float(initial[row, col]),
                step=0.1,
                format="%.4f",
                label_visibility="collapsed",
                key=f"{editor_key}_{row}_{col}",
            )
            for col in range(size)
        ]
        rows.append(values)
    kernel = np.asarray(rows, dtype=np.float64)
    try:
        kernel = validate_kernel(kernel)
    except (TypeError, ValueError) as error:
        st.error(str(error))
        kernel = np.zeros((size, size), dtype=np.float64)
    if normalize:
        try:
            kernel = normalize_kernel(kernel)
        except ValueError as error:
            st.warning(f"{error} O kernel foi mantido sem normalização.")
    st.session_state["kernel_effective"] = kernel
    st.session_state["kernel_signature"] = (size, preset, revision)

    st.markdown("**Kernel efetivamente aplicado**")
    st.dataframe(kernel, hide_index=True, width="stretch")
    return kernel, operation, padding, stride, normalize


def _render_fundamentals() -> None:
    st.subheader("Da vizinhança ao mapa de características")
    st.write(
        "Uma matriz de pixels armazena intensidades. Um **kernel** (ou filtro) é "
        "uma pequena matriz de pesos que percorre uma **vizinhança** da imagem. "
        "Em cada posição, multiplicamos valores correspondentes elemento a "
        "elemento e somamos os produtos; cada soma produz uma amostra do mapa de "
        "características (feature map)."
    )
    st.latex(r"Y(i,j)=\sum_u\sum_v K(u,v)\,X(i+u,j+v)\quad\text{(correlação cruzada)}")
    st.latex(
        r"Y(i,j)=\sum_u\sum_v K(u,v)\,X(i+u,j+v),\quad"
        r"K_{\mathrm{conv}}(u,v)=K(-u,-v)\quad\text{(convolução)}"
    )
    st.write(
        "Na correlação cruzada, o kernel mantém sua orientação. Na convolução "
        "matemática, ele é invertido nos dois eixos antes da soma. Para kernels "
        "simétricos os resultados coincidem; para um kernel assimétrico, como o "
        "exemplo inicial do editor, a resposta pode mudar. Bibliotecas de Deep "
        "Learning frequentemente chamam a correlação cruzada de convolução; as "
        "operações não são idênticas para kernels assimétricos."
    )
    st.markdown(
        "**Padding** define valores ao redor da imagem; **stride** define quantos "
        "pixels avançamos por cálculo. Esses parâmetros determinam as dimensões "
        "do mapa de saída."
    )
    cross = apply_filter(
        KNOWN_MATRIX,
        ASYMMETRIC_KERNEL,
        operation="Correlação cruzada",
        padding="valid",
        implementation="reference",
    )
    convolution = apply_filter(
        KNOWN_MATRIX,
        ASYMMETRIC_KERNEL,
        operation="Convolução",
        padding="valid",
        implementation="reference",
    )
    st.markdown("**Diferença visual: kernel assimétrico na matriz conhecida**")
    comparison = st.columns(2)
    comparison[0].image(
        visualize_response(cross, "Min-max"),
        caption="Correlação cruzada · kernel sem inversão",
        width="stretch",
    )
    comparison[1].image(
        visualize_response(convolution, "Min-max"),
        caption="Convolução · kernel invertido 180°",
        width="stretch",
    )
    matrices = st.columns(2)
    matrices[0].dataframe(cross, hide_index=True)
    matrices[1].dataframe(convolution, hide_index=True)


def _render_step(kernel: np.ndarray, operation: Operation, padding: Padding) -> None:
    st.subheader("Cálculo manual conferível")
    source = st.radio(
        "Matriz de entrada",
        ("Matriz conhecida 5 × 5", "Região da imagem atual"),
        horizontal=True,
        key="step_source",
    )
    if source == "Matriz conhecida 5 × 5":
        matrix = KNOWN_MATRIX.copy()
        st.caption("Matriz de intensidades escolhida para conferir as contas à mão.")
    else:
        gray = st.session_state.get("convolution_gray")
        if gray is None:
            st.info("Selecione uma imagem para usar sua região.")
            return
        height, width = gray.shape
        y = min(max(height // 2, 0), height - 1)
        x = min(max(width // 2, 0), width - 1)
        size = min(9, height, width)
        if size < kernel.shape[0]:
            st.warning("A região selecionada é menor que o kernel.")
            return
        top = min(max(0, y - size // 2), height - size)
        left = min(max(0, x - size // 2), width - size)
        matrix = gray[top : top + size, left : left + size].astype(np.float64)
        st.caption(
            f"Recorte em tons de cinza: x={left}…{left + size - 1}, "
            f"y={top}…{top + size - 1}."
        )
    st.dataframe(matrix, hide_index=True, width="content")
    try:
        out_h, out_w = output_shape(matrix.shape, kernel.shape[0], padding, 1)
    except ValueError as error:
        st.error(str(error))
        return
    coords = st.columns(2)
    row = coords[0].slider("Linha da saída", 0, out_h - 1, out_h // 2, key="step_row")
    col = coords[1].slider("Coluna da saída", 0, out_w - 1, out_w // 2, key="step_col")
    try:
        detail = step_by_step(
            matrix, kernel, row, col, operation=operation, padding=padding
        )
        full = apply_filter(
            matrix,
            kernel,
            operation=operation,
            padding=padding,
            implementation="reference",
        )
    except ValueError as error:
        st.error(str(error))
        return
    region = detail["region"]
    applied = detail["kernel"]
    products = detail["products"]
    st.markdown("1. **Região de entrada** (valores de padding já aparecem na tabela)")
    st.dataframe(region, hide_index=True)
    st.markdown("2. **Kernel aplicado**")
    st.dataframe(applied, hide_index=True)
    st.markdown("3. **Multiplicação elemento a elemento**")
    st.dataframe(products, hide_index=True)
    st.markdown("4. **Somatório dos produtos**")
    st.latex(
        rf"Y({row},{col}) = " + " + ".join(f"{value:g}" for value in products.ravel())
    )
    st.metric("Resultado bruto", f"{float(detail['raw']):.6g}")
    st.markdown("5. **Resultado visualizado**")
    st.image(
        visualize_response(full, "Min-max"),
        caption="Mapa de saída normalizado apenas para visualização",
    )
    st.caption(f"A posição detalhada coincide com o mapa final: {full[row, col]:.6g}.")


def _render_filter(
    image: np.ndarray,
    kernel: np.ndarray,
    operation: Operation,
    padding: Padding,
    stride: int,
) -> None:
    choices = ("Kernel do editor", *PREDEFINED_FILTERS)
    choice = st.selectbox("Filtro predefinido", choices, key="filter_detail")
    editor_preset = st.session_state.get("kernel_preset", "Personalizado assimétrico")
    info = (
        PREDEFINED_FILTERS.get(
            editor_preset,
            FilterInfo(
                "Personalizado assimétrico",
                kernel,
                "Kernel editável.",
                "Soma ponderada da vizinhança conforme a operação escolhida.",
                "Exploração matemática e comparação entre correlação e convolução.",
                "O resultado depende dos coeficientes escolhidos.",
            ),
        )
        if choice == "Kernel do editor"
        else PREDEFINED_FILTERS[choice]
    )
    active_kernel = kernel if choice == "Kernel do editor" else info.kernel
    st.markdown("**Matriz do kernel efetivamente usado nesta comparação**")
    st.dataframe(active_kernel, hide_index=True)
    st.markdown(
        f"**Finalidade:** {info.purpose}  \n"
        f"**Funcionamento:** {info.math}  \n"
        f"**Aplicação:** {info.application}  \n"
        f"**Limitação:** {info.limitation}"
    )
    strategy = st.selectbox(
        "Visualização da resposta",
        (
            "Clipping 0–255",
            "Min-max",
            "Magnitude absoluta",
            "Divergente positivo/negativo",
        ),
        key="filter_visualization",
    )
    if info.name == "Sobel X":
        st.info(
            "Convenção Sobel: X cresce para a direita e Y para baixo. "
            "Na correlação cruzada, o Sobel X responde positivamente a aumentos "
            "da esquerda para a direita. A convolução inverte esse sinal; a "
            "transição oposta também troca o sinal."
        )
    elif info.name == "Sobel Y":
        st.info(
            "Convenção Sobel: Y cresce para baixo. Este kernel responde a "
            "aumentos de intensidade de cima para baixo na correlação cruzada. "
            "A convolução inverte esse sinal; a transição oposta também troca "
            "o sinal."
        )
    elif info.name == "Laplaciano":
        st.info(
            "Convenção do Laplaciano: centro +4 e quatro vizinhos −1, isto é, "
            "aproximação do negativo da soma das segundas diferenças. O kernel "
            "globalmente negado teria sinal oposto."
        )
    try:
        raw, elapsed = benchmark_filter(
            image, active_kernel, operation=operation, padding=padding, stride=stride
        )
        shown = (
            visualize_diverging(raw)
            if strategy == "Divergente positivo/negativo" and raw.ndim == 2
            else visualize_response(
                raw,
                "Min-max" if strategy == "Divergente positivo/negativo" else strategy,
            )
        )
        out_h, out_w = raw.shape[:2]
    except ValueError as error:
        st.error(str(error))
        return
    columns = st.columns(2)
    columns[0].image(image, caption="Imagem original", width="stretch")
    columns[1].image(shown, caption="Imagem processada (visualização)", width="stretch")
    metrics = st.columns(5)
    metrics[0].metric("Entrada", f"{image.shape[1]} × {image.shape[0]}")
    metrics[1].metric("Saída", f"{out_w} × {out_h}")
    metrics[2].metric("Mínimo bruto", f"{raw.min():.4g}")
    metrics[3].metric("Máximo bruto", f"{raw.max():.4g}")
    metrics[4].metric("Tempo de processamento", f"{elapsed * 1000:.2f} ms")
    st.caption(
        "A conversão para exibição não altera a resposta matemática em ponto flutuante."
    )
    st.markdown(
        f"**Kernel aplicado no editor:** operação {operation.lower()} · "
        f"padding `{padding}` · stride {stride}."
    )


def _render_padding(
    image: np.ndarray,
    kernel: np.ndarray,
    operation: Operation,
    padding: Padding,
    stride: int,
) -> None:
    st.subheader("Dimensões da operação")
    st.latex(r"O=\left\lfloor\frac{N+2P-K}{S}\right\rfloor+1")
    st.write(
        "Aplicamos separadamente à altura e à largura: Hₒ = "
        "floor((H + 2P − K)/S) + 1 e Wₒ = floor((W + 2P − K)/S) + 1. "
        "Sem padding, P=0. No preenchimento zero com kernel ímpar, P=K//2 "
        "em cada lado; para stride 1, a saída tem a mesma altura e largura "
        "da entrada. Replicação e reflexão usam esse mesmo tamanho de "
        "preenchimento, mudando apenas os valores de borda."
    )
    try:
        result = filter_optimized(
            image, kernel, operation=operation, padding=padding, stride=stride
        )
        expected = output_shape(image.shape, kernel.shape[0], padding, stride)
    except ValueError as error:
        st.error(str(error))
        return
    pad = 0 if padding == "valid" else kernel.shape[0] // 2
    st.markdown(
        f"**Configuração atual:** entrada {image.shape[0]} × {image.shape[1]}, "
        f"K={kernel.shape[0]}, P={pad}, S={stride} ⇒ saída "
        f"{expected[0]} × {expected[1]}."
    )
    shown = (
        visualize_diverging(result)
        if result.ndim == 2
        else visualize_response(result, "Min-max")
    )
    st.image(
        shown, caption="Resposta divergente, sem clipping dos negativos na matemática"
    )


def _render_edges(gray: np.ndarray) -> None:
    gx, gy, magnitude = gradient_magnitude(gray, padding="replicate")
    columns = st.columns(4)
    for column, values, caption in zip(
        columns,
        (gray, gx, gy, magnitude),
        ("Imagem original", "Sobel X: Gx", "Sobel Y: Gy", "Magnitude √(Gx² + Gy²)"),
        strict=True,
    ):
        shown = (
            values.astype(np.uint8)
            if values.dtype == np.uint8
            else visualize_diverging(values)
            if caption != "Magnitude √(Gx² + Gy²)"
            else visualize_response(values, "Magnitude absoluta")
        )
        column.image(shown, caption=caption, width="stretch")
    st.latex(
        r"G_x=\text{SobelX}(I),\quad G_y=\text{SobelY}(I),\quad G=\sqrt{G_x^2+G_y^2}"
    )
    st.write(
        "Uma mudança local de intensidade produz resposta de gradiente. Gx mede "
        "variação no eixo horizontal e responde com força a bordas verticais; "
        "Gy mede variação vertical e responde a bordas horizontais. A magnitude "
        "combina ambas as direções e descarta a orientação do sinal."
    )


def _render_feature_maps(gray: np.ndarray) -> None:
    st.write(
        "Um feature map registra a resposta espacial de um kernel. Nesta "
        "demonstração os filtros são definidos manualmente; em uma CNN, kernels "
        "podem ser aprendidos durante o treinamento por otimização sobre dados. "
        "Este módulo não contém modelo de IA treinado."
    )
    kernels = (
        ("Bordas horizontais (Sobel Y)", PREDEFINED_FILTERS["Sobel Y"].kernel),
        ("Bordas verticais (Sobel X)", PREDEFINED_FILTERS["Sobel X"].kernel),
        ("Nitidez", PREDEFINED_FILTERS["Realce de nitidez"].kernel),
        ("Desfoque", PREDEFINED_FILTERS["Desfoque gaussiano"].kernel),
        ("Laplaciano", PREDEFINED_FILTERS["Laplaciano"].kernel),
    )
    columns = st.columns(len(kernels))
    for column, (name, kernel) in zip(columns, kernels, strict=True):
        result = filter_optimized(gray, kernel, padding="replicate")
        column.image(visualize_diverging(result), caption=name, width="stretch")
    use_relu = st.checkbox(
        "Comparar um mapa antes e depois da ReLU", key="feature_relu"
    )
    if use_relu:
        response = filter_optimized(
            gray, PREDEFINED_FILTERS["Sobel X"].kernel, padding="replicate"
        )
        columns = st.columns(2)
        columns[0].image(
            visualize_diverging(response),
            caption="Antes da ReLU (positivo e negativo)",
            width="stretch",
        )
        columns[1].image(
            visualize_response(relu(response), "Magnitude absoluta"),
            caption="Depois: ReLU(x) = max(0, x)",
            width="stretch",
        )
        st.latex(r"\operatorname{ReLU}(x)=\max(0,x)")


def render() -> None:
    """Renderiza o módulo 02 e executa apenas a seção selecionada."""
    st.title("02 · Convolução e filtros de imagens")
    st.write(
        "Investigue como matrizes de pesos transformam vizinhanças em respostas "
        "locais. As operações são determinísticas e executadas em CPU."
    )
    try:
        loaded = _select_image()
    except ImageLoadError as error:
        st.error(str(error))
        return
    if loaded is None:
        return
    image_mode = st.radio(
        "Representação processada",
        ("Escala de cinza", "RGB por canal"),
        horizontal=True,
        key="convolution_mode",
    )
    gray = grayscale_luma_bt601(loaded.rgb)
    image = gray if image_mode == "Escala de cinza" else loaded.rgb
    st.session_state["convolution_gray"] = gray
    st.image(
        loaded.rgb, caption=f"Imagem original · {loaded.source_name}", width="stretch"
    )
    tabs_names = (
        "Fundamentos",
        "Editor de kernel",
        "Cálculo passo a passo",
        "Filtros de imagens",
        "Padding e stride",
        "Detecção de bordas",
        "Mapas de características e CNNs",
    )
    tabs = st.tabs(tabs_names, key="image_convolution_tabs", on_change="rerun")
    active = st.session_state["image_convolution_tabs"]
    if active == "Editor de kernel":
        with tabs[1]:
            kernel, operation, padding, stride, _normalized = _render_kernel_editor()
    else:
        # Shared control values are retained from the editor after visiting it.
        size = st.session_state.get("kernel_size", 3)
        preset = st.session_state.get("kernel_preset", "Personalizado assimétrico")
        initial = _kernel_for_choice(size, preset)
        revision = st.session_state.get("kernel_revision", 0)
        editor_key = f"kernel_values_{size}_{preset}_{revision}"
        edited = np.array(
            [
                [
                    st.session_state.get(
                        f"{editor_key}_{row}_{col}", float(initial[row, col])
                    )
                    for col in range(size)
                ]
                for row in range(size)
            ],
            dtype=np.float64,
        )
        signature = (size, preset, revision)
        kernel = (
            st.session_state["kernel_effective"]
            if st.session_state.get("kernel_signature") == signature
            else edited
        )
        operation = st.session_state.get("kernel_operation", "Correlação cruzada")
        padding_choice = st.session_state.get(
            "kernel_padding", "zero · mesma dimensão no stride 1"
        )
        padding = {
            "valid · sem padding": "valid",
            "zero · mesma dimensão no stride 1": "zero",
            "replicate · replicação das bordas": "replicate",
            "reflect · reflexão das bordas": "reflect",
        }.get(padding_choice, "zero")
        stride = st.session_state.get("kernel_stride", 1)
    handlers = {
        "Fundamentos": lambda: _render_fundamentals(),
        "Cálculo passo a passo": lambda: _render_step(kernel, operation, padding),
        "Filtros de imagens": lambda: _render_filter(
            image, kernel, operation, padding, stride
        ),
        "Padding e stride": lambda: _render_padding(
            image, kernel, operation, padding, stride
        ),
        "Detecção de bordas": lambda: _render_edges(gray),
        "Mapas de características e CNNs": lambda: _render_feature_maps(gray),
    }
    if active != "Editor de kernel":
        with tabs[tabs_names.index(active)]:
            handlers[active]()
