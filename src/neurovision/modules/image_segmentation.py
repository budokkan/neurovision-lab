"""Interface didática para segmentação semântica local com LR-ASPP."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import streamlit as st
from PIL import Image

from neurovision.core.image_compositing import (
    alpha_composite_rgb,
    fit_background_cover,
    gradient_background,
    preview_rgba_on_checkerboard,
    replace_background,
    rgba_foreground,
    selective_background_blur,
    semantic_overlay,
    solid_background,
)
from neurovision.core.segmentation import (
    SegmentationResult,
    binary_class_mask,
    class_color,
    colorize_mask,
    compare_binary_masks,
    png_bytes,
    prepare_segmentation_tensor,
    segment_image,
    segmentation_fingerprint,
    segmentation_json,
    semantic_statistics,
    softmax_class_axis,
    statistics_csv,
    sync_segmentation_result_state,
)
from neurovision.services.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_public_demo_image,
    load_uploaded_image,
)
from neurovision.services.segmentation_model import (
    SegmentationModelLoadError,
    get_segmentation_metadata,
    load_segmentation_model,
)


def _select_image() -> LoadedImage | None:
    source = st.radio(
        "Imagem de entrada",
        ("Foto demonstrativa licenciada (cão)", "Enviar imagem"),
        horizontal=True,
        key="segmentation_image_source",
    )
    if source == "Foto demonstrativa licenciada (cão)":
        try:
            return load_public_demo_image()
        except ImageLoadError as error:
            st.error(str(error))
            return None
    upload = st.file_uploader(
        "Envie PNG, JPG, JPEG ou WEBP (até 12 MiB)",
        type=("png", "jpg", "jpeg", "webp"),
        key="segmentation_upload",
        help=(
            "A imagem é processada em memória: máximo 8 milhões de pixels e "
            "8192 pixels em cada dimensão."
        ),
    )
    if upload is None:
        st.info("Envie uma imagem para iniciar a segmentação.")
        return None
    try:
        return load_uploaded_image(upload.getvalue(), upload.name, upload.type)
    except ImageLoadError as error:
        st.error(str(error))
        return None


def _render_fundamentals() -> None:
    st.subheader("Classificação, detecção e tipos de segmentação")
    st.markdown(
        "| Tarefa | O que prevê | Saída típica |\n"
        "| --- | --- | --- |\n"
        "| Classificação (módulo 03) | Classes da imagem inteira | cão: escore alto |\n"
        "| Detecção (módulo 04) | Classe e caixa por objeto | pessoa + caixa XYXY |\n"
        "| Segmentação semântica | Classe por pixel | mapa de rótulos |\n"
        "| Segmentação de instâncias | Máscara e identidade | pessoa 1, pessoa 2 |\n"
        "| Segmentação panóptica | Semântica e instâncias unificadas | mapa de cena |"
    )
    st.write(
        "LR-ASPP faz segmentação semântica: pixels de duas pessoas podem receber "
        "a mesma classe e não têm identificadores individuais. O backbone "
        "MobileNetV3 extrai características convolucionais; o cabeçalho Lite "
        "R-ASPP combina contexto e detalhes espaciais para produzir logits por "
        "classe e posição."
    )
    st.latex(r"M(x,y)=\operatorname*{argmax}_{c} Z(c,x,y)")
    st.latex(r"P(c,x,y)=\frac{\exp(Z(c,x,y))}{\sum_j \exp(Z(j,x,y))}")
    st.info(
        "A visualização abaixo é um exemplo matemático sintético, não uma "
        "previsão de imagem. A máscara real aparece após executar a inferência."
    )
    logits = np.asarray(
        [[[2.0, 0.0], [1.0, 0.0]], [[1.0, 3.0], [1.0, 4.0]]],
        dtype=np.float64,
    )
    probabilities = softmax_class_axis(logits)
    predicted = np.argmax(logits, axis=0)
    columns = st.columns(3)
    columns[0].markdown("**Logits sintéticos · classe × H × W**")
    columns[0].dataframe(logits.reshape(2, 4), hide_index=True)
    columns[1].markdown("**Softmax por pixel**")
    columns[1].dataframe(probabilities[1], hide_index=True)
    columns[2].markdown("**Argmax · máscara categórica**")
    columns[2].dataframe(predicted, hide_index=True)


def _render_architecture(metadata: dict[str, object]) -> None:
    st.subheader("LR-ASPP com backbone MobileNetV3 Large")
    metrics = st.columns(4)
    metrics[0].metric("Parâmetros", f"{metadata['parameters']:,}".replace(",", "."))
    metrics[1].metric("Classes com fundo", str(metadata["class_count"]))
    metrics[2].metric("Dataset", "COCO · rótulos VOC")
    metrics[3].metric("Pesos", "COCO_WITH_VOC_LABELS_V1")
    categories = metadata["categories"]
    st.write(
        "Os pesos foram treinados em um subconjunto do COCO com as 20 categorias "
        "do Pascal VOC e a classe de fundo. Não reconhecem todas as classes do "
        "COCO. Categorias oficiais: " + ", ".join(categories[1:]) + "."
    )
    st.write(
        "LR-ASPP (Lite Reduced Atrous Spatial Pyramid Pooling) usa MobileNetV3 "
        "Large como backbone eficiente e um cabeçalho leve que combina contexto "
        "em diferentes escalas. A saída contém um logit por classe e pixel."
    )
    with st.expander("Metadados e licença dos pesos"):
        st.write(f"Origem oficial: {metadata['url']}")
        st.write(f"Tamanho publicado: {metadata['file_size_mb']:.2f} MB")
        published = (
            metadata["meta"].get("_metrics", {}).get("COCO-val2017-VOC-labels", {})
        )
        st.write(
            f"mIoU publicada: {published.get('miou', '—')} · "
            f"pixel accuracy publicada: {published.get('pixel_acc', '—')}"
        )
        st.caption(
            "Métricas publicadas pelo TorchVision, não medições deste aplicativo. "
            "O software TorchVision tem licença BSD-3-Clause; pesos pré-treinados "
            "podem ter termos derivados do dataset. Consulte as referências oficiais."
        )


def _render_preprocessing(
    image: LoadedImage | None, metadata: dict[str, object]
) -> None:
    st.subheader("Pré-processamento oficial")
    if image is None:
        st.info("Selecione uma imagem para visualizar as dimensões do tensor.")
        return
    try:
        tensor = prepare_segmentation_tensor(image.rgb, metadata["transforms"])
    except (RuntimeError, TypeError, ValueError) as error:
        st.error(f"Não foi possível preparar a entrada: {error}")
        return
    height, width, channels = image.rgb.shape
    st.write(
        f"Entrada RGB uint8 em H×W×C = {height}×{width}×{channels}. "
        "weights.transforms() redimensiona o lado menor para 520 px, converte "
        "para tensor float C×H×W e normaliza com média/desvio ImageNet. Este "
        "pipeline é específico do LR-ASPP; não usa o crop do classificador nem "
        "o transform do detector."
    )
    st.write(
        f"Tensor preparado: C×H×W = {tuple(tensor.shape)}, tipo {tensor.dtype}, "
        f"faixa {tensor.min().item():.3f} a {tensor.max().item():.3f}. "
        "A dimensão de lote é adicionada para formar N×C×H×W em CPU."
    )
    if max(tensor.shape[-2:]) == 1600:
        st.caption(
            "Para controlar memória, o tensor após o transform oficial é limitado "
            "a 1600 px no maior lado. A máscara categórica volta à resolução "
            "original com interpolação por vizinho mais próximo."
        )
    st.image(image.rgb, caption=f"Imagem RGB · {image.source_name}", width="stretch")


def _run_segmentation(
    image: LoadedImage | None, fingerprint: str | None
) -> SegmentationResult | None:
    st.subheader("Segmentação real sob demanda")
    if image is None or fingerprint is None:
        st.info("Selecione uma imagem antes de iniciar a segmentação.")
        return None
    if st.button(
        "Segmentar imagem com LR-ASPP",
        type="primary",
        key="run_image_segmentation",
    ):
        try:
            with st.spinner("Carregando pesos e segmentando localmente em CPU…"):
                bundle = load_segmentation_model()
                result = segment_image(
                    image.rgb,
                    model=bundle.model,
                    transform=bundle.transform,
                    categories=bundle.categories,
                    model_name=bundle.model_name,
                    weights_name=bundle.weights_name,
                )
        except (
            SegmentationModelLoadError,
            RuntimeError,
            TypeError,
            ValueError,
            OSError,
        ) as error:
            st.error(str(error))
            st.info(
                "Para preparar o uso offline, conecte-se uma vez e execute "
                "uv run python scripts/download_models.py --model segmentation."
            )
            return None
        st.session_state["segmentation_result"] = result
        st.session_state["segmentation_result_fingerprint"] = fingerprint
        st.session_state["segmentation_model_load_seconds"] = bundle.load_seconds
        st.session_state["segmentation_weights_fetch_seconds"] = (
            bundle.weights_fetch_seconds
        )
        st.session_state["segmentation_weights_cache_hit"] = bundle.weights_cache_hit
    result = st.session_state.get("segmentation_result")
    if (
        result is None
        or st.session_state.get("segmentation_result_fingerprint") != fingerprint
    ):
        st.caption("Acione o botão para calcular uma máscara com o modelo real.")
        return None
    stats = semantic_statistics(result.mask, load_segmentation_model_categories())
    st.write(
        f"Máscara {result.mask.shape[1]}×{result.mask.shape[0]} · "
        f"{stats['class_count']} classes · "
        f"forward {result.inference_seconds * 1000:.1f} ms."
    )
    st.caption(
        "A rede retorna logits N×C×H×W. Argmax é aplicado no eixo C; IDs "
        "categóricos são redimensionados com vizinho mais próximo. Ajustes "
        "visuais não executam novamente a inferência."
    )
    return result


def load_segmentation_model_categories() -> tuple[str, ...]:
    """Consulta os rótulos oficiais sem carregar os pesos/modelo."""
    return tuple(get_segmentation_metadata()["categories"])


def _class_selection(
    result: SegmentationResult, categories: Sequence[str], key: str
) -> set[int]:
    present = set(int(value) for value in np.unique(result.mask)) - {0}
    selected = st.multiselect(
        "Classes semânticas",
        list(range(1, len(categories))),
        default=sorted(present),
        format_func=lambda class_id: categories[class_id],
        key=key,
        help="Classes de pixels, não identificadores de objetos individuais.",
    )
    return set(selected)


def _render_results(
    image: LoadedImage | None,
    result: SegmentationResult | None,
    categories: Sequence[str],
) -> None:
    st.subheader("Máscaras e estatísticas")
    if image is None or result is None:
        st.info("Execute a segmentação para visualizar seus resultados.")
        return
    stats = semantic_statistics(result.mask, categories)
    present_ids = sorted(int(value) for value in np.unique(result.mask))
    selected_ids = _class_selection(result, categories, "segmentation_visible_classes")
    opacity = st.slider(
        "Transparência da sobreposição",
        0.0,
        1.0,
        0.55,
        0.05,
        key="segmentation_overlay_alpha",
    )
    colored = colorize_mask(result.mask, categories)
    selected_mask = binary_class_mask(result.mask, selected_ids)
    overlay = semantic_overlay(image.rgb, np.asarray(colored), selected_mask, opacity)
    columns = st.columns(3)
    columns[0].image(image.rgb, caption="Imagem original", width="stretch")
    columns[1].image(colored, caption="Máscara semântica colorida", width="stretch")
    columns[2].image(overlay, caption="Sobreposição", width="stretch")
    legend = [
        f'<span style="display:inline-block;width:12px;height:12px;'
        f'background:rgb{class_color(class_id)};margin-right:5px"></span>'
        f"{categories[class_id]}"
        for class_id in present_ids
    ]
    st.markdown("**Legenda:** " + " · ".join(legend), unsafe_allow_html=True)
    st.caption(
        "ID 0 (fundo) usa cinza escuro. A máscara colorida mostra todas as classes; "
        "regiões não selecionadas na sobreposição permanecem como a imagem original."
    )
    binary = binary_class_mask(result.mask, selected_ids)
    complement = binary_class_mask(result.mask, selected_ids, invert=True)
    regions = st.columns(3)
    regions[0].image(binary, caption="Máscara binária selecionada", clamp=True)
    regions[1].image(
        np.where(binary[..., None] > 0, image.rgb, 0).astype(np.uint8),
        caption="Região selecionada",
    )
    regions[2].image(
        np.where(complement[..., None] > 0, image.rgb, 0).astype(np.uint8),
        caption="Complemento (máscara invertida)",
    )
    if not selected_ids or not np.any(binary):
        st.info("Nenhuma classe selecionada está presente na máscara.")
    st.metric("Área selecionada", f"{np.mean(binary > 0) * 100:.2f}%")
    st.dataframe(
        [
            {
                "ID": row["class_id"],
                "Classe": row["class"],
                "Pixels": row["pixels"],
                "Percentual": f"{row['percentage']:.2f}%",
            }
            for row in stats["by_class"]
        ],
        hide_index=True,
        use_container_width=True,
    )
    metrics = st.columns(4)
    metrics[0].metric("Pixels totais", f"{stats['total_pixels']:,}")
    metrics[1].metric("Classes presentes", str(stats["class_count"]))
    metrics[2].metric("Classe predominante", categories[stats["predominant_class_id"]])
    metrics[3].metric("Fundo", f"{stats['background_percentage']:.2f}%")
    st.write(
        "Percentual mede área de pixels, não quantidade de objetos. Soma por "
        f"classe: {sum(row['pixels'] for row in stats['by_class']):,} pixels."
    )
    st.latex(
        r"\operatorname{percentual}(c)="
        r"\frac{\#\{(x,y):M(x,y)=c\}}{H\cdot W}\times100"
    )
    st.markdown("**Downloads gerados em memória**")
    categorical_png = png_bytes(Image.fromarray(result.mask, mode="L"))
    downloads = (
        (
            "Máscara colorida (PNG)",
            png_bytes(colored),
            "neurovision-mascara-colorida.png",
        ),
        (
            "Máscara categórica com IDs (PNG)",
            categorical_png,
            "neurovision-mascara-ids.png",
        ),
        (
            "Máscara binária (PNG)",
            png_bytes(Image.fromarray(binary, mode="L")),
            "neurovision-mascara-binaria.png",
        ),
        (
            "Sobreposição (PNG)",
            png_bytes(Image.fromarray(overlay, mode="RGB")),
            "neurovision-sobreposicao.png",
        ),
        (
            "Estatísticas por classe (CSV)",
            statistics_csv(stats),
            "neurovision-estatisticas.csv",
        ),
        (
            "Metadados (JSON)",
            segmentation_json(result, stats, selected_ids),
            "neurovision-segmentacao.json",
        ),
    )
    for index, (label, data, filename) in enumerate(downloads):
        st.download_button(
            label,
            data,
            file_name=filename,
            mime="text/csv"
            if filename.endswith(".csv")
            else ("application/json" if filename.endswith(".json") else "image/png"),
            key=f"segmentation_download_{index}",
        )
    st.caption(
        "A máscara colorida é para visualização. A máscara categórica preserva "
        "IDs 0–20 como valores de pixel para processamento."
    )
    st.caption(
        f"Modelo {result.model_name} · {result.weights_name} · CPU · "
        f"pré-processamento {result.preprocess_seconds * 1000:.1f} ms · "
        f"forward {result.inference_seconds * 1000:.1f} ms · "
        f"argmax e resize {result.postprocess_seconds * 1000:.1f} ms."
    )


def _render_alpha() -> None:
    st.subheader("Composição alfa")
    st.latex(r"I_{resultado}=\alpha I_{frente}+(1-\alpha)I_{fundo}")
    st.markdown(
        "- Máscara binária: seleciona pixels com valores 0 ou 1.\n"
        "- Máscara contínua: alfa fracionário que suaviza transições.\n"
        "- Canal alfa: transparência associada a cada pixel; RGB + alfa = RGBA.\n"
        "- Imagem RGB: três canais de cor sem transparência própria."
    )
    alpha = st.slider("Alfa didático", 0.0, 1.0, 0.5, 0.1, key="alpha_math_demo")
    front = np.full((1, 1, 3), 200, dtype=np.uint8)
    back = np.full((1, 1, 3), 40, dtype=np.uint8)
    mixed = alpha_composite_rgb(front, back, alpha)
    st.write(
        f"Exemplo: frente (200, 200, 200), fundo (40, 40, 40), α={alpha:.1f} "
        f"→ RGB {tuple(int(value) for value in mixed[0, 0])}. Calcula em float "
        "e arredonda ao inteiro mais próximo."
    )
    st.caption(
        "A composição didática usa RGB codificado por simplicidade; não equivale "
        "necessariamente a compor em espaço de luz linear."
    )


def _render_background(
    image: LoadedImage | None,
    result: SegmentationResult | None,
    categories: Sequence[str],
) -> None:
    st.subheader("Remoção e substituição de fundo")
    if image is None or result is None:
        st.info("Execute a segmentação para selecionar o primeiro plano.")
        return
    selected = _class_selection(result, categories, "segmentation_background_classes")
    binary = binary_class_mask(result.mask, selected)
    if not selected or not np.any(binary):
        st.info("Nenhuma classe selecionada está presente nesta imagem.")
    rgba = rgba_foreground(image.rgb, binary)
    preview = preview_rgba_on_checkerboard(rgba)
    columns = st.columns(2)
    columns[0].image(rgba, caption="PNG RGBA transparente", width="stretch")
    columns[1].image(preview, caption="Prévia quadriculada", width="stretch")
    st.download_button(
        "Baixar foreground transparente (PNG)",
        png_bytes(rgba),
        file_name="neurovision-primeiro-plano.png",
        mime="image/png",
        key="segmentation_download_transparent",
    )
    st.caption(
        "Isto usa segmentação semântica, não image matting. Cabelos, pelos, "
        "transparências e objetos finos podem ter bordas imperfeitas."
    )
    mode = st.radio(
        "Novo fundo",
        ("Cor sólida", "Gradiente local", "Imagem enviada"),
        horizontal=True,
        key="segmentation_background_mode",
    )
    width, height = image.rgb.shape[1], image.rgb.shape[0]
    background: np.ndarray | None = None
    if mode == "Cor sólida":
        color = st.color_picker("Cor do fundo", "#25324A", key="seg_bg_color")
        background = solid_background(color, (width, height))
    elif mode == "Gradiente local":
        first = st.color_picker("Cor inicial", "#0C6B8A", key="seg_gradient_a")
        second = st.color_picker("Cor final", "#181B3A", key="seg_gradient_b")
        background = gradient_background(
            tuple(bytes.fromhex(first.lstrip("#"))),
            tuple(bytes.fromhex(second.lstrip("#"))),
            (width, height),
        )
    else:
        upload = st.file_uploader(
            "Imagem para o fundo (PNG/JPG/WEBP; limites de upload padrão)",
            type=("png", "jpg", "jpeg", "webp"),
            key="segmentation_background_upload",
        )
        if upload is not None:
            try:
                bg_loaded = load_uploaded_image(
                    upload.getvalue(), upload.name, upload.type
                )
                background = fit_background_cover(bg_loaded.rgb, (width, height))
            except ImageLoadError as error:
                st.error(str(error))
        st.caption(
            "A imagem é ajustada em cover: mantém proporção e usa recorte central "
            "para preencher as dimensões da imagem principal."
        )
    if background is not None:
        feather = st.slider(
            "Suavização da borda (raio em pixels)",
            0.0,
            12.0,
            0.0,
            0.5,
            key="segmentation_feather",
        )
        composed = replace_background(
            image.rgb, background, binary, feather_radius=feather
        )
        columns = st.columns(3)
        columns[0].image(image.rgb, caption="Original")
        columns[1].image(binary, caption="Máscara", clamp=True)
        columns[2].image(background, caption="Novo fundo")
        st.image(composed, caption="Composição final", width="stretch")
        st.download_button(
            "Baixar composição com novo fundo (PNG)",
            png_bytes(Image.fromarray(composed, mode="RGB")),
            file_name="neurovision-fundo-substituido.png",
            mime="image/png",
            key="segmentation_download_background",
        )


def _render_blur(
    image: LoadedImage | None,
    result: SegmentationResult | None,
    categories: Sequence[str],
) -> None:
    st.subheader("Desfoque seletivo do fundo")
    st.write(
        "A segmentação identifica regiões; um filtro gaussiano desfoca o fundo; "
        "a composição gráfica combina as imagens. O efeito é visual e não simula "
        "a física de uma lente nem profundidade real."
    )
    if image is None or result is None:
        st.info("Execute a segmentação para aplicar o desfoque.")
        return
    selected = _class_selection(result, categories, "segmentation_blur_classes")
    mask = binary_class_mask(result.mask, selected)
    radius = st.slider(
        "Intensidade do desfoque",
        0.0,
        24.0,
        8.0,
        1.0,
        key="segmentation_blur_radius",
    )
    blurred = selective_background_blur(image.rgb, mask, radius)
    columns = st.columns(2)
    columns[0].image(image.rgb, caption="Antes", width="stretch")
    columns[1].image(blurred, caption="Depois", width="stretch")
    st.download_button(
        "Baixar desfoque seletivo (PNG)",
        png_bytes(Image.fromarray(blurred, mode="RGB")),
        file_name="neurovision-desfoque-seletivo.png",
        mime="image/png",
        key="segmentation_download_blur",
    )


def _render_metrics() -> None:
    st.subheader("Métricas e limitações")
    st.markdown(
        "- Pixel accuracy: proporção de pixels classificados corretamente.\n"
        "- IoU por classe: interseção sobre união entre previsão e referência.\n"
        "- mIoU: média das IoUs das classes avaliadas.\n"
        "- Dice: medida de sobreposição relacionada à F1."
    )
    st.latex(r"IoU=\frac{TP}{TP+FP+FN}\qquad Dice=\frac{2TP}{2TP+FP+FN}")
    st.write(
        "Exemplo matemático sintético com máscaras 4×4. Sem máscara de referência "
        "rotulada, o app não calcula métrica real. Política para ambas vazias: "
        "IoU=Dice=1 (coincidem); denominador positivo sem interseção: zero."
    )
    reference = np.asarray(
        [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=bool,
    )
    prediction = np.asarray(
        [[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
        dtype=bool,
    )
    metrics = compare_binary_masks(reference, prediction)
    columns = st.columns(2)
    columns[0].image(reference.astype(np.uint8) * 255, caption="Referência sintética")
    columns[1].image(prediction.astype(np.uint8) * 255, caption="Previsão sintética")
    st.write(
        f"TP={metrics.true_positive}, FP={metrics.false_positive}, "
        f"FN={metrics.false_negative}, interseção={metrics.intersection}, "
        f"união={metrics.union}, IoU={metrics.iou:.3f}, Dice={metrics.dice:.3f}."
    )
    st.caption(
        "Referência publicada dos pesos: mIoU 57,9 e pixel accuracy 91,2 em "
        "COCO-val2017-VOC-labels; não são resultados medidos pelo laboratório. "
        "A segmentação semântica pode falhar em limites, oclusões e classes fora "
        "do vocabulário treinado."
    )


def render() -> None:
    st.title("05 · Segmentação de imagens com IA")
    st.markdown(
        "Classifique pixels com LR-ASPP MobileNetV3 Large, visualize máscaras e "
        "use-as em composições gráficas. Todo o processamento é local."
    )
    try:
        metadata = get_segmentation_metadata()
    except SegmentationModelLoadError as error:
        st.error(str(error))
        return
    image = _select_image()
    fingerprint = segmentation_fingerprint(image.rgb) if image else None
    sync_segmentation_result_state(st.session_state, fingerprint)
    result = st.session_state.get("segmentation_result")
    if (
        result is not None
        and st.session_state.get("segmentation_result_fingerprint") != fingerprint
    ):
        result = None
    tabs = st.tabs(
        [
            "Fundamentos",
            "Arquitetura LR-ASPP",
            "Pré-processamento",
            "Segmentação interativa",
            "Máscaras e estatísticas",
            "Composição alfa",
            "Fundos",
            "Desfoque",
            "Métricas e limites",
        ]
    )
    with tabs[0]:
        _render_fundamentals()
    with tabs[1]:
        _render_architecture(metadata)
    with tabs[2]:
        _render_preprocessing(image, metadata)
    with tabs[3]:
        result = _run_segmentation(image, fingerprint)
    with tabs[4]:
        _render_results(image, result, metadata["categories"])
    with tabs[5]:
        _render_alpha()
    with tabs[6]:
        _render_background(image, result, metadata["categories"])
    with tabs[7]:
        _render_blur(image, result, metadata["categories"])
    with tabs[8]:
        _render_metrics()
