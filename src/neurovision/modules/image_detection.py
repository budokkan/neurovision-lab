"""Interface acadêmica do módulo 04: detecção real e demonstrações geométricas."""

from __future__ import annotations

from collections import Counter

import streamlit as st
from PIL import Image, ImageDraw

from neurovision.core.bounding_boxes import (
    BoundingBox,
    NmsCandidate,
    intersection_area,
    intersection_over_union,
    non_maximum_suppression,
)
from neurovision.core.classification import image_fingerprint
from neurovision.core.object_detection import (
    DetectionResult,
    detect_objects,
    detections_csv,
    detections_json,
    filter_detections,
    image_png_bytes,
    render_detections,
    summarize_detections,
    sync_detection_result_state,
)
from neurovision.services.detection_model import (
    DetectionModelLoadError,
    get_detection_metadata,
    load_detection_model,
)
from neurovision.services.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_public_demo_image,
    load_uploaded_image,
)


def _select_image() -> LoadedImage | None:
    st.radio(
        "Origem da imagem",
        ("Foto licenciada de demonstração", "Enviar imagem"),
        horizontal=True,
        key="detection_image_source",
    )
    source = st.session_state["detection_image_source"]
    if source == "Foto licenciada de demonstração":
        try:
            loaded = load_public_demo_image()
        except ImageLoadError as error:
            st.error(str(error))
            return None
        st.caption(
            "Exemplo: cão junto a uma piscina. Foto de Doriguzzi, Wikimedia Commons, "
            "CC BY 4.0; redimensionada. Atribuição completa em "
            "assets/demo/ATTRIBUTION.md."
        )
        return loaded
    upload = st.file_uploader(
        "PNG, JPG, JPEG ou WEBP (até 12 MiB)",
        type=("png", "jpg", "jpeg", "webp"),
        key="detection_upload",
        help=(
            "Limites compartilhados: 12 MiB, 8 milhões de pixels e 8192 pixels "
            "por dimensão. O upload é mantido em memória, não salvo em disco."
        ),
    )
    if upload is None:
        st.info("Envie uma imagem ou escolha a foto licenciada de demonstração.")
        return None
    try:
        return load_uploaded_image(upload.getvalue(), upload.name, upload.type)
    except ImageLoadError as error:
        st.error(str(error))
        return None


def _render_fundamentals() -> None:
    st.subheader("Classificação, detecção e segmentação")
    st.dataframe(
        [
            {
                "Tarefa": "Classificação",
                "Pergunta": "O que aparece na imagem?",
                "Saída": "Classes associadas à imagem inteira",
            },
            {
                "Tarefa": "Detecção",
                "Pergunta": "O que aparece e onde?",
                "Saída": "Instâncias, classes e caixas delimitadoras",
            },
            {
                "Tarefa": "Segmentação",
                "Pergunta": "A quais classes pertencem os pixels?",
                "Saída": "Máscara ou classe para cada pixel/região",
            },
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.write(
        "Uma CNN aplica filtros aprendidos às imagens para extrair padrões em "
        "diferentes escalas: bordas e texturas nas camadas iniciais, combinações "
        "mais abstratas nas camadas seguintes. O **backbone** transforma os pixels "
        "em mapas de características; a cabeça de detecção prevê classes e posições "
        "de instâncias."
    )
    st.latex(
        r"\text{pixels}\xrightarrow{\text{CNN}}\text{características}\xrightarrow{\text{cabeças}}(\text{classes},\text{caixas})"
    )
    st.write(
        "No módulo 02, os filtros Sobel e blur foram definidos explicitamente; "
        "no módulo 03, filtros aprendidos contribuíam para uma classe da imagem "
        "inteira. Aqui, esses filtros aprendidos alimentam uma tarefa espacial: "
        "localizar múltiplas instâncias. A rede não foi treinada neste projeto."
    )
    st.info(
        "Uma classe pode aparecer em várias posições. Cada caixa corresponde a "
        "uma instância proposta pelo modelo; a pontuação indica o escore do modelo, "
        "não uma probabilidade calibrada nem garantia de acerto."
    )


def _render_architecture() -> None:
    st.subheader("SSDLite320 com backbone MobileNetV3 Large")
    try:
        meta = get_detection_metadata()
    except DetectionModelLoadError as error:
        st.error(str(error))
        return
    metrics = st.columns(4)
    metrics[0].metric("Parâmetros", f"{meta['parameters']:,}".replace(",", "."))
    metrics[1].metric("Classes COCO", str(meta["class_count"]))
    metrics[2].metric("Entrada canônica", "320 × 320")
    metrics[3].metric("Pesos", f"{meta['file_size_mib']:.1f} MB")
    st.write(
        "SSD significa *Single Shot Detector*: em uma passagem da rede, o "
        "backbone MobileNetV3 Large extrai características, e cabeças leves em "
        "vários mapas espaciais predizem classes e ajustes de caixas para caixas "
        "de referência (*default boxes*). As caixas de referência cobrem posições, "
        "escalas e proporções predefinidas; o modelo aprende deslocamentos e "
        "escores associados a elas."
    )
    st.latex(
        r"\hat{b}=b_{ref}+\Delta b,\qquad s_c=\operatorname{score}(c\mid x,b_{ref})"
    )
    st.write(
        "A classificação atribui uma categoria a cada proposta; a regressão "
        "ajusta quatro limites da caixa. O modelo então aplica seu próprio "
        "pós-processamento, incluindo NMS. A demo da seção NMS usa exemplos "
        "matemáticos separados; ela não revela ou repete a etapa interna do detector."
    )
    st.caption(
        "TorchVision publica 3.440.060 parâmetros, 0,58 GFLOPS e box mAP 21,3 "
        "no COCO-val2017 para estes pesos. São referências oficiais, não medições "
        "do NeuroVision Lab. O SSD/SSDLite é uma família específica de detectores; "
        "não é a mesma arquitetura que YOLO."
    )
    st.markdown(
        f"**Slots de metadados:** {meta['metadata_category_slots']}. O catálogo "
        f"contém índices reservados como fundo e `N/A`; as **{meta['class_count']} "
        "classes reais** são mapeadas preservando o índice oficial de cada classe."
    )
    with st.expander("Rótulos oficiais COCO"):
        st.write(", ".join(meta["labels"]))
        st.write(f"URL dos pesos: {meta['url']}")


def _render_preprocessing(image: LoadedImage | None) -> None:
    st.subheader("Pipeline específico de detecção")
    try:
        meta = get_detection_metadata()
        if image is None:
            tensor = None
        else:
            from neurovision.core.object_detection import preprocess_detection_image

            tensor = preprocess_detection_image(image.rgb, meta["transforms"])
    except (DetectionModelLoadError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Não foi possível preparar a demonstração: {error}")
        return
    st.markdown(
        "1. Pillow/serviço de imagens aplica orientação EXIF, compõe transparência "
        "e converte a entrada para **RGB**.\n"
        "2. `weights.transforms()` converte canais H×W×C em tensor float C×H×W e "
        "escala uint8 de [0, 255] para **[0, 1]**.\n"
        "3. O `GeneralizedRCNNTransform` interno do detector redimensiona mantendo "
        "proporção (min/max 320), normaliza com média `(0.5, 0.5, 0.5)` e desvio "
        "`(0.5, 0.5, 0.5)`, organiza batch/padding e ajusta as caixas de saída "
        "novamente para as dimensões de entrada."
    )
    st.warning(
        "Não se usa o resize/crop ImageNet do módulo 03. O transform público da "
        "detecção apenas prepara valores em [0, 1]; normalização e redimensionamento "
        "da rede acontecem dentro do detector. As caixas do modelo são pós-processadas "
        "para a imagem de entrada, portanto não recebem uma segunda escala aqui."
    )
    if tensor is not None:
        st.write(
            f"Imagem original: `{image.rgb.shape[1]} × {image.rgb.shape[0]}`; "
            f"tensor oficial: `{tuple(tensor.shape)}`, dtype `{tensor.dtype}`, "
            f"mínimo `{tensor.min().item():.3f}`, máximo `{tensor.max().item():.3f}`."
        )


def _render_detection(
    loaded: LoadedImage | None,
    fingerprint: str | None,
    metadata: dict[str, object] | None,
) -> None:
    st.subheader("Detecção real sob demanda")
    if loaded is None or fingerprint is None or metadata is None:
        st.info("Escolha uma imagem antes de iniciar a detecção.")
        return
    if st.button(
        "Detectar objetos com SSDLite320", type="primary", key="run_object_detection"
    ):
        try:
            with st.spinner("Carregando modelo/pesos oficiais e executando em CPU…"):
                bundle = load_detection_model()
                result = detect_objects(
                    loaded.rgb,
                    model=bundle.model,
                    transform=bundle.transform,
                    labels=bundle.weights.meta["categories"],
                    model_name=bundle.model_name,
                    weights_name=bundle.weights_name,
                )
        except (
            DetectionModelLoadError,
            RuntimeError,
            TypeError,
            ValueError,
            OSError,
        ) as error:
            st.error(str(error))
            st.info(
                "Para preparar o uso offline, conecte-se uma vez e execute "
                "`uv run python scripts/download_models.py --model detection`."
            )
            return
        st.session_state["detection_result"] = result
        st.session_state["detection_result_fingerprint"] = fingerprint
        st.session_state["detection_model_load_seconds"] = bundle.load_seconds
        st.session_state["detection_weights_fetch_seconds"] = (
            bundle.weights_fetch_seconds
        )
        st.session_state["detection_weights_cache_hit"] = bundle.weights_cache_hit

    result: DetectionResult | None = st.session_state.get("detection_result")
    if (
        result is None
        or st.session_state.get("detection_result_fingerprint") != fingerprint
    ):
        st.caption(
            "Acione o botão para executar o modelo; controles visuais não o executam."
        )
        return

    controls = st.columns(4)
    confidence = controls[0].slider(
        "Limiar de confiança", 0.0, 1.0, 0.40, 0.01, key="detection_confidence"
    )
    maximum = controls[1].slider(
        "Máximo exibido", 1, 50, 20, key="detection_max_visible"
    )
    show_labels = controls[2].checkbox(
        "Mostrar rótulos", True, key="detection_show_labels"
    )
    show_scores = controls[3].checkbox(
        "Mostrar escores", True, key="detection_show_scores"
    )
    class_options = tuple(metadata["labels"])
    selected_classes = st.multiselect(
        "Filtrar por classe (vazio = todas)",
        class_options,
        key="detection_classes",
    )
    filtered = filter_detections(
        result.detections,
        confidence_threshold=confidence,
        selected_classes=set(selected_classes) or None,
        max_detections=maximum,
    )
    annotated = render_detections(
        loaded.rgb,
        filtered,
        show_labels=show_labels,
        show_scores=show_scores,
    )
    left, right = st.columns(2)
    left.image(loaded.rgb, caption="Imagem original", width="stretch")
    right.image(
        annotated,
        caption="Detecções na escala e proporção da imagem original",
        width="stretch",
    )
    summary = summarize_detections(filtered)
    raw_count = len(result.detections)
    metrics = st.columns(5)
    metrics[0].metric("Resultados do modelo", str(raw_count))
    metrics[1].metric("Visíveis após filtros", str(summary["total"]))
    metrics[2].metric("Classe mais frequente", summary["most_frequent"] or "—")
    metrics[3].metric(
        "Tempo total forward", f"{result.inference_seconds * 1000:.1f} ms"
    )
    metrics[4].metric("Limiar de confiança", f"{confidence:.2f}")
    st.caption(
        f"Modelo: {result.model_name} · pesos {result.weights_name} · CPU · "
        f"pré-processamento público {result.preprocess_seconds * 1000:.1f} ms · "
        f"forward completo (inclui resize/normalização internos e pós-processamento "
        f"NMS do modelo) {result.inference_seconds * 1000:.1f} ms · "
        f"validação/formação das caixas {result.postprocess_seconds * 1000:.1f} ms."
    )
    if filtered:
        st.dataframe(
            [
                {
                    "ID": item.detection_id,
                    "Classe": item.label,
                    "Pontuação": item.score,
                    "X mínimo": item.box.x_min,
                    "Y mínimo": item.box.y_min,
                    "X máximo": item.box.x_max,
                    "Y máximo": item.box.y_max,
                    "Área (px²)": item.box.area,
                }
                for item in filtered
            ],
            hide_index=True,
            use_container_width=True,
        )
        counts = Counter(item.label for item in filtered)
        st.write(
            "**Objetos por classe:** "
            + " · ".join(f"{key}: {value}" for key, value in sorted(counts.items()))
        )
    elif raw_count:
        st.info(
            "Nenhuma detecção corresponde aos filtros atuais; "
            "ajuste os controles visuais."
        )
    else:
        st.info(
            "O modelo não retornou detecções para esta imagem com seu "
            "pós-processamento atual."
        )

    st.markdown(
        "A pontuação é um escore de detecção do modelo. Embora muitos detectores "
        "o representem numa escala de 0 a 1, ele não é uma probabilidade calibrada, "
        "nem precisão ou acurácia medida. Ajustar os filtros acima não executa "
        "novamente a rede; trocar a imagem descarta os resultados anteriores."
    )
    st.download_button(
        "Baixar imagem anotada (PNG)",
        image_png_bytes(annotated),
        file_name="neurovision-deteccoes.png",
        mime="image/png",
        key="download_detection_png",
    )
    st.download_button(
        "Baixar tabela (CSV)",
        detections_csv(filtered),
        file_name="neurovision-deteccoes.csv",
        mime="text/csv",
        key="download_detection_csv",
    )
    st.download_button(
        "Baixar resultados estruturados (JSON)",
        detections_json(result, filtered, confidence),
        file_name="neurovision-deteccoes.json",
        mime="application/json",
        key="download_detection_json",
    )


def _render_boxes() -> None:
    st.subheader("Bounding boxes e coordenadas")
    st.latex(r"B=(x_{min},y_{min},x_{max},y_{max})")
    st.latex(
        r"w=x_{max}-x_{min},\quad h=y_{max}-y_{min},\quad A=wh,\quad "
        r"c_x=\frac{x_{min}+x_{max}}{2},\quad c_y=\frac{y_{min}+y_{max}}{2}"
    )
    st.write(
        "A convenção é XYXY em pixels contínuos a partir do canto superior esquerdo: "
        "x cresce para a direita e y para baixo. O limite máximo é exclusivo na "
        "geometria de área. Caixas retornadas são limitadas à imagem e caixas "
        "degeneradas (largura/altura zero ou negativa) são descartadas."
    )
    st.info(
        "Após a inferência, escolha uma detecção na seção anterior para consultar "
        "coordenadas, largura, altura, área e centro na escala original; os mesmos "
        "valores são exportados em CSV/JSON."
    )


def _draw_iou_demo(
    first: BoundingBox, second: BoundingBox, width: int = 440, height: int = 300
) -> Image.Image:
    image = Image.new("RGB", (width, height), "#111827")
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle(first.xyxy, fill=(0, 190, 255, 55), outline="#12c8ff", width=3)
    draw.rectangle(second.xyxy, fill=(40, 220, 160, 55), outline="#20dfb0", width=3)
    left = max(first.x_min, second.x_min)
    top = max(first.y_min, second.y_min)
    right = min(first.x_max, second.x_max)
    bottom = min(first.y_max, second.y_max)
    if right > left and bottom > top:
        draw.rectangle((left, top, right, bottom), fill=(245, 160, 30, 145))
    draw.text((8, 8), "A", fill="#12c8ff")
    draw.text((28, 8), "B", fill="#20dfb0")
    draw.text((48, 8), "sobreposição", fill="#f5a01e")
    return image


def _render_iou() -> None:
    st.subheader("Intersection over Union (IoU)")
    st.write(
        "A IoU divide a área compartilhada de duas caixas pela área total "
        "coberta por pelo menos uma delas."
    )
    st.latex(
        r"\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad "
        r"|A\cup B|=|A|+|B|-|A\cap B|"
    )
    presets = {
        "Sobreposição parcial": ((55, 45, 240, 225), (155, 120, 355, 265)),
        "Caixas idênticas": ((55, 45, 240, 225), (55, 45, 240, 225)),
        "Sem interseção": ((55, 45, 240, 225), (280, 15, 410, 100)),
        "Uma contida na outra": ((55, 45, 240, 225), (100, 80, 180, 160)),
    }
    preset_name = st.selectbox(
        "Exemplo matemático", tuple(presets), index=0, key="iou_preset"
    )
    state_preset_key = "iou_active_preset"
    if st.session_state.get(state_preset_key) != preset_name:
        first_values, second_values = presets[preset_name]
        for key, value in zip(
            ("iou_ax1", "iou_ay1", "iou_ax2", "iou_ay2"), first_values, strict=True
        ):
            st.session_state[key] = value
        for key, value in zip(
            ("iou_bx1", "iou_by1", "iou_bx2", "iou_by2"), second_values, strict=True
        ):
            st.session_state[key] = value
        st.session_state[state_preset_key] = preset_name
    a_cols = st.columns(4)
    b_cols = st.columns(4)
    a_values = [
        a_cols[0].number_input("A · x mínimo", 0, 439, 55, key="iou_ax1"),
        a_cols[1].number_input("A · y mínimo", 0, 299, 45, key="iou_ay1"),
        a_cols[2].number_input("A · x máximo", 1, 440, 240, key="iou_ax2"),
        a_cols[3].number_input("A · y máximo", 1, 300, 225, key="iou_ay2"),
    ]
    b_values = [
        b_cols[0].number_input("B · x mínimo", 0, 439, 155, key="iou_bx1"),
        b_cols[1].number_input("B · y mínimo", 0, 299, 120, key="iou_by1"),
        b_cols[2].number_input("B · x máximo", 1, 440, 355, key="iou_bx2"),
        b_cols[3].number_input("B · y máximo", 1, 300, 265, key="iou_by2"),
    ]
    try:
        first = BoundingBox(*map(float, a_values))
        second = BoundingBox(*map(float, b_values))
    except ValueError as error:
        st.error(
            f"Caixa degenerada/inválida: {error} "
            "IoU é indefinida até corrigir os limites."
        )
        return
    overlap = intersection_area(first, second)
    iou = intersection_over_union(first, second)
    display = st.columns([1, 1])
    display[0].image(
        _draw_iou_demo(first, second),
        caption="A em ciano · B em verde · interseção em âmbar",
    )
    display[1].dataframe(
        [
            {"Medida": "Área de A", "Valor": first.area},
            {"Medida": "Área de B", "Valor": second.area},
            {"Medida": "Interseção", "Valor": overlap},
            {"Medida": "União", "Valor": first.area + second.area - overlap},
            {"Medida": "IoU", "Valor": iou},
        ],
        hide_index=True,
    )
    st.caption(
        "0 = caixas disjuntas · 1 = caixas idênticas. Uma caixa contida em outra "
        "tem IoU igual à área da menor dividida pela área da maior."
    )


def _render_nms() -> None:
    st.subheader("Non-Maximum Suppression (NMS)")
    st.write(
        "As caixas sintéticas abaixo existem para demonstrar matemática; não são "
        "saídas do detector. O algoritmo guloso ordena por escore, mantém a maior, "
        "compara IoU com as restantes, suprime sobreposições acima do limiar e repete."
    )
    st.markdown(
        "1. Escolher a caixa de maior pontuação.\n"
        "2. Calcular sua IoU com as candidatas restantes.\n"
        "3. Suprimir as que excedem o limiar.\n"
        "4. Repetir com as caixas restantes."
    )
    threshold = st.slider(
        "Limiar IoU para NMS", 0.0, 1.0, 0.45, 0.01, key="nms_threshold"
    )
    class_aware = st.checkbox("NMS por classe", True, key="nms_class_aware")
    examples = (
        NmsCandidate("A", "person", 0.94, BoundingBox(55, 65, 225, 255)),
        NmsCandidate("B", "person", 0.78, BoundingBox(90, 82, 255, 260)),
        NmsCandidate("C", "car", 0.88, BoundingBox(85, 80, 250, 245)),
        NmsCandidate("D", "person", 0.71, BoundingBox(280, 55, 425, 220)),
    )
    result = non_maximum_suppression(examples, threshold, class_aware=class_aware)
    final_kept = {item.identifier for item in result.kept}
    final_suppressed = {item.identifier for item in result.suppressed}
    nms_canvas = Image.new("RGB", (440, 300), "#111827")
    draw = ImageDraw.Draw(nms_canvas, "RGBA")
    for candidate in result.sorted_candidates:
        color = (
            (52, 211, 153, 55)
            if candidate.identifier in final_kept
            else (248, 113, 113, 55)
            if candidate.identifier in final_suppressed
            else (148, 163, 184, 55)
        )
        outline = color[:3]
        draw.rectangle(candidate.box.xyxy, fill=color, outline=outline, width=3)
        draw.text(
            (candidate.box.x_min + 4, candidate.box.y_min + 4),
            f"{candidate.identifier} · {candidate.label} · {candidate.score:.2f}",
            fill="white",
        )
    st.image(
        nms_canvas,
        caption="Verde: preservada · vermelho: suprimida · cinza: candidata",
    )
    st.caption(
        "Ordem inicial: "
        + " → ".join(
            f"{item.identifier} ({item.score:.2f}, {item.label})"
            for item in result.sorted_candidates
        )
    )
    st.write(
        "**Preservadas:** "
        + (", ".join(item.identifier for item in result.kept) or "nenhuma")
    )
    st.write(
        "**Suprimidas:** "
        + (", ".join(item.identifier for item in result.suppressed) or "nenhuma")
    )
    st.dataframe(
        [
            {
                "Selecionada": step.selected_id,
                "Comparada": step.compared_id,
                "IoU": step.iou,
                "Comparou classe?": step.compared_class,
                "Suprimiu?": step.suppressed,
            }
            for step in result.comparisons
        ],
        hide_index=True,
    )
    st.write(
        "NMS por classe compara apenas caixas da mesma categoria e mantém propostas "
        "sobrepostas de classes diferentes. NMS independente de classe compara todas. "
        "TorchVision já aplica limiar de escore, NMS e limite interno de 300 caixas "
        "por imagem antes da saída. Esta demonstração não executa novo NMS nos "
        "resultados finais e não reproduz os passos internos do detector."
    )


def _render_metrics() -> None:
    st.subheader("Métricas de avaliação e limitações")
    st.write(
        "Com caixas de referência anotadas, uma previsão pode ser verdadeiro positivo "
        "(TP) quando satisfaz classe e critério de IoU; uma detecção sem "
        "correspondência "
        "é falso positivo (FP); um objeto de referência não detectado é falso negativo "
        "(FN)."
    )
    st.latex(
        r"\operatorname{Precisão}=\frac{TP}{TP+FP},\qquad "
        r"\operatorname{Recall}=\frac{TP}{TP+FN}"
    )
    st.markdown(
        "- **Precisão (precision):** proporção das previsões positivas "
        "que são corretas.\n"
        "- **Recall:** proporção dos objetos de referência que foram encontrados.\n"
        "- **AP:** área sob a curva precisão-recall para uma classe, com "
        "matching e limiar(es) definidos.\n"
        "- **mAP:** média de APs entre classes; no protocolo COCO, também é "
        "agregada nos limiares IoU 0,50–0,95 em passos de 0,05 (inclui "
        "métricas específicas como AP50/AP75).\n"
        "- **Pontuação de confiança:** escore de uma detecção individual; "
        "não é precision, acurácia ou AP.\n"
        "- **Acurácia de classificação:** proporção de rótulos corretos em "
        "uma tarefa de classe; não mede a qualidade espacial das caixas."
    )
    st.warning(
        "Um upload isolado sem caixas anotadas não permite calcular mAP real. "
        "O box mAP 21,3 exibido na arquitetura é referência publicada "
        "para COCO-val2017, "
        "não uma avaliação feita por este projeto."
    )
    st.write(
        "Limitações: o modelo reconhece 80 classes COCO, responde melhor a cenas "
        "semelhantes ao treino, pode omitir objetos pequenos/oclusos ou confundir "
        "categorias, e tem menor desempenho de referência que detectores maiores. "
        "Resultados não são adequados a decisões críticas. A captura opcional por "
        "webcam não foi adicionada; uploads são processados localmente e não gravados."
    )
    st.markdown(
        "**Privacidade e desempenho:** CPU local; sem API, streaming ou transmissão "
        "da imagem. `st.cache_resource` guarda apenas os pesos/modelo no processo; "
        "imagem e resultado ficam no estado da sessão. O cache do modelo "
        "não grava imagens."
    )


def render() -> None:
    st.title("04 · Detecção de objetos com IA")
    st.markdown(
        "Localize múltiplas instâncias com SSDLite320 MobileNetV3 Large e pesos "
        "oficiais COCO_V1. Inferência executada localmente em CPU; você inicia o "
        "modelo com botão explícito."
    )
    loaded = _select_image()
    fingerprint = image_fingerprint(loaded.rgb) if loaded is not None else None
    sync_detection_result_state(st.session_state, fingerprint)
    try:
        metadata: dict[str, object] | None = get_detection_metadata()
    except DetectionModelLoadError as error:
        metadata = None
        st.error(str(error))
    tabs = st.tabs(
        [
            "Fundamentos",
            "Arquitetura SSDLite",
            "Pré-processamento",
            "Detecção interativa",
            "Caixas e coordenadas",
            "Intersection over Union",
            "Non-Maximum Suppression",
            "Métricas e limitações",
        ]
    )
    with tabs[0]:
        _render_fundamentals()
    with tabs[1]:
        _render_architecture()
    with tabs[2]:
        _render_preprocessing(loaded)
    with tabs[3]:
        _render_detection(loaded, fingerprint, metadata)
    with tabs[4]:
        _render_boxes()
        result: DetectionResult | None = st.session_state.get("detection_result")
        if result and result.detections:
            st.dataframe(
                [
                    {
                        "ID": item.detection_id,
                        "Classe": item.label,
                        "x_min": item.box.x_min,
                        "y_min": item.box.y_min,
                        "x_max": item.box.x_max,
                        "y_max": item.box.y_max,
                        "Largura": item.box.width,
                        "Altura": item.box.height,
                        "Área": item.box.area,
                        "Centro X": item.box.center[0],
                        "Centro Y": item.box.center[1],
                    }
                    for item in result.detections[:50]
                ],
                hide_index=True,
                use_container_width=True,
            )
    with tabs[5]:
        _render_iou()
    with tabs[6]:
        _render_nms()
    with tabs[7]:
        _render_metrics()
