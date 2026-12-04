"""Interface educacional para classificação real com MobileNetV3 Small."""

from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image

from neurovision.core.classification import (
    ClassificationResult,
    classify_image,
    image_fingerprint,
    prepare_image,
    sync_image_result_state,
)
from neurovision.services.classification_model import (
    ModelLoadError,
    get_model_metadata,
    load_classifier_model,
)
from neurovision.services.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_uploaded_image,
)


def _select_image() -> LoadedImage | None:
    """Carrega upload pela rotina segura que também atende módulos 01 e 02."""
    upload = st.file_uploader(
        "Envie uma imagem PNG, JPG, JPEG ou WEBP (até 12 MiB)",
        type=("png", "jpg", "jpeg", "webp"),
        key="classification_upload",
        help=(
            "Limites reutilizados dos módulos anteriores: 12 MiB, 8 milhões de "
            "pixels e 8192 pixels por dimensão. O arquivo é processado em memória."
        ),
    )
    if upload is None:
        st.info(
            "Envie uma imagem para classificar. Imagens de demonstração não estão "
            "incluídas porque ainda não há arquivos de exemplo com origem e licença "
            "verificadas no projeto."
        )
        return None
    try:
        return load_uploaded_image(upload.getvalue(), upload.name, upload.type)
    except ImageLoadError as error:
        st.error(str(error))
        return None


def _render_fundamentals() -> None:
    st.subheader("Classificação: uma imagem, uma distribuição de classes")
    st.write(
        "Um classificador recebe pixels, transforma-os no formato usado durante "
        "o treinamento e calcula uma pontuação para cada categoria aprendida. "
        "Este módulo executa MobileNetV3 Small com os pesos oficiais "
        "ImageNet-1K V1 em CPU; não gera previsões simuladas."
    )
    st.latex(r"z=f_\theta(x),\qquad p_i=\operatorname{Softmax}(z)_i")
    st.markdown(
        "- **Imagem:** tensor de pixels de entrada.\n"
        "- **Logits:** pontuações reais produzidas pela camada de classificação, "
        "antes do Softmax.\n"
        "- **Classe:** índice associado ao rótulo oficial do ImageNet.\n"
        "- **Top-1:** classe com maior probabilidade calculada.\n"
        "- **Top-5:** as cinco classes de maior pontuação, em ordem decrescente."
    )
    st.info(
        "Probabilidade é uma pontuação normalizada pelo Softmax, não uma "
        "confiança calibrada nem uma garantia de acerto. A acurácia é uma métrica "
        "medida sobre um conjunto rotulado; não é calculada para um upload isolado."
    )
    st.caption(
        "Os rótulos são obtidos diretamente de "
        "MobileNet_V3_Small_Weights.IMAGENET1K_V1.meta['categories']; a interface "
        "preserva o nome oficial em inglês."
    )


def _render_architecture() -> None:
    st.subheader("MobileNetV3 Small")
    try:
        metadata = get_model_metadata()
    except ModelLoadError as error:
        st.error(str(error))
        return
    metrics = st.columns(4)
    metrics[0].metric("Parâmetros", f"{metadata['parameters']:,}".replace(",", "."))
    metrics[1].metric("Classes ImageNet", str(metadata["classes"]))
    metrics[2].metric("Entrada", "1 × 3 × 224 × 224")
    metrics[3].metric("Pesos", metadata["weights"].rsplit(".", 1)[-1])
    st.write(
        "MobileNetV3 é uma CNN projetada para eficiência. Camadas convolucionais "
        "aplicam filtros aprendidos; convoluções depthwise tratam cada canal "
        "separadamente e convoluções pointwise 1 × 1 combinam canais. Blocos "
        "residuais invertidos expandem canais, aplicam a operação espacial e "
        "projetam para a saída, com conexões residuais quando as formas permitem."
    )
    st.write(
        "Blocos Squeeze-and-Excitation agregam informação espacial e recalibram "
        "canais. MobileNetV3 combina ativações como ReLU e hard-swish. No fim, "
        "pooling adaptativo agrega as dimensões espaciais e a camada classificadora "
        "produz um logit para cada classe."
    )
    st.write(
        "No módulo 02, os kernels Sobel, blur e nitidez foram escritos à mão. "
        "Na CNN, os filtros são tensores de parâmetros ajustados no treinamento. "
        "Convoluções depthwise e pointwise são operações da rede, mas a classificação "
        "depende do conjunto de pesos aprendidos completo."
    )
    st.caption(
        f"Identificação: {metadata['name']} · {metadata['weights']} · "
        f"arquivo publicado: {metadata['file_size_mib']:.3f} MB · "
        f"referência do construtor: torchvision.models.mobilenet_v3_small."
    )
    with st.expander("Metadados oficiais do modelo"):
        st.write(f"URL dos pesos: {metadata['url']}")
        metrics = metadata["meta"]["_metrics"]["ImageNet-1K"]
        st.write(f"Acurácia publicada ImageNet-1K Top-1: {metrics['acc@1']:.3f}%")
        st.write(f"Acurácia publicada ImageNet-1K Top-5: {metrics['acc@5']:.3f}%")
        st.caption("Métricas publicadas pelo Torchvision, não medidas neste projeto.")


def _render_preprocessing(image: np.ndarray, source_name: str) -> None:
    st.subheader("Pipeline oficial de inferência")
    try:
        metadata = get_model_metadata()
        trace = prepare_image(Image.fromarray(image), metadata["transforms"])
    except (ModelLoadError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Não foi possível preparar a visualização: {error}")
        return

    image_columns = st.columns(3)
    image_columns[0].image(
        image,
        caption=f"1. Original · {source_name} · H×W×C={image.shape}",
        width="stretch",
    )
    image_columns[1].image(
        trace.resized,
        caption=f"2. Resize oficial · tamanho resultante {trace.resized.size}",
        width="stretch",
    )
    image_columns[2].image(
        trace.cropped,
        caption=f"3. Recorte central · {trace.cropped.width}×{trace.cropped.height}",
        width="stretch",
    )
    st.write(
        "Resize mantém a proporção e ajusta o lado menor para o tamanho "
        f"configurado `{trace.resize_size}`; o crop central produz "
        f"`{trace.crop_size}`. O transform completo `weights.transforms()` "
        "produz o tensor de inferência mostrado a seguir."
    )
    st.markdown(
        f"**4. Tensor RGB antes da normalização:** forma C×H×W = "
        f"`{tuple(trace.rgb_tensor.shape)}`; conversão de uint8 para float "
        "em [0, 1]."
    )
    st.latex(r"x' = \frac{x - \mu}{\sigma}")
    st.write(
        f"**5. Normalização oficial por canal:** média `μ={trace.mean}` e "
        f"desvio-padrão `σ={trace.std}`. Normalizar ajusta a escala dos valores; "
        "resize/crop alteram dimensões e conteúdo espacial. São operações distintas."
    )
    st.markdown(
        f"**6. Tensor normalizado:** C×H×W = "
        f"`{tuple(trace.normalized_tensor.shape)}`; após adicionar batch: "
        f"N×C×H×W = `{tuple(trace.batched_tensor.shape)}`."
    )
    st.caption(
        "A tabela mostra apenas uma pequena amostra numérica do canal vermelho. "
        "Um tensor normalizado não é uma imagem RGB convencional e não é exibido "
        "como se seus valores fossem intensidades de cor."
    )
    sample_columns = st.columns(2)
    sample_columns[0].markdown("**Tensor RGB em [0, 1], canal R**")
    sample_columns[0].dataframe(trace.rgb_tensor[0, :5, :5].numpy(), hide_index=True)
    sample_columns[1].markdown("**Tensor normalizado, canal R**")
    sample_columns[1].dataframe(
        trace.normalized_tensor[0, :5, :5].numpy(), hide_index=True
    )
    st.caption("Modelo espera exatamente 1 × 3 × 224 × 224 em CPU.")


def _render_predictions(loaded: LoadedImage | None, fingerprint: str | None) -> None:
    st.subheader("Classificação interativa real")
    if loaded is None or fingerprint is None:
        st.info("Envie uma imagem antes de solicitar uma classificação.")
        return
    submitted = st.button(
        "Classificar imagem com MobileNetV3 Small",
        type="primary",
        key="run_image_classification",
    )
    if submitted:
        try:
            with st.spinner(
                "Carregando o modelo (primeiro uso pode baixar "
                "9,8 MB de pesos oficiais)..."
            ):
                bundle = load_classifier_model()
            result = classify_image(
                Image.fromarray(loaded.rgb),
                model=bundle.model,
                transform=bundle.transform,
                labels=bundle.labels,
            )
        except (ModelLoadError, RuntimeError, TypeError, ValueError, OSError) as error:
            st.error(str(error))
            st.info(
                "Se o cache ainda não foi preparado, conecte-se à internet e execute "
                "uv run python scripts/download_models.py; depois a inferência "
                "é offline."
            )
            return
        st.session_state["classification_result"] = result
        st.session_state["classification_fingerprint"] = fingerprint
        st.session_state["classification_model_load_seconds"] = bundle.load_seconds
        st.session_state["classification_weights_fetch_seconds"] = (
            bundle.weights_fetch_seconds
        )
        st.session_state["classification_weights_cache_hit"] = bundle.weights_cache_hit

    result: ClassificationResult | None = st.session_state.get("classification_result")
    if (
        result is None
        or st.session_state.get("classification_fingerprint") != fingerprint
    ):
        st.caption("O resultado será exibido aqui após você acionar a classificação.")
        return

    st.image(
        loaded.rgb,
        caption=f"Imagem analisada · {loaded.source_name}",
        width="stretch",
    )
    top1 = result.predictions[0]
    st.success(
        f"Top-1: **{top1.label}** · probabilidade Softmax {top1.probability * 100:.2f}%"
    )
    chart_data = {
        "Classe (rótulo ImageNet em inglês)": [p.label for p in result.predictions],
        "Probabilidade (%)": [p.probability * 100 for p in result.predictions],
    }
    st.markdown("**Top-5 em ordem decrescente**")
    st.bar_chart(
        chart_data,
        x="Classe (rótulo ImageNet em inglês)",
        y="Probabilidade (%)",
        horizontal=True,
    )
    st.dataframe(
        [
            {
                "Rank": rank,
                "Índice ImageNet": p.index,
                "Classe original (inglês)": p.label,
                "Probabilidade Softmax": f"{p.probability * 100:.4f}%",
            }
            for rank, p in enumerate(result.predictions, start=1)
        ],
        hide_index=True,
    )
    timing = st.columns(5)
    timing[0].metric(
        "Carregamento inicial",
        f"{st.session_state.get('classification_model_load_seconds', 0.0):.2f} s",
    )
    fetch_time = st.session_state.get("classification_weights_fetch_seconds")
    timing[1].metric(
        "Download dos pesos",
        "já em cache" if fetch_time is None else f"{fetch_time:.2f} s",
    )
    timing[2].metric("Pré-processamento", f"{result.preprocess_seconds * 1000:.2f} ms")
    timing[3].metric("Inferência CPU", f"{result.inference_seconds * 1000:.2f} ms")
    timing[4].metric("Pós-processamento", f"{result.postprocess_seconds * 1000:.2f} ms")
    st.caption(
        f"Modelo: MobileNetV3 Small · {result.input_shape} · CPU · "
        "pesos oficiais IMAGENET1K_V1. O carregamento inicial é medido uma vez "
        "pelo cache do processo; não é repetido a cada rerun."
    )
    probabilities_sum = sum(result.probabilities)
    st.caption(
        f"Verificação: {len(result.logits)} logits · "
        f"soma Softmax = {probabilities_sum:.10f}."
    )


def _render_softmax() -> None:
    st.subheader("Logits, Softmax e ordenação")
    st.latex(
        r"\operatorname{Softmax}(z_i) = "
        r"\frac{\exp(z_i)}{\sum_j \exp(z_j)}"
    )
    st.write(
        "Logits são valores reais sem limite de 0 a 1. Softmax, implementado pelo "
        "PyTorch, converte logits em valores não negativos cuja soma é 1. O ranking "
        "ordena esses valores; Top-1 é o primeiro e Top-5 reúne os cinco primeiros. "
        "A implementação do framework é numericamente estável."
    )
    st.write(
        "As probabilidades desta página só aparecem após inferência real da imagem. "
        "Elas não são probabilidades calibradas: um modelo pode atribuir pontuação "
        "alta a uma classe incorreta ou a uma imagem fora das classes conhecidas."
    )
    result = st.session_state.get("classification_result")
    fingerprint = st.session_state.get("classification_fingerprint")
    current = st.session_state.get("classification_current_fingerprint")
    if result is not None and fingerprint == current:
        st.markdown("**Top-5 desta inferência**")
        st.dataframe(
            [
                {
                    "Classe": p.label,
                    "Logit": result.logits[p.index],
                    "Softmax": p.probability,
                }
                for p in result.predictions
            ],
            hide_index=True,
        )
    else:
        st.info("Classifique uma imagem na seção Classificação para ver valores reais.")


def _render_training_inference() -> None:
    st.subheader("Treinamento e inferência são etapas diferentes")
    columns = st.columns(2)
    columns[0].markdown(
        "### Treinamento\n"
        "1. Reunir imagens e rótulos.\n"
        "2. Fazer forward pass.\n"
        "3. Comparar logits e rótulos com uma função de perda.\n"
        "4. Calcular gradientes por backpropagation.\n"
        "5. Atualizar pesos com um otimizador e repetir."
    )
    columns[1].markdown(
        "### Inferência\n"
        "1. Usar um modelo com pesos já treinados.\n"
        "2. Aplicar o pré-processamento esperado.\n"
        "3. Fazer forward pass sem atualizar pesos.\n"
        "4. Interpretar logits e ordenar classes."
    )
    st.info(
        "O NeuroVision Lab não treinou este MobileNetV3. O módulo usa pesos "
        "pré-treinados publicados pelo Torchvision para fins educacionais."
    )


def _render_limitations() -> None:
    st.subheader("Escopo e limitações")
    st.markdown(
        "- As categorias são as 1.000 classes do ImageNet-1K; o modelo não "
        "identifica qualquer conceito ou objeto existente.\n"
        "- Pode classificar incorretamente; os dados de treinamento podem conter "
        "vieses. Iluminação, enquadramento, oclusão e domínio diferente "
        "afetam a saída.\n"
        "- Softmax pode produzir pontuação alta mesmo para conteúdo desconhecido "
        "(fora da distribuição).\n"
        "- Classificação atribui categorias à imagem inteira; não localiza cada "
        "objeto. Detecção retorna posições e categorias de objetos.\n"
        "- A entrada é uma imagem por vez; não há avaliação de acurácia do usuário "
        "nem conjunto de validação incluído."
    )


def render() -> None:
    """Renderiza o módulo sem carregar o modelo até solicitação explícita."""
    st.title("03 · Classificação de imagens com IA")
    st.write(
        "Classifique uma imagem localmente com MobileNetV3 Small e pesos oficiais "
        "ImageNet-1K. O modelo só é carregado após você pedir uma classificação."
    )
    loaded = _select_image()
    fingerprint: str | None = None
    if loaded is not None:
        fingerprint = image_fingerprint(loaded.rgb)
    sync_image_result_state(st.session_state, fingerprint)

    tab_names = (
        "Fundamentos",
        "MobileNetV3",
        "Pré-processamento",
        "Classificação",
        "Softmax",
        "Treinamento × inferência",
        "Limitações",
    )
    tabs = st.tabs(
        tab_names,
        key="image_classification_tabs",
        on_change="rerun",
    )
    active = st.session_state["image_classification_tabs"]
    handlers = {
        "Fundamentos": _render_fundamentals,
        "MobileNetV3": _render_architecture,
        "Pré-processamento": lambda: (
            _render_preprocessing(loaded.rgb, loaded.source_name)
            if loaded is not None
            else st.info("Envie uma imagem para inspecionar o pré-processamento.")
        ),
        "Classificação": lambda: _render_predictions(loaded, fingerprint),
        "Softmax": _render_softmax,
        "Treinamento × inferência": _render_training_inference,
        "Limitações": _render_limitations,
    }
    with tabs[tab_names.index(active)]:
        handlers[active]()
