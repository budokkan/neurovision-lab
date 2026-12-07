"""Composição das páginas e navegação principal."""

from base64 import b64encode
from pathlib import Path

import streamlit as st

from neurovision.core.config import (
    MODULES,
    PROJECT_NAME,
    ModuleInfo,
    module_page_label,
)
from neurovision.modules import (
    image_classification,
    image_convolution,
    image_detection,
    image_representation,
    image_segmentation,
    image_super_resolution,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STYLESHEET = PROJECT_ROOT / "assets" / "styles" / "main.css"
EDITORIAL = PROJECT_ROOT / "assets" / "editorial"
FONTS = PROJECT_ROOT / "assets" / "fonts"
FONT_FACES = (
    ("Instrument Serif", "InstrumentSerif-Regular.ttf", "normal", "400"),
    ("Instrument Serif", "InstrumentSerif-Italic.ttf", "italic", "400"),
    ("Instrument Sans", "InstrumentSans.ttf", "normal", "400 700"),
)
NAVIGATION_KEY = "lab_navigation"
MODULE_TITLES = (
    "Pixels e canais",
    "Convolução e filtros",
    "Classificação",
    "Detecção de objetos",
    "Segmentação",
    "Super-resolução",
)


@st.cache_data
def editorial_styles() -> str:
    """Carrega o CSS e incorpora as fontes locais para uso offline."""
    faces = []
    for family, filename, style, weight in FONT_FACES:
        source = b64encode((FONTS / filename).read_bytes()).decode("ascii")
        faces.append(
            f"@font-face {{font-family: '{family}'; font-style: {style}; "
            f"font-weight: {weight}; font-display: swap; "
            f"src: url(data:font/ttf;base64,{source}) format('truetype');}}"
        )
    return "\n".join([*faces, STYLESHEET.read_text(encoding="utf-8")])


def configure_page() -> None:
    """Define metadados da página e aplica o estilo local."""
    st.set_page_config(
        page_title=PROJECT_NAME,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="auto",
    )
    try:
        stylesheet = editorial_styles()
    except OSError:
        st.warning("Não foi possível carregar a folha de estilos da interface.")
    else:
        st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


def render_sidebar() -> str:
    """Renderiza o menu e devolve a página selecionada."""
    with st.sidebar:
        st.markdown(
            '<div class="lab-brand">NeuroVision Lab</div>',
            unsafe_allow_html=True,
        )
        st.caption("Computação Gráfica · UnDF")
        labels = {"Início": "Início"}
        labels.update(
            (module_page_label(module), f"{module.number:02d} · {title}")
            for module, title in zip(MODULES, MODULE_TITLES, strict=True)
        )
        return st.radio(
            "Índice do laboratório",
            tuple(labels),
            key=NAVIGATION_KEY,
            format_func=labels.__getitem__,
        )


def select_module(module: ModuleInfo) -> None:
    """Atualiza a navegação lateral a partir de um botão da página inicial."""
    st.session_state[NAVIGATION_KEY] = module_page_label(module)


def render_home() -> None:
    """Exibe a abertura editorial e os atalhos para os seis experimentos."""
    with st.container(key="editorial-home"):
        photo = b64encode((EDITORIAL / "escada.jpg").read_bytes()).decode("ascii")
        document = (EDITORIAL / "home.html").read_text(encoding="utf-8")
        script = (EDITORIAL / "analysis.js").read_text(encoding="utf-8")
        st.html(
            document.replace("{{PHOTO}}", photo).replace("{{SCRIPT}}", script),
            unsafe_allow_javascript=True,
        )
        st.html('<h2 id="experimentos" class="editorial-heading">Experimentos</h2>')
        featured, index = st.columns([1, 1], gap="large")
        with featured, st.container(key="editorial-feature"):
            st.html(
                f'<img src="data:image/jpeg;base64,{photo}" alt="" '
                'class="editorial-feature-image">'
            )
            st.button(
                "Convolução e filtros →",
                key="open_module_2",
                width="stretch",
                on_click=select_module,
                args=(MODULES[1],),
            )
        with index, st.container(key="editorial-index"):
            for module, title in zip(MODULES, MODULE_TITLES, strict=True):
                if module.number == 2:
                    continue
                st.button(
                    f"{title} →",
                    key=f"open_module_{module.number}",
                    width="stretch",
                    on_click=select_module,
                    args=(module,),
                )

        st.html(
            f'<footer class="editorial-footer"><strong>{PROJECT_NAME}</strong>'
            "<span>Engenharia de Software · UnDF</span>"
            '<span class="editorial-footer-credits">'
            "Giovanna Duarte — Direção visual do front · "
            "João Pedro — Desenvolvimento técnico · Tiago e Camila — Equipe"
            "</span></footer>"
        )


def render_module_page(module: ModuleInfo) -> None:
    """Exibe a página informativa de um módulo ainda não implementado."""
    st.title(f"{module.number:02d} · {module.title}")
    st.info("Este módulo está em desenvolvimento.")
    st.write(module.summary)
    st.caption(
        "A página apresenta o tema previsto para o laboratório. "
        "As demonstrações e algoritmos ainda não foram implementados."
    )


def main() -> None:
    """Inicializa a página e direciona para a tela escolhida."""
    configure_page()
    selection = render_sidebar()
    if selection == "Início":
        render_home()
        return

    st.button(
        "← Voltar ao início",
        key="back_to_home",
        on_click=st.session_state.update,
        kwargs={NAVIGATION_KEY: "Início"},
    )

    renderers = {
        1: image_representation.render,
        2: image_convolution.render,
        3: image_classification.render,
        4: image_detection.render,
        5: image_segmentation.render,
        6: image_super_resolution.render,
    }
    for index, module in enumerate(MODULES):
        if selection == module_page_label(module):
            st.html(f'<p class="editorial-plate">Prancha {module.number:02d}</p>')
            if render := renderers.get(module.number):
                render()
            else:
                render_module_page(module)
            render_next_plate(index)
            return

    st.error("A página selecionada não foi encontrada.")


def render_next_plate(index: int) -> None:
    """Liga o fim da prancha ao próximo experimento ou ao início."""
    with st.container(key="editorial-next"):
        if index + 1 < len(MODULES):
            target = MODULES[index + 1]
            st.button(
                f"Prancha {target.number:02d} → {MODULE_TITLES[index + 1]}",
                key="next_plate",
                width="stretch",
                on_click=select_module,
                args=(target,),
            )
        else:
            st.button(
                "← Voltar à página inicial",
                key="next_plate",
                width="stretch",
                on_click=st.session_state.update,
                kwargs={NAVIGATION_KEY: "Início"},
            )
