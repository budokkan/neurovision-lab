"""Composição das páginas e navegação principal."""

from pathlib import Path

import streamlit as st

from neurovision.core.config import (
    COURSE,
    MODULES,
    PROJECT_NAME,
    TEAM_MEMBERS,
    UNIVERSITY,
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


def configure_page() -> None:
    """Define metadados da página e aplica o estilo local."""
    st.set_page_config(
        page_title=PROJECT_NAME,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    try:
        stylesheet = STYLESHEET.read_text(encoding="utf-8")
    except OSError:
        st.warning("Não foi possível carregar a folha de estilos da interface.")
    else:
        st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


def render_sidebar() -> str:
    """Renderiza o menu e devolve a página selecionada."""
    with st.sidebar:
        st.markdown(f"## 🧠 {PROJECT_NAME}")
        st.caption("Laboratório de Computação Gráfica e Visão Computacional")
        options = ["Início", *(module_page_label(module) for module in MODULES)]
        return st.radio("Navegação", options, label_visibility="visible")


def render_home() -> None:
    """Apresenta o resumo do projeto e o estado dos módulos."""
    st.title(PROJECT_NAME)
    st.markdown(
        "Um laboratório web interativo para aprender conceitos matemáticos, "
        "processamento de imagens e aplicações de inteligência artificial."
    )
    st.markdown(
        f"**{UNIVERSITY}**  \n"
        f"{COURSE}  \n"
        "Seminário: **IA para Computação Gráfica e Visão Computacional**"
    )

    st.subheader("Módulos do laboratório")
    columns = st.columns(3)
    for index, module in enumerate(MODULES):
        with columns[index % len(columns)]:
            st.markdown(
                f'<div class="module-card"><div class="module-number">'
                f"{module.number:02d}</div><h3>{module.title}</h3>"
                f'<p>{module.summary}</p><span class="module-status">'
                f"{module.status}</span></div>",
                unsafe_allow_html=True,
            )

    st.subheader("Sobre o projeto")
    st.write(
        "O objetivo acadêmico é demonstrar, de forma acessível, como técnicas "
        "de computação gráfica, visão computacional e IA se relacionam. O módulo "
        "01 explora pixels, 02 demonstra convolução e filtros, e 03 usa um "
        "modelo pré-treinado para classificar imagens, 04 localiza objetos com "
        "SSDLite, 05 classifica pixels com LR-ASPP e 06 compara interpolação "
        "com super-resolução ESPCN x2."
    )
    st.markdown(
        "**Tecnologias iniciais:** Python 3.12, Streamlit, NumPy, Pillow e OpenCV."
    )
    st.markdown(f"**Integrantes:** {' · '.join(TEAM_MEMBERS)}")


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

    for module in MODULES:
        if selection == module_page_label(module):
            if module.number == 1:
                image_representation.render()
                return
            if module.number == 2:
                image_convolution.render()
                return
            if module.number == 3:
                image_classification.render()
                return
            if module.number == 4:
                image_detection.render()
                return
            if module.number == 5:
                image_segmentation.render()
                return
            if module.number == 6:
                image_super_resolution.render()
                return
            render_module_page(module)
            return

    st.error("A página selecionada não foi encontrada.")
