"""Configuração estática usada pela interface inicial."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleInfo:
    """Informações exibidas para um módulo do laboratório."""

    number: int
    title: str
    summary: str
    status: str = "Em desenvolvimento"


PROJECT_NAME = "NeuroVision Lab"
UNIVERSITY = "Universidade do Distrito Federal (UnDF)"
COURSE = "Engenharia de Software · Computação Gráfica"
TEAM_MEMBERS = ("Tiago", "Giovanna", "João Pedro", "Camila")

MODULES = (
    ModuleInfo(
        1,
        "Representação digital de imagens e pixels",
        "Como imagens são representadas por pixels e valores digitais.",
        status="Implementado",
    ),
    ModuleInfo(
        2,
        "Convolução e filtros de imagens",
        "Como operações locais transformam imagens digitais.",
        status="Implementado",
    ),
    ModuleInfo(
        3,
        "Classificação de imagens com IA",
        "Como modelos atribuem categorias a imagens.",
        status="Implementado",
    ),
    ModuleInfo(
        4,
        "Detecção de objetos",
        "Como localizar e identificar objetos em uma imagem.",
        status="Implementado",
    ),
    ModuleInfo(
        5,
        "Segmentação de imagens",
        "Como classificar pixels e usar máscaras em composições gráficas.",
        status="Implementado",
    ),
    ModuleInfo(
        6,
        "Super-resolução de imagens",
        "Como interpolação e redes neurais ampliam e estimam detalhes.",
        status="Implementado",
    ),
)


def module_page_label(module: ModuleInfo) -> str:
    """Retorna o rótulo de navegação de um módulo."""
    return f"{module.number:02d} · {module.title}"
