"""Verificações iniciais de importação, navegação e estrutura."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from neurovision import __version__
from neurovision.core.config import MODULES, module_page_label
from neurovision.ui import app

ROOT = Path(__file__).resolve().parents[1]


def test_main_modules_import_and_version_is_defined() -> None:
    """Os módulos principais devem poder ser importados."""
    assert __version__ == "1.0.0"
    assert callable(app.main)


def test_navigation_has_six_distinct_module_pages() -> None:
    """Cada módulo deve ter um rótulo distinto disponível para navegação."""
    labels = [module_page_label(module) for module in MODULES]
    assert len(labels) == 6
    assert len(set(labels)) == 6
    assert labels[0].startswith("01 ·")
    assert labels[-1].startswith("06 ·")


def test_all_six_modules_are_implemented() -> None:
    from neurovision.core.config import MODULES

    statuses = {module.number: module.status for module in MODULES}
    assert all(statuses[number] == "Implementado" for number in range(1, 6))
    assert statuses[6] == "Implementado"


def test_project_structure_and_streamlit_configuration_exist() -> None:
    """Arquivos essenciais da aplicação devem existir."""
    expected_paths = (
        "app.py",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".streamlit/config.toml",
        ".github/workflows/ci.yml",
        "THIRD_PARTY_NOTICES.md",
        "docs/10-auditoria-homologacao.md",
        "assets/styles/main.css",
        "src/neurovision/core",
        "src/neurovision/modules",
        "src/neurovision/services",
        "src/neurovision/ui",
        "tests",
        "docs/01-planejamento.md",
        "docs/02-arquitetura.md",
        "docs/03-configuracao-ambiente.md",
        "docs/07-deteccao-objetos.md",
        "docs/08-segmentacao-imagens.md",
        "docs/09-super-resolucao.md",
        "src/neurovision/modules/image_super_resolution.py",
    )
    assert all((ROOT / path).exists() for path in expected_paths)


def test_application_configuration_declares_python_312() -> None:
    """Metadados do projeto devem limitar o runtime à linha Python 3.12."""
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.12,<3.13"' in project
    streamlit_config = (ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
    assert "gatherUsageStats = false" in streamlit_config


def test_streamlit_home_and_module_one_render_without_exceptions() -> None:
    """Home e o módulo 01 devem renderizar e expor a navegação prevista."""
    app_test = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app_test.exception
    assert any(
        '<header class="editorial-header">' in item.proto.body
        and "NeuroVision Lab" in item.proto.body
        for item in app_test.get("html")
    )
    assert len(app_test.radio) == 1
    assert app_test.radio[0].value == "Início"

    app_test.radio[0].set_value("01 · Representação digital de imagens e pixels")
    app_test.run(timeout=15)

    assert not app_test.exception
    assert len(app_test.tabs) == 8
    assert "O que é uma imagem digital?" in [item.value for item in app_test.subheader]

    assert any("Prancha 01</p>" in item.proto.body for item in app_test.get("html"))
    app_test.button(key="next_plate").click().run(timeout=15)
    assert not app_test.exception
    assert app_test.title[0].value.startswith("02 ·")
