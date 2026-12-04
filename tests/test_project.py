"""Verificações iniciais de importação, navegação e estrutura."""

from pathlib import Path

from neurovision import __version__
from neurovision.core.config import MODULES, module_page_label
from neurovision.ui import app

ROOT = Path(__file__).resolve().parents[1]


def test_main_modules_import_and_version_is_defined() -> None:
    """Os módulos principais devem poder ser importados."""
    assert __version__ == "0.1.0"
    assert callable(app.main)


def test_navigation_has_six_distinct_module_pages() -> None:
    """Cada módulo deve ter um rótulo distinto disponível para navegação."""
    labels = [module_page_label(module) for module in MODULES]
    assert len(labels) == 6
    assert len(set(labels)) == 6
    assert labels[0].startswith("01 ·")
    assert labels[-1].startswith("06 ·")


def test_project_structure_and_streamlit_configuration_exist() -> None:
    """Arquivos essenciais da aplicação devem existir."""
    expected_paths = (
        "app.py",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".streamlit/config.toml",
        "assets/styles/main.css",
        "src/neurovision/core",
        "src/neurovision/modules",
        "src/neurovision/services",
        "src/neurovision/ui",
        "tests",
        "docs/01-planejamento.md",
        "docs/02-arquitetura.md",
        "docs/03-configuracao-ambiente.md",
    )
    assert all((ROOT / path).exists() for path in expected_paths)


def test_application_configuration_declares_python_312() -> None:
    """Metadados do projeto devem limitar o runtime à linha Python 3.12."""
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.12,<3.13"' in project
    assert (ROOT / ".streamlit/config.toml").is_file()
