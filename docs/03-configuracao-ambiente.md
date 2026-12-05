# 03 — Configuração do ambiente

## Requisitos

- Ubuntu Linux (ou ambiente compatível).
- Python 3.12.
- `uv` instalado.
- Ambiente virtual local `.venv`.

O arquivo `.python-version` fixa a linha Python 3.12, e o projeto restringe a
versão suportada a Python `>=3.12,<3.13`.

## Instalação e execução

Na raiz do repositório:

```bash
uv sync --locked
uv run python scripts/download_models.py
uv run streamlit run app.py
```

O script prepara os quatro modelos por padrão. Selecione somente um com
`--model classification`, `--model detection`, `--model segmentation` ou
`--model super_resolution`. O Streamlit informa no terminal o endereço local
para abrir no navegador. Os pesos ficam em `.cache/torch/checkpoints`, ignorado
pelo Git. Com dependências e pesos já instalados, classificação, detecção,
segmentação e super-resolução funcionam offline. Em ambiente já preparado, a
instalação travada pode ser verificada com `uv sync --locked --offline`.

## Verificações

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

Para executar a análise e a formatação em conjunto: `uv run ruff format .`.
