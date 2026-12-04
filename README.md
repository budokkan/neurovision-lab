# NeuroVision Lab

Laboratório web interativo e educacional para explorar **IA aplicada à
Computação Gráfica e Visão Computacional**. O projeto pertence à disciplina de
Computação Gráfica do curso de Engenharia de Software da Universidade do Distrito
Federal (UnDF).

## Objetivos

Apresentar conceitos matemáticos, processamento de imagens e aplicações de IA em
uma interface acessível, com execução planejada em CPU e sem serviços pagos.
Nesta etapa, a aplicação entrega a arquitetura e a navegação; os algoritmos ainda
estão sendo implementados gradualmente. O módulo 01, de representação digital
de imagens e pixels, está disponível para exploração interativa.

## Equipe

- Tiago
- Giovanna
- João Pedro — responsável pelo desenvolvimento
- Camila

Prazo acadêmico previsto: **07/12/2026**.

## Tecnologias

- Python 3.12
- Streamlit
- NumPy
- Pillow
- OpenCV headless
- uv para dependências e lockfile
- Pytest e Ruff para desenvolvimento

## Módulos

| Módulo | Tema | Status |
| --- | --- | --- |
| 01 | Representação digital de imagens e pixels | Implementado |
| 02 | Convolução e filtros de imagens | Em desenvolvimento |
| 03 | Classificação de imagens com IA | Em desenvolvimento |
| 04 | Detecção de objetos | Em desenvolvimento |
| 05 | Segmentação de imagens | Em desenvolvimento |
| 06 | Super-resolução de imagens | Em desenvolvimento |

Os módulos 02–06 permanecem em desenvolvimento. O módulo 01 inclui demonstrações
determinísticas de pixels, canais, escala de cinza, matrizes, histogramas e
quantização; não utiliza modelos treinados.

## Estrutura

```text
.
├── app.py
├── assets/styles/
├── docs/
├── models/
├── src/neurovision/
│   ├── core/
│   ├── modules/
│   ├── services/
│   └── ui/
└── tests/
```

## Instalação

Requer Python 3.12 e `uv`. Na raiz do repositório, instale as dependências
travadas no `uv.lock`:

```bash
uv sync
```

O projeto declara dependências de execução e um grupo `dev` separado para Pytest
e Ruff. O ambiente local `.venv` não é versionado.

## Execução

```bash
uv run streamlit run app.py
```

Use o endereço local mostrado pelo Streamlit para abrir a aplicação.

## Testes e qualidade

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## Documentação

- [Planejamento](docs/01-planejamento.md)
- [Arquitetura](docs/02-arquitetura.md)
- [Configuração do ambiente](docs/03-configuracao-ambiente.md)
- [Representação digital de imagens e pixels](docs/04-representacao-digital-imagens.md)

## Licença

O código autoral é distribuído sob a licença MIT. Consulte [LICENSE](LICENSE).
