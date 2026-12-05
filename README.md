# NeuroVision Lab

Laboratório web interativo e educacional para explorar **IA aplicada à
Computação Gráfica e Visão Computacional**. O projeto pertence à disciplina de
Computação Gráfica do curso de Engenharia de Software da Universidade do Distrito
Federal (UnDF).

## Objetivos

Apresentar conceitos matemáticos, processamento de imagens e aplicações de IA em
uma interface acessível, com execução em CPU e sem serviços pagos. Os módulos
01 (pixels), 02 (convolução e filtros), 03 (classificação), 04 (detecção),
05 (segmentação) e 06 (super-resolução) estão disponíveis para exploração
interativa.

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
- PyTorch e Torchvision com wheels CPU
- uv para dependências e lockfile
- Pytest e Ruff para desenvolvimento

## Módulos

| Módulo | Tema | Status |
| --- | --- | --- |
| 01 | Representação digital de imagens e pixels | Implementado |
| 02 | Convolução e filtros de imagens | Implementado |
| 03 | Classificação de imagens com IA | Implementado |
| 04 | Detecção de objetos | Implementado |
| 05 | Segmentação de imagens | Implementado |
| 06 | Super-resolução de imagens | Implementado |

O módulo 06 compara interpolação tradicional com ESPCN x2 pré-treinado. Os
módulos 01 e 02 incluem demonstrações determinísticas de pixels, canais,
matrizes, histogramas, quantização, convolução e filtros. O módulo 03 executa
MobileNetV3 Small pré-treinado em ImageNet-1K e o 04 usa SSDLite320 MobileNetV3
Large pré-treinado em COCO. O módulo 05 usa LR-ASPP MobileNetV3 Large, treinado
em um subconjunto do COCO com as 20 categorias do Pascal VOC. Os três modelos e
o ESPCN x2 executam localmente em CPU; o NeuroVision Lab não os treinou.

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

Requer Python 3.12 e uv. Na raiz do repositório, instale as dependências
travadas no lockfile. Torch e Torchvision vêm do índice oficial de wheels CPU:

```bash
uv sync
uv run python scripts/download_models.py
```

O script baixa por padrão os pesos dos módulos 03, 04, 05 e 06 (aprox. 35,8 MB
no total) e os coloca no cache local ignorado pelo Git. Depois disso, os modelos
funcionam sem rede. Para preparar um só modelo, use `--model classification`,
`--model detection`, `--model segmentation` ou `--model super_resolution`.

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
- [Convolução e filtros de imagens](docs/05-convolucao-filtros.md)
- [Classificação de imagens com IA](docs/06-classificacao-imagens.md)
- [Detecção de objetos com IA](docs/07-deteccao-objetos.md)
- [Segmentação de imagens com IA](docs/08-segmentacao-imagens.md)
- [Super-resolução de imagens](docs/09-super-resolucao.md)
- [Auditoria técnica e homologação](docs/10-auditoria-homologacao.md)
- [Avisos de terceiros](THIRD_PARTY_NOTICES.md)

## Licença

O código autoral é distribuído sob a licença MIT. Consulte [LICENSE](LICENSE).
