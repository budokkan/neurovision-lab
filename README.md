# NeuroVision Lab

[![CI](https://github.com/budokkan/neurovision-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/budokkan/neurovision-lab/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/budokkan/neurovision-lab?display_name=tag)](https://github.com/budokkan/neurovision-lab/releases/tag/v1.0.0)

Laboratório web interativo e educacional para explorar **Inteligência Artificial aplicada à Computação Gráfica e à Visão Computacional**. O projeto foi desenvolvido para a disciplina de Computação Gráfica do curso de Engenharia de Software da Universidade do Distrito Federal (UnDF).

> **Estado:** [Release estável v1.0.0 publicada](https://github.com/budokkan/neurovision-lab/releases/tag/v1.0.0) e marcada como Latest. O repositório é público; `main` e a tag `v1.0.0` apontam para `f200b2d765c49e53c4a227673c3ee915059fe8d0`.

## Interface editorial

![Página inicial do NeuroVision Lab com comparador da escada e mesa de análise](assets/editorial/preview.webp)

## Objetivos

- Apresentar como imagens digitais são representadas e processadas.
- Relacionar operações matriciais, convolução e filtros a tarefas de visão computacional.
- Demonstrar classificação, detecção, segmentação e super-resolução com modelos pré-treinados executados localmente em CPU.
- Permitir experimentação interativa sem serviço de inferência pago.

## Equipe

- Tiago
- Giovanna Duarte — direção visual do front, incluindo a linguagem editorial, tipografia, paleta, composição das páginas e tratamento das imagens.
- João Pedro — responsabilidade pelo desenvolvimento técnico registrada no projeto.
- Camila

As contribuições individuais de Tiago e Camila ainda não foram detalhadas neste documento.

## Módulos

| Módulo | Conteúdo | Implementação |
| --- | --- | --- |
| 01 | Pixels, canais RGB, escala de cinza, matrizes, histogramas e quantização | Algoritmos didáticos e imagens de demonstração geradas localmente |
| 02 | Convolução/correlação, filtros, padding, stride, bordas e mapas de características | Núcleo NumPy e visualizações passo a passo |
| 03 | Classificação de imagens | MobileNetV3 Small, pesos ImageNet-1K V1 |
| 04 | Detecção de objetos | SSDLite320 MobileNetV3 Large, pesos COCO V1 |
| 05 | Segmentação semântica | LR-ASPP MobileNetV3 Large, pesos COCO com rótulos VOC |
| 06 | Ampliação e super-resolução | Vizinho mais próximo, bilinear, bicúbica e ESPCN x2 |

Os quatro modelos são pré-treinados por terceiros. O NeuroVision Lab não os treinou. O módulo 05 usa uma variante com 20 categorias Pascal VOC; isso não significa que os pesos tenham sido treinados somente no VOC.

## Arquitetura

```mermaid
flowchart TD
    U[Pessoa usuária] --> W[Interface Streamlit]
    W --> M[Módulos 01–06]
    M --> C[Núcleo de processamento NumPy / OpenCV]
    M --> S[Serviços de inferência PyTorch / OpenCV DNN]
    S --> K[Checkpoints locais verificados]
    W --> X[Imagens e resultados em memória]
```

A aplicação é executada localmente. Os checkpoints são baixados explicitamente para `.cache/torch/checkpoints`, pasta ignorada pelo Git. Depois que dependências e pesos estão preparados, a inferência dos modelos não requer conexão externa.

## Requisitos e instalação

Ambiente validado: Linux x86_64, Python 3.12 e CPU. Windows, macOS, CUDA e outras configurações não foram validados. É necessário instalar [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run python scripts/download_models.py
uv run streamlit run app.py
```

Abra o endereço local informado pelo Streamlit (por padrão, `http://localhost:8501`). Para encerrar, use `Ctrl+C` no terminal.

O script baixa os quatro checkpoints por padrão. Para preparar apenas um:

```bash
uv run python scripts/download_models.py --model classification
uv run python scripts/download_models.py --model detection
uv run python scripts/download_models.py --model segmentation
uv run python scripts/download_models.py --model super_resolution
```

Os quatro arquivos de origem ocupam aproximadamente **35,8 MiB (37,6 MB)**. O ESPCN é adaptado localmente para o OpenCV DNN; o checkpoint de origem permanece intacto. O script confere integridade e grava os downloads de forma atômica. `uv sync --locked --offline` funciona quando todos os artefatos de dependência já estão no cache local.

## Validação e resultados observados

No ambiente descrito em [Auditoria técnica e homologação](docs/10-auditoria-homologacao.md), foram aprovados 128 testes, incluindo 8 integrações com checkpoints reais. A execução de inferência integrada foi feita em CPU, com acesso externo bloqueado, e os quatro modelos carregados no mesmo processo.

| Modelo | Inferência após aquecimento | Saída observada no ensaio documentado |
| --- | ---: | --- |
| MobileNetV3 Small | 0,052 s | Top-1 `Rhodesian ridgeback` |
| SSDLite320 MobileNetV3 Large | 0,145 s | 300 detecções brutas; classe `dog` presente |
| LR-ASPP MobileNetV3 Large | 0,311 s | Máscara 960 × 1280; 351.797 pixels classificados como `dog` |
| ESPCN x2 | 0,011 s | Saída 256 × 256 × 3 para entrada de teste 128 × 128 |

Esses tempos são medições de uma única máquina (Ryzen 7 5825U, 8 GB de RAM, Linux) e não representam garantia de desempenho. O pico RSS combinado medido foi 522,6 MiB. Métricas do ensaio controlado de MSE/PSNR de super-resolução estão em [docs/09](docs/09-super-resolucao.md). Métricas publicadas pelos autores dos modelos não são resultados medidos neste projeto.

Para reproduzir as verificações locais:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

Na validação final, o workflow [CI da branch main](https://github.com/budokkan/neurovision-lab/actions/runs/47567406436) passou com Ruff, formatação e 120 testes aprovados em 7,12 s; 128 foram coletados e os 8 testes de integração foram excluídos intencionalmente por dependerem dos checkpoints reais. A execução [CI da tag v1.0.0](https://github.com/budokkan/neurovision-lab/actions/runs/47567480107) também passou. Localmente, os **128 testes passaram**, incluindo as 8 integrações. A licença MIT foi reconhecida pelo GitHub para o código do repositório; os termos de bibliotecas, pesos, datasets e imagens continuam distintos e estão descritos nos avisos.

## Fundamentos matemáticos em breve

Uma imagem RGB pode ser representada por um tensor `I ∈ ℝ^(H×W×3)`. Um filtro espacial aplica uma soma ponderada local, por exemplo `Y(i,j) = Σᵤᵥ K(u,v)I(i+u,j+v)`. Redes convolucionais empilham transformações aprendidas sobre tensores; classificação agrega evidências por classe, detecção prevê caixas e rótulos, segmentação atribui rótulos a pixels, e super-resolução estima uma imagem de maior resolução. As telas apresentam as etapas e simplificações; veja o [relatório técnico](docs/12-relatorio-tecnico.md) para desenvolvimento.

## Limites conhecidos

- Saídas dependem dos dados de treinamento, classes disponíveis, qualidade e enquadramento da imagem; não são garantidas como corretas.
- Modelos e operações são demonstrativos e não substituem validação profissional.
- Upload local: até 12 MiB, 8 milhões de pixels e 8192 pixels por dimensão.
- A validação documentada cobre Linux x86_64 e CPU. O CI remoto aprovado cobre a suíte sem integrações; a suíte completa local inclui os checkpoints.
- Licenças do código, bibliotecas, checkpoints e imagens têm escopos distintos. Consulte [avisos de terceiros](THIRD_PARTY_NOTICES.md) antes de redistribuir artefatos ou ampliar o uso.

## Documentação

- [Manual do usuário](docs/11-manual-usuario.md)
- [Relatório técnico e acadêmico](docs/12-relatorio-tecnico.md)
- [Guia de demonstração de 19 minutos](docs/13-guia-demonstracao.md)
- [Plano de publicação no GitHub](docs/14-publicacao-github.md)
- [Notas da Release v1.0.0](docs/16-release-v1.0.0.md)
- [Solução de problemas](docs/15-solucao-problemas.md)
- [Planejamento](docs/01-planejamento.md) · [Arquitetura](docs/02-arquitetura.md) · [Ambiente](docs/03-configuracao-ambiente.md)
- [Pixels](docs/04-representacao-digital-imagens.md) · [Convolução](docs/05-convolucao-filtros.md) · [Classificação](docs/06-classificacao-imagens.md)
- [Detecção](docs/07-deteccao-objetos.md) · [Segmentação](docs/08-segmentacao-imagens.md) · [Super-resolução](docs/09-super-resolucao.md)
- [Auditoria técnica](docs/10-auditoria-homologacao.md) · [Contribuição](CONTRIBUTING.md) · [Avisos de terceiros](THIRD_PARTY_NOTICES.md)

## Slides de explicação da matéria

[Acesse a apresentação interativa do NeuroVision Lab](https://neurovision-drn.pages.dev/).

Material de apoio para acompanhar o seminário e revisar os conceitos de Inteligência Artificial aplicada à Computação Gráfica e à Visão Computacional. A apresentação reúne 20 slides sobre pixels e cores, filtros e convolução, redes neurais, classificação, detecção, segmentação, reconstrução e super-resolução de imagens, além de renderização, NeRF e geração por difusão.

## Citação e licença

A licença MIT se aplica ao código autoral, conforme [LICENSE](LICENSE). A citação bibliográfica do software está em [CITATION.cff](CITATION.cff). As condições dos modelos e dados devem ser avaliadas separadamente.
