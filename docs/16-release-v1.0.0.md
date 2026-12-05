# NeuroVision Lab v1.0.0 — Academic Release

**Estado:** Release estável publicada e marcada como Latest.<br>
**Repositório:** https://github.com/budokkan/neurovision-lab<br>
**Release:** https://github.com/budokkan/neurovision-lab/releases/tag/v1.0.0<br>
**Tag/commit:** `v1.0.0` → `f200b2d765c49e53c4a227673c3ee915059fe8d0`<br>
**Assets adicionais:** nenhum.

## Contexto acadêmico e objetivos

NeuroVision Lab é um laboratório web educacional do curso de Engenharia de Software da Universidade do Distrito Federal (UnDF), para o seminário de IA aplicada à Computação Gráfica e Visão Computacional. O objetivo é relacionar representação de imagens, processamento clássico e inferência de visão computacional por experimentação interativa.

## Módulos

1. Representação digital, pixels, canais, histogramas e quantização.
2. Convolução/correlação, filtros, padding, stride e bordas.
3. Classificação de imagens.
4. Detecção de objetos.
5. Segmentação semântica.
6. Interpolação e super-resolução.

Quatro modelos pré-treinados de terceiros podem ser executados localmente: MobileNetV3 Small, SSDLite320 MobileNetV3 Large, LR-ASPP MobileNetV3 Large e ESPCN x2. O projeto não treinou esses modelos.

## Tecnologias, instalação e execução

A aplicação usa Python 3.12, Streamlit, NumPy, Pillow, OpenCV, PyTorch e Torchvision. O ambiente homologado é Linux x86_64 com CPU; Windows, macOS e CUDA não foram validados. Depois de preparar dependências e pesos no cache local, as inferências funcionam offline. O primeiro download de dependências e modelos requer conexão às origens.

```bash
uv sync --locked
uv run python scripts/download_models.py
uv run streamlit run app.py
```

O Streamlit mostra o endereço local. Encerre com `Ctrl+C`. A instalação `uv sync --locked --offline` requer que as dependências já estejam em cache.

## Testes locais e remotos

A suíte local completa aprovou **128 testes**, incluindo **8 integrações** com checkpoints reais.

Na [CI final da branch `main`](https://github.com/budokkan/neurovision-lab/actions/runs/47567406436), instalação de dependências, Ruff e formatação passaram; 62 arquivos já estavam formatados. Foram **120 testes aprovados e 8 excluídos em 7,12 s**. A exclusão é intencional: os testes de integração exigem checkpoints não baixados no workflow.

A [CI da tag `v1.0.0`](https://github.com/budokkan/neurovision-lab/actions/runs/47567480107) também passou no mesmo commit, com 120 aprovados, 8 excluídos e 7,64 s. Portanto, os 128 testes completos foram executados localmente; no CI hospedado foram executados 120.

## Documentação

- README: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/README.md
- Manual do usuário: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/docs/11-manual-usuario.md
- Relatório técnico e acadêmico: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/docs/12-relatorio-tecnico.md
- Guia de demonstração: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/docs/13-guia-demonstracao.md
- Publicação: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/docs/14-publicacao-github.md
- Solução de problemas: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/docs/15-solucao-problemas.md
- Planejamento e módulos 01–06: https://github.com/budokkan/neurovision-lab/tree/v1.0.0/docs
- Auditoria técnica: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/docs/10-auditoria-homologacao.md
- Citação: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/CITATION.cff
- Avisos de terceiros: https://github.com/budokkan/neurovision-lab/blob/v1.0.0/THIRD_PARTY_NOTICES.md

## Limitações, segurança e licenciamento

As saídas dependem das classes de cada modelo e não são garantias de acerto. Os resultados de desempenho documentados vêm de uma máquina e imagens específicas; a validação acadêmica não equivale a avaliação ampla de acurácia. Uploads são tratados em memória dentro dos limites documentados. O scanner de advisories não reconheceu os wheels CPU de PyTorch/Torchvision; não há conclusão desse scanner para esses componentes.

A licença MIT cobre o código autoral. Bibliotecas, pesos pré-treinados, dados de treinamento e imagens demonstrativas têm licenças e termos próprios. A Release não redistribui checkpoints e não declara direitos comerciais ou de redistribuição sobre pesos ou datasets. Consulte os [avisos de terceiros](https://github.com/budokkan/neurovision-lab/blob/v1.0.0/THIRD_PARTY_NOTICES.md) antes de reutilizar componentes.

## Links

- Release: https://github.com/budokkan/neurovision-lab/releases/tag/v1.0.0
- Código-fonte no commit de release: https://github.com/budokkan/neurovision-lab/tree/v1.0.0
- CI da branch `main`: https://github.com/budokkan/neurovision-lab/actions/runs/47567406436
- CI da tag `v1.0.0`: https://github.com/budokkan/neurovision-lab/actions/runs/47567480107
