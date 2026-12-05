# NeuroVision Lab v1.0.0 — Academic Release

> **Notas preparadas; a criação/publicação da Release ainda precisa de confirmação no GitHub.** Os números de CI abaixo referem-se à execução 47560877084 do commit inicial publicado. A CI do commit destas notas deve passar antes do tag/release.

## Contexto acadêmico

NeuroVision Lab é um laboratório web educacional do curso de Engenharia de Software da Universidade do Distrito Federal (UnDF), para o seminário de IA aplicada à Computação Gráfica e Visão Computacional. O objetivo é relacionar representação de imagens, processamento clássico e inferência de visão computacional por experimentação interativa.

## Conteúdo

A versão reúne seis módulos:

1. Representação digital, pixels, canais, histogramas e quantização.
2. Convolução/correlação, filtros, padding, stride e bordas.
3. Classificação de imagens.
4. Detecção de objetos.
5. Segmentação semântica.
6. Interpolação e super-resolução.

Quatro modelos pré-treinados de terceiros podem ser executados localmente: MobileNetV3 Small, SSDLite320 MobileNetV3 Large, LR-ASPP MobileNetV3 Large e ESPCN x2. O projeto não treinou esses modelos.

## Execução e tecnologias

A aplicação usa Python 3.12, Streamlit, NumPy, Pillow, OpenCV, PyTorch e Torchvision. O ambiente validado é Linux x86_64 com CPU; não há validação declarada para Windows, macOS ou CUDA. Depois da preparação dos pesos no cache local, as inferências podem funcionar offline. O primeiro download de dependências/modelos exige acesso às origens.

```bash
uv sync --locked
uv run python scripts/download_models.py
uv run streamlit run app.py
```

O Streamlit mostra o endereço local. Encerre com `Ctrl+C`. A instalação offline com `uv sync --locked --offline` requer que as dependências já estejam em cache.

## Testes e CI

A suíte local completa aprovou **128 testes**, incluindo os **8 testes de integração** que usam checkpoints reais. No commit inicial publicado, o [workflow remoto CI](https://github.com/budokkan/neurovision-lab/actions/runs/47560877084) foi concluído com sucesso: 120 testes selecionados e aprovados em 9,51 segundos; os 8 testes de integração foram excluídos intencionalmente pela configuração da CI.

Esses resultados remotos descrevem o commit inicial informado pelo mantenedor, não o commit destas notas. Confirme uma execução verde para o commit final antes de publicar esta release.

## Documentação

- [README](../README.md)
- [Manual do usuário](11-manual-usuario.md)
- [Relatório técnico e acadêmico](12-relatorio-tecnico.md)
- [Guia de demonstração](13-guia-demonstracao.md)
- [Plano de publicação](14-publicacao-github.md)
- [Solução de problemas](15-solucao-problemas.md)
- [Documentação dos seis módulos](01-planejamento.md), [pixels](04-representacao-digital-imagens.md), [convolução](05-convolucao-filtros.md), [classificação](06-classificacao-imagens.md), [detecção](07-deteccao-objetos.md), [segmentação](08-segmentacao-imagens.md), [super-resolução](09-super-resolucao.md)
- [Auditoria técnica](10-auditoria-homologacao.md), [CITATION.cff](../CITATION.cff), [avisos de terceiros](../THIRD_PARTY_NOTICES.md)

Repositório: [github.com/budokkan/neurovision-lab](https://github.com/budokkan/neurovision-lab).

## Limitações e licenciamento

As saídas dependem das classes de cada modelo e não são garantias de acerto. Os resultados de desempenho documentados vêm de uma máquina e imagens específicas. A validação acadêmica local não equivale a avaliação ampla de acurácia. O scanner de advisories não reconheceu os wheels CPU de PyTorch/Torchvision.

A licença MIT cobre o código autoral. Bibliotecas, pesos pré-treinados, dados usados para treinamento e imagens demonstrativas têm licenças/termos próprios. O projeto não redistribui checkpoints nesta release e não afirma direitos comerciais ou de redistribuição sobre os pesos ou datasets. Consulte [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) antes de reutilizar componentes.

Esta versão não deve ser tratada como Release publicada até que a tag `v1.0.0`, a página da Release e o CI do commit final sejam confirmados no GitHub.
