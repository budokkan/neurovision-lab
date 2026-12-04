# Changelog

## Etapa 08 — 2026-12-04

- Classificação local em CPU com MobileNetV3 Small e pesos oficiais
  ImageNet-1K V1, carregados sob demanda e cacheados.
- Pré-processamento Torchvision, visualização de tensores, logits, Softmax,
  Top-1/Top-5, métricas temporais e seção educacional de CNN.
- Dependências CPU explicitamente roteadas pelo uv; script para baixar pesos
  verificados e executar offline.
- Testes unitários e de integração com inferência real dos pesos oficiais.

## Etapa 07 — 2026-12-04

- Módulo 02 interativo para convolução matemática e correlação cruzada, editor
  3 × 3/5 × 5, sete filtros clássicos e demonstração passo a passo.
- Padding zero, replicação e reflexão, stride 1–3, detecção Sobel e mapas de
  características com opção ReLU.
- Núcleo float64 com implementação didática e caminho otimizado OpenCV; testes
  numéricos, de regressão do módulo 01 e renderização Streamlit.
- Documentação matemática e arquitetural da etapa 07.

## Próxima versão — 2026-12-04

- Módulo 01 interativo para representar e analisar pixels RGB.
- Geração local de imagens exemplo e carregamento seguro de uploads.
- Explorador de pixels, canais, conversões em cinza, matrizes, histogramas e
  quantização uniforme.
- Testes de algoritmos e validação de imagem.

## 0.1.0 — 2026-12-04

- Estrutura inicial do pacote e aplicação Streamlit.
- Página inicial e navegação pelas seis páginas em desenvolvimento.
- Configuração de dependências com uv, lint, formatação e testes.
- Documentação inicial, licença MIT e tema escuro.
