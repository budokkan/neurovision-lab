# Changelog

## Interface editorial — 2026-12-06

- Página inicial e seis experimentos com fundo marfim, tipografia Instrument
  Serif e Instrument Sans incorporada localmente e índice editorial.
- Comparador da escada em cores, mesa de análise e navegação entre pranchas.
- Acabamentos de contraste e movimento com suporte a movimento reduzido.
- Créditos da direção visual, captura da interface no README e teste do cabeçalho.

## Etapa 14.3 — 2026-12-05

- Release estável `v1.0.0` publicada como Latest em
  `https://github.com/budokkan/neurovision-lab/releases/tag/v1.0.0`, sem assets
  adicionais; tag e `main` apontam para `f200b2d765c49e53c4a227673c3ee915059fe8d0`.
- CI final de `main`: 120 aprovados, 8 integrações excluídas, 7,12 s; Ruff e
  formatação aprovados (62 arquivos). A CI da tag também passou.
- Suíte local: 128 testes aprovados, incluindo 8 integrações. README e notas da
  Release atualizados com resultados finais e links absolutos.

## Etapa 14.2 — 2026-12-05

- Publicação inicial do código em `https://github.com/budokkan/neurovision-lab`,
  branch `main`, commit `475a5375b11b4e8547449b91f54d357d1c4541bf`.
- CI remoto desse commit aprovado: 120 testes em 9,51 s; os 8 testes de
  integração foram excluídos intencionalmente. Os 128 testes locais, incluindo
  as integrações, foram aprovados.
- README atualizado com links e badge, metadados CFF associados ao repositório
  e notas de release preparadas em `docs/16-release-v1.0.0.md`.
- Naquele registro, a tag e a Release estavam pendentes; foram concluídas na
  Etapa 14.3.

## Etapa 13 — 2026-12-05

- Documentação final para usuário, relatório técnico/acadêmico, demonstração,
  publicação futura e solução de problemas.
- README consolidado, metadados de citação em `CITATION.cff` e guia de
  contribuição; avisos de terceiros revisados para distinguir código,
  dependências, pesos, datasets e imagem licenciada.
- Nenhuma publicação, tag ou commit de release foi realizada nesta etapa.

## Etapa 12 — 2026-12-05

- Auditoria técnica, revisão de dependências, testes integrados e registro dos
  critérios e limites de homologação em `docs/10-auditoria-homologacao.md`.
- CI de pull requests e pushes com dependências travadas, Ruff, formatação e
  testes sem os checkpoints de integração.
- Correções para extensão/formato de upload, telemetria desativada por padrão e
  adaptação estrutural do grafo ESPCN com preservação reversível dos bytes.
- Versão candidata 1.0.0 e avisos de licenças de dependências, dados e modelos.

## Etapa 11 — 2026-12-05

- Módulo 06 com interpolação por vizinho mais próximo, bilinear e bicúbica,
  inferência ESPCN x2 em CPU e demonstração independente de PixelShuffle.
- Checkpoint ESPCN x2 de 86.446 bytes fixado por URL e SHA-256; preparação
  offline com download atômico e execução sem rede após o cache.
- Comparação visual com recorte comum, avaliação controlada MSE/PSNR, limites
  de memória, exportação CSV e documentação de licença, modelo e pré-processamento.
- Testes unitários e de integração com inferência real no checkpoint oficial.

## Etapa 10 — 2026-12-05

- Módulo 05 de segmentação semântica local em CPU com LR-ASPP MobileNetV3 Large
  e pesos oficiais COCO_WITH_VOC_LABELS_V1, carregados sob demanda.
- Máscaras por pixel, estatísticas, composição alfa, remoção/substituição de
  fundo, desfoque seletivo e exports PNG/CSV/JSON em memória.
- Script de preparação offline estendido; testes de operações puras e integração
  com inferência positiva na fotografia licenciada existente.
- Validação final: 113 testes aprovados sem skips; Ruff, formatação e diff-check
  sem erros; máscara real preserva dog na imagem licenciada.

## Etapa 09 — 2026-12-04

- Módulo 04 de detecção local em CPU com pesos oficiais SSDLite320
  MobileNetV3 Large COCO_V1, carregados sob demanda e em cache independente.
- Upload seguro e foto demonstrativa CC BY 4.0 atribuída; caixas, classe, escore,
  contagens, tempos, filtros de visualização e exports PNG/CSV/JSON.
- Demonstrações matemáticas de bounding boxes, IoU ajustável e NMS sintético por
  classe/independente de classe; seção sobre AP/mAP e limitações.
- Script de download para ambos os modelos e testes unitários/de integração com
  detecção positiva real em CPU.
- Revalidação em 2026-12-05: 80 testes aprovados, NMS CPU confirmado e
  benchmark de dez inferências registrado na documentação da Etapa 09.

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
- Documentação inicial, licença MIT e primeira configuração visual da interface.
