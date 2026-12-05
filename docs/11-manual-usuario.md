# Manual do usuário

Este manual descreve como iniciar a aplicação local e explorar seus seis módulos. O ambiente homologado é Linux x86_64, Python 3.12 e CPU.

## Preparar e iniciar

Na raiz do projeto, instale dependências e pesos:

```bash
uv sync --locked
uv run python scripts/download_models.py
uv run streamlit run app.py
```

A preparação dos quatro modelos pode levar tempo e requer rede. Para baixar somente o checkpoint necessário, use `--model classification`, `detection`, `segmentation` ou `super_resolution`. Depois de baixar os artefatos, a inferência pode ser usada offline. O aplicativo informa um endereço local no terminal; o padrão do Streamlit é `http://localhost:8501`. Encerre com `Ctrl+C`.

As imagens enviadas são processadas localmente e têm limites de 12 MiB, 8 milhões de pixels e 8192 pixels por dimensão. Use imagens próprias ou licenciadas para a demonstração.

## Módulo 01 — Pixels e representação digital

Escolha **Demonstração local** em “Fonte da imagem” e selecione Gradiente RGB, Formas geométricas, Tabuleiro quadriculado ou Gradiente em escala de cinza, ou escolha **Enviar imagem**. Explore as abas Informações, Explorador de pixels, Canais RGB, Escala de cinza, Matrizes, Histogramas e Quantização. O controle “Bits por canal” altera a quantidade de níveis da quantização. Observe como cada pixel guarda valores discretos e como a redução de níveis altera a imagem e o histograma.

## Módulo 02 — Convolução e filtros

Selecione uma demonstração ou envie imagem. Na aba Editor de kernel, escolha um filtro predefinido ou edite os coeficientes e use **Restaurar valores iniciais do filtro** para voltar ao padrão. Explore padding e stride, o cálculo passo a passo e a detecção de bordas. Compare canais e observe a saída numérica/mapa de características. Correlação cruzada (o que a interface calcula diretamente) e convolução matemática diferem pela inversão do kernel.

## Módulo 03 — Classificação

Envie uma imagem e pressione **Classificar imagem com MobileNetV3 Small**. As abas apresentam pré-processamento, classificação, logits, Softmax, resultados Top-1/Top-5 e limites. A lista é uma distribuição entre as classes disponíveis do ImageNet-1K; não é uma descrição completa da imagem nem uma probabilidade universal de acerto.

## Módulo 04 — Detecção de objetos

Escolha “Foto licenciada de demonstração” ou envie imagem. Pressione **Detectar objetos com SSDLite320**. Ajuste limiar de confiança e opções de visualização para explorar caixas e rótulos. Os controles e arquivos exportados PNG/CSV/JSON descrevem o resultado daquele processamento. Para a foto fornecida, os créditos estão em `assets/demo/ATTRIBUTION.md`.

## Módulo 05 — Segmentação

Escolha uma imagem e pressione **Segmentar imagem com LR-ASPP**. Use as abas para inspecionar máscara, classe por pixel, estatísticas, composição alfa, fundos e desfoque. Ajuste classe, opacidade e opções de composição e compare com a imagem original. A variante carregada oferece as categorias Pascal VOC; pixels de fundo e classes ausentes não devem ser interpretados como anotação de referência.

## Módulo 06 — Super-resolução

Escolha Foto licenciada, Imagem gerada localmente ou envie imagem. **Ampliar com métodos tradicionais** apresenta vizinho mais próximo, bilinear e bicúbica. **Executar super-resolução ESPCN x2** executa o modelo neural x2. Use controles de região de interesse para comparar a mesma área. A aba Experimento permite executar a comparação controlada; exports incluem os formatos oferecidos na própria tela. Para interpretar MSE/PSNR e tempos, consulte [docs/09](09-super-resolucao.md).

## Encerrar e exportar

Baixe arquivos pelo botão de exportação correspondente dentro de cada módulo. Exports são gerados em memória. Ao terminar, pare o servidor no terminal com `Ctrl+C`. Os checkpoints permanecem no cache local ignorado pelo Git.

Para problemas de instalação, download, execução ou interpretação, consulte [Solução de problemas](15-solucao-problemas.md). Para apresentação orientada por tempo, use [Guia de demonstração](13-guia-demonstracao.md).
