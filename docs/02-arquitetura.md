# 02 — Arquitetura

## Organização

- `app.py`: ponto de entrada para o Streamlit.
- `src/neurovision/core`: configuração e metadados compartilhados.
- `src/neurovision/core/image_processing.py`: operações NumPy puras e
  determinísticas para pixels, canais, cinza, regiões, histogramas e quantização.
- `src/neurovision/core/convolution.py`: validação, convolução e correlação,
  padding, stride, filtros, visualização de respostas, gradiente e ReLU.
- `src/neurovision/core/classification.py`: transformações oficiais, formato de
  entrada, Softmax, ranking Top-5 e fingerprint/invalidação de resultados.
- `src/neurovision/modules/image_representation.py`: interface Streamlit do módulo 01.
- `src/neurovision/modules/image_convolution.py`: interface Streamlit do módulo 02.
- `src/neurovision/modules/image_classification.py`: interface do módulo 03.
- `src/neurovision/services/classification_model.py`: carregamento/cache do
  MobileNetV3 Small e metadados dos pesos oficiais.
- `scripts/download_models.py`: preparação offline do checkpoint verificado.
- `src/neurovision/services/image_loader.py`: validação, orientação EXIF e
  normalização de imagens carregadas ou de demonstração.
- `src/neurovision/modules`: páginas e futuras implementações didáticas.
- `src/neurovision/services`: serviços comuns de entrada e preparação de dados.
- `src/neurovision/ui`: composição da interface e navegação.
- `assets/styles`: estilos visuais locais.
- `tests`: verificações automatizadas da fundação do projeto.
- `docs`: decisões e instruções do projeto.

## Decisões técnicas

- Streamlit oferece interface web local em Python com baixa complexidade operacional.
- O layout `src` separa o pacote instalável dos arquivos da raiz.
- Os metadados de módulos ficam em uma configuração única, reutilizada pelo menu,
  cards e páginas.
- OpenCV usa a variante headless para evitar dependências de interface gráfica do
  sistema. O processamento será executado em CPU.
- `uv` gerencia as dependências e o lockfile; ferramentas de qualidade ficam no
  grupo de desenvolvimento.
- O tema usa a configuração nativa do Streamlit e CSS local para os cards.
- Os módulos 01 e 02 não inicializam o modelo de classificação. Torch/Torchvision
  são importados sob demanda; MobileNetV3 é carregado após ação explícita.
- O modelo e os pesos são cacheados por processo com `st.cache_resource`; imagens
  e resultados permanecem no estado da sessão, e a previsão é invalidada ao trocar
  a imagem.
- Torch/Torchvision usam o índice CPU explícito do PyTorch somente para esses
  pacotes; o restante continua no índice PyPI padrão.
- O checkpoint oficial fica em `.cache/torch/checkpoints`, ignorado pelo Git, e
  usa verificação de hash fornecida pelo Torch Hub.
- Uploads são decodificados em memória e limitados a 12 MiB, 8 milhões de pixels
  e 8192 pixels por dimensão. Não há cache persistente de imagens.
- Imagens com transparência são compostas sobre branco; a orientação EXIF é
  aplicada, e imagens animadas usam o primeiro quadro.
- Operações e conversões mantêm explicitamente a ordem RGB usada por Pillow.
- Convolução usa `cv2.filter2D` em float64; a implementação de referência usa
  loops explícitos em matrizes pequenas e é limitada a 1 milhão de operações.
- Kernels aceitos são quadrados de tamanho 3 ou 5. A dimensão de saída é
  calculada por eixo com `floor((N + 2P - K) / S) + 1`; padding não é assimétrico.
- O caminho otimizado não cria uma matriz de janelas (im2col) intermediária; o
  stride é aplicado ao amostrar os centros da resposta filtrada.
