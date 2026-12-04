# 02 — Arquitetura

## Organização

- `app.py`: ponto de entrada para o Streamlit.
- `src/neurovision/core`: configuração e metadados compartilhados.
- `src/neurovision/core/image_processing.py`: operações NumPy puras e
  determinísticas para pixels, canais, cinza, regiões, histogramas e quantização.
- `src/neurovision/modules/image_representation.py`: interface Streamlit do módulo 01.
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
- Não há pesos de modelos ou integrações externas nesta etapa.
- Uploads são decodificados em memória e limitados a 12 MiB, 8 milhões de pixels
  e 8192 pixels por dimensão. Não há cache persistente de imagens.
- Imagens com transparência são compostas sobre branco; a orientação EXIF é
  aplicada, e imagens animadas usam o primeiro quadro.
- Operações e conversões mantêm explicitamente a ordem RGB usada por Pillow.
