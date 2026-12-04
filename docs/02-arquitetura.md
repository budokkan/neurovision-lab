# 02 — Arquitetura

## Organização

- `app.py`: ponto de entrada para o Streamlit.
- `src/neurovision/core`: configuração e metadados compartilhados.
- `src/neurovision/modules`: espaço para páginas e futuras implementações didáticas.
- `src/neurovision/services`: espaço reservado para serviços comuns.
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
