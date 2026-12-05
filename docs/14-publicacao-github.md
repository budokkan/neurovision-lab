# Plano de publicação no GitHub

Este documento prepara uma publicação futura e não executa nenhuma ação remota. Na revisão da Etapa 13, o branch era `main`, o commit examinado era `630a10c`, a árvore estava limpa e não havia remoto nem tags configuradas. Confirme novamente esses fatos antes de publicar, pois o estado local pode mudar.

## Estado e critérios

- Versão declarada no projeto: candidata `1.0.0`; não existe release/tag publicada.
- Workflow `.github/workflows/ci.yml` configurado para push e pull request, com permissão `contents: read`, Python 3.12, uv 0.13.13, lint, formatação e testes sem `integration`.
- A CI ainda não tem execução hospedada documentada. Antes de anunciar release, confirme uma execução verde no GitHub Actions.
- A homologação local registrou 128 testes, dos quais 8 usam checkpoints reais. Prepare os pesos e execute a suíte completa antes de publicar.
- `THIRD_PARTY_NOTICES.md` separa licença do código, dependências, checkpoints, datasets e foto demonstrativa. Não publique checkpoints, cache, ambientes virtuais ou imagens de terceiros sem autorização aplicável.
- README e documentação não especificam uma URL GitHub; não há URL de repositório a preencher automaticamente.

## Preparar o repositório remoto

Crie ou selecione um repositório vazio sob a conta/organização correta e substitua `<URL_DO_REPOSITORIO>` pela URL HTTPS ou SSH recebida do GitHub. A URL precisa ser definida pelo mantenedor.

```bash
git status --short
git remote -v
git log -1 --oneline
git remote add origin <URL_DO_REPOSITORIO>
git remote -v
```

Se `origin` já existir, confira destino e permissões antes de atualizá-lo. Não publique uma árvore suja sem revisão dos arquivos adicionados e removidos.

## Verificações antes do primeiro push

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
git diff --check
git status --short
```

Revise se `.cache/`, `.venv/`, dados, checkpoints e segredos estão excluídos pelo `.gitignore`. Confira links, `CITATION.cff` e atribuições. A auditoria de dependências não reconheceu as wheels CPU Torch/Torchvision; documente essa lacuna em vez de declarar ausência total de vulnerabilidades.

Após avaliação do mantenedor, o push inicial sem sobrescrever histórico seria:

```bash
git push -u origin main
```

Abra Actions, confirme o resultado do workflow e confira o conteúdo renderizado do README. Se a CI falhar, corrija e repita antes de anunciar a versão.

## Tag e release

Somente depois da avaliação final, da CI verde e da confirmação das condições de distribuição, o mantenedor pode criar uma tag anotada e enviá-la. Exemplo para execução futura:

```bash
git tag -a v1.0.0 -m "NeuroVision Lab v1.0.0"
git push origin v1.0.0
```

Em seguida, crie o release no GitHub associado à tag, com notas compatíveis com `CHANGELOG.md`, link para `CITATION.cff` e avisos de terceiros. Não anexar pesos/modelos ou imagens sem direitos confirmados. O estado candidato atual não foi marcado, enviado ou publicado.
