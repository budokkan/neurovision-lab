# Publicação no GitHub e release

## Repositório publicado

O mantenedor confirmou pela API do GitHub a publicação pública em [github.com/budokkan/neurovision-lab](https://github.com/budokkan/neurovision-lab), branch `main`, com o commit inicial `475a5375b11b4e8547449b91f54d357d1c4541bf`. A URL foi adicionada ao README e ao `CITATION.cff`.

O conector GitHub de leitura confirmou os metadados públicos e a execução CI descritos abaixo. Já o GitHub CLI local continua sem autenticação válida (`gh auth status` indica token inválido) e o transporte HTTPS deste executor falha por resolução DNS. Assim, não foi possível publicar alterações nem configurar metadados remotamente; o novo commit documental segue local.

## Integração contínua

Execução confirmada pela API de leitura: [GitHub Actions — CI, run 47560877084](https://github.com/budokkan/neurovision-lab/actions/runs/47560877084), workflow `CI`, job `quality`, conclusão `success`, no commit inicial publicado.

- Instalação de dependências travadas, Ruff e formatação: aprovados.
- 128 testes coletados; 120 selecionados e aprovados em 9,51 segundos.
- Os 8 testes de integração foram excluídos intencionalmente pela configuração do workflow, pois precisam dos checkpoints reais.
- A suíte local completa aprovou 128 testes, incluindo os 8 testes de integração.

Os logs do job confirmam instalação, lint, formatação e `120 passed, 8 deselected in 9.51s`. O resultado do run 47560877084 refere-se ao commit inicial. Depois de enviar este commit de documentação, aguarde e confira a nova execução antes de criar a tag e a release.

## Citação

O mantenedor informou que `uvx --python 3.12 cffconvert --validate` aprovou `CITATION.cff` pelo schema 1.2.0. O campo `repository-code` aponta para o repositório público. O validador não pôde ser executado novamente neste executor sem rede; portanto, após esta alteração, repita o comando acima no terminal autenticado/com acesso ao PyPI.

## Auditoria e licenciamento

A revisão local encontrou 72 arquivos rastreados, nenhum checkpoint, upload pessoal ou padrão de segredo, nenhum arquivo rastreado acima de 1 MiB e nenhum artefato de modelo nos objetos alcançáveis do histórico verificado. A árvore remota consultada tem 90 entradas e nenhuma termina em extensão de checkpoint (`.pth`, `.pt`, `.pb`, `.ckpt` ou `.safetensors`). `.cache/`, `.venv/` e caches são ignorados. A fotografia de demonstração tem atribuição CC BY 4.0 em `assets/demo/ATTRIBUTION.md`.

A MIT aplica-se ao código autoral. Bibliotecas, checkpoints, datasets e a fotografia têm termos distintos. Os avisos não concedem licença comercial ou redistribuição dos pesos. Os checkpoints não são incluídos na publicação. `pip-audit` não reconheceu as wheels CPU de PyTorch/Torchvision; consulte `THIRD_PARTY_NOTICES.md` e `docs/10-auditoria-homologacao.md`.

## Estado da release

As notas estão preparadas em [docs/16-release-v1.0.0.md](16-release-v1.0.0.md). A leitura do GitHub mostrou apenas `refs/heads/main` e a lista de Releases vazia: a tag `v1.0.0` e a Release não existem no momento da consulta. O repositório está público, com licença MIT reconhecida, branch principal `main` e GitHub Pages desativado. Os tópicos estão vazios; a descrição remota ainda não inclui a lista de tecnologias solicitada. Este executor não consegue atualizar esses dados, enviar o novo commit ou verificar a CI posterior. Não crie/substitua a tag até enviar o commit, confirmar a CI verde e repetir a checagem de ausência da tag.

## Comandos para concluir no terminal autenticado

No terminal em que `gh auth status` confirma `budokkan` e há conectividade GitHub:

```bash
gh auth status
gh api user --jq '.login'
git status --short
git push -u origin main
gh run list --repo budokkan/neurovision-lab --branch main --limit 5
```

Acompanhe o run mais recente de `main` com o ID retornado:

```bash
gh run watch ID_DO_RUN --repo budokkan/neurovision-lab --exit-status
```

Confirme os tópicos e metadados públicos:

```bash
gh repo view budokkan/neurovision-lab --json name,owner,visibility,defaultBranchRef,url,description
gh repo edit budokkan/neurovision-lab \
  --description "Laboratório educacional interativo de Inteligência Artificial aplicada à Computação Gráfica e Visão Computacional, desenvolvido com Python, Streamlit, PyTorch e OpenCV."
```

```bash
gh repo edit budokkan/neurovision-lab \
  --add-topic python --add-topic streamlit --add-topic pytorch \
  --add-topic torchvision --add-topic opencv --add-topic computer-vision \
  --add-topic computer-graphics --add-topic deep-learning \
  --add-topic image-processing --add-topic image-classification \
  --add-topic object-detection --add-topic semantic-segmentation \
  --add-topic super-resolution --add-topic education --add-topic undf
```

Antes da tag, confirme se já existe:

```bash
git ls-remote --tags origin refs/tags/v1.0.0
gh release view v1.0.0 --repo budokkan/neurovision-lab
```

Se ambas as verificações confirmarem ausência, a CI deste commit estiver verde, e o `git status --short` estiver limpo:

```bash
git tag -a v1.0.0 -m "NeuroVision Lab v1.0.0"
git push origin v1.0.0
gh release create v1.0.0 \
  --repo budokkan/neurovision-lab \
  --title "NeuroVision Lab v1.0.0 — Academic Release" \
  --notes-file docs/16-release-v1.0.0.md
```

Não anexe checkpoints, caches, ambientes virtuais nem uploads. Confirme a Release com `gh release view v1.0.0 --repo budokkan/neurovision-lab` e a tag remota com `git ls-remote --tags origin refs/tags/v1.0.0`.
