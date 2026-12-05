# Publicação no GitHub e encerramento da Etapa 14

## Repositório e Release

A API do GitHub confirma o repositório [budokkan/neurovision-lab](https://github.com/budokkan/neurovision-lab) como público, branch padrão `main`, licença MIT reconhecida e GitHub Pages desativado. A descrição e os 15 tópicos foram configurados. O commit de release é `f200b2d765c49e53c4a227673c3ee915059fe8d0`.

A [Release v1.0.0 — Academic Release](https://github.com/budokkan/neurovision-lab/releases/tag/v1.0.0) está publicada como Latest, não é draft nem prerelease e não contém assets adicionais. A tag anotada `v1.0.0` aponta para o mesmo commit de `main`.

## Integração contínua

Os dois runs finais foram consultados pela API e seus jobs `quality` concluíram com sucesso:

- [CI em `main`, run 47567406436](https://github.com/budokkan/neurovision-lab/actions/runs/47567406436): commit `f200b2d765c49e53c4a227673c3ee915059fe8d0`; instalação, Ruff e formatação passaram; 62 arquivos já formatados; **120 aprovados, 8 excluídos em 7,12 s**.
- [CI da tag `v1.0.0`, run 47567480107](https://github.com/budokkan/neurovision-lab/actions/runs/47567480107): mesmo commit, job `quality` aprovado; logs registram 62 arquivos formatados e **120 aprovados, 8 excluídos em 7,64 s**.

A suíte local completa aprovou **128 testes**, incluindo os **8 testes de integração** que usam checkpoints reais. O workflow hospedado executa 120 testes por desenho e exclui esses oito testes; o resultado remoto não deve ser descrito como 128 testes executados.

## Citação, documentação e conteúdo publicado

O mantenedor validou `CITATION.cff` pelo schema CFF 1.2.0 com `uvx --python 3.12 cffconvert --validate`. O arquivo identifica a versão `1.0.0`, a licença do código e o endereço do repositório.

A Release não tem assets adicionais. A auditoria do conteúdo remoto encontrou documentação, código, testes e workflow publicados, sem arquivos de checkpoints `.pth`, `.pt`, `.pb`, `.ckpt` ou `.safetensors`. Não foram publicados cache, ambiente virtual ou uploads pessoais.

## Licenciamento e ressalvas

A licença MIT do GitHub aplica-se ao código autoral. Dependências, pesos pré-treinados, datasets e imagens mantêm condições próprias. O projeto não redistribui checkpoints e não declara autorização comercial ou de redistribuição para esses pesos ou dados. A auditoria permanece **homologada com ressalvas** para demonstração acadêmica local e publicação do código-fonte com avisos. O scanner de advisories não reconheceu as wheels CPU de PyTorch/Torchvision; esse resultado não equivale a uma verificação de vulnerabilidades desses componentes. Consulte [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) e [docs/10](10-auditoria-homologacao.md).

## Encerramento

A publicação está concluída: repositório público, tag e Release `v1.0.0` confirmadas, CI de `main` e da tag aprovadas e suíte local completa aprovada. A etapa não realizou deploy da aplicação Streamlit nem configurou GitHub Pages.
