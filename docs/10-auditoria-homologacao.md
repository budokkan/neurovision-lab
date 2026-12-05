# Auditoria técnica e homologação — Etapa 12

**Data:** 05/12/2026  
**Versão candidata examinada:** 1.0.0  
**Escopo:** repositório, dependências, testes, inferência local e condições de
distribuição dos componentes. Esta etapa não publicou, implantou, enviou ou
marcou uma versão.

## Parecer

**Homologado com ressalvas para demonstração acadêmica local e publicação do
código-fonte com avisos.** Os seis módulos estão implementados, os quatro
checkpoints foram verificados e a inferência conjunta em CPU foi executada no
mesmo processo, sem acesso externo à rede. As ressalvas impedem tratar este
parecer como autorização para uso comercial ou redistribuição dos pesos e das
imagens de treinamento.

O fluxo CI foi criado, mas ainda não executou em um runner hospedado. A inspeção
foi automatizada por Streamlit `AppTest`; não houve inspeção visual em navegador.
`pip-audit` consultou advisories para os pins no PyPI; o serviço não reconheceu
os wheels CPU do PyTorch/Torchvision, portanto esses componentes permanecem sem
resultado desse scanner.

## Evidências técnicas

| Verificação | Resultado |
| --- | --- |
| Ambiente | Python 3.12.16; uv 0.13.13; Linux x86_64 |
| Dependências diretas efetivas | NumPy 2.5.5; Pillow 13.0.0; OpenCV 4.14.0; Streamlit 1.68.0; PyTorch 2.14.1+cpu; Torchvision 0.29.2+cpu; pytest 9.2.0; Ruff 0.17.6 |
| Origem dos wheels ML | Índice CPU oficial do PyTorch/Torchvision; runtime CUDA indisponível e não requerido |
| Lockfile | `uv sync --locked --offline` resolveu 52 pacotes e atualizou o pacote local para 1.0.0; Pillow e pytest foram atualizados após o scan de advisories |
| Testes | 128 aprovados, incluindo 8 testes de integração com checkpoints reais; execução completa com conexões externas bloqueadas |
| Vulnerabilidades | Após atualização, pip-audit não encontrou advisories conhecidos nas distribuições que conseguiu consultar; Torch/Torchvision foram explicitamente ignorados pelo serviço PyPI |
| Arranque | Streamlit iniciou no loopback `127.0.0.1:8505`; encerrado ao final da validação |
| Inferência integrada | Classificação, detecção, segmentação e ESPCN aquecidos e medidos no mesmo processo, mantendo os quatro modelos carregados |
| Rede durante inferência | Conexões externas bloqueadas no processo; os quatro modelos usaram os checkpoints locais já preparados |
| Armazenamento | Uploads decodificados em memória; limites de 12 MiB, 8 milhões de pixels e 8192 pixels por dimensão; checkpoints fora do Git |
| Segredos e artefatos | Revisão dos blobs acessíveis por refs não encontrou padrões de credenciais examinados nem blobs acima de 5 MiB |
| Git | Auditoria iniciada em `main`, árvore limpa, sem tags visíveis; nenhuma tag, commit ou push foi criado nesta etapa |

### Inferência em um processo

Executado sobre a foto de demonstração local de 1280 × 960, com warmup antes da
medição de cada modelo. Os tempos abaixo são desta máquina e não são promessa de
desempenho em outros equipamentos.

| Modelo | Carga do cache | Inferência após warmup | Saída observada |
| --- | ---: | ---: | --- |
| MobileNetV3 Small / ImageNet-1K | 2,857 s | 0,052 s | Top-1: `Rhodesian ridgeback` |
| SSDLite320 MobileNetV3 Large / COCO | 0,304 s | 0,145 s | 300 detecções brutas; classe `dog` presente |
| LR-ASPP MobileNetV3 Large / VOC | 0,205 s | 0,311 s | máscara 960 × 1280; 351.797 pixels classificados como `dog` |
| ESPCN x2 | 0,003 s | 0,011 s | 256 × 256 × 3 para entrada de teste 128 × 128 |

Pico RSS do processo combinado: **522,6 MiB**. Inferência ESPCN de 128 × 128 foi
usada para esse ensaio de memória; os testes de integração também executam o
modelo com a imagem de demonstração em seu recorte configurado.

### Checkpoints e integridade

Os quatro checkpoints presentes no cache local foram conferidos por tamanho e
SHA-256. As três famílias Torchvision também coincidem com o prefixo de hash
publicado em suas URLs; o checkpoint ESPCN coincide com o SHA-256 integral
fixado no código. O teste de integração do ESPCN reverte a adaptação protobuf e
compara o grafo byte a byte com o checkpoint original, além de executar
inferência em CPU.

## Achados e correções

| Severidade | Achado | Correção ou estado |
| --- | --- | --- |
| Média | Upload aceitava extensão incompatível com o formato decodificado. | Corrigido: PNG, JPEG e WebP exigem sufixo correspondente; testes cobrem PNG/JPEG divergentes. |
| Média | Streamlit coletava estatísticas de uso por padrão, observado no primeiro arranque. | Corrigido com `browser.gatherUsageStats = false`. |
| Média | Adaptador ESPCN percorria campos protobuf length-delimited de forma recursiva, podendo interpretar bytes de peso como mensagens. | Substituído por edição delimitada de `GraphDef.node[].attr`; os valores protobuf permanecem opacos e a reversão do grafo comprova igualdade byte a byte. |
| Baixa | Metadados do projeto ainda indicavam 0.1.0 apesar de a entrega estar sendo preparada como v1.0.0. | Atualizado `pyproject.toml`, módulo, teste e lockfile para versão candidata 1.0.0. Não houve release ou tag. |
| Alta | `pip-audit` identificou vulnerabilidades em Pillow 12.3.0, dependência que decodifica uploads. | Elevado para 13.0.0, com correções listadas nas [notas de segurança upstream](https://github.com/python-pillow/Pillow/blob/main/docs/releasenotes/13.0.0.rst). |
| Média | `pip-audit` identificou advisory em pytest 8.4.2, dependência de desenvolvimento. | Elevado para 9.2.0, acima da versão corrigida 9.0.3 indicada no [histórico upstream](https://github.com/pytest-dev/pytest/releases/tag/9.0.3). |
| A verificar | Torch e Torchvision CPU, publicados no índice dedicado do PyTorch, não foram encontrados pelo serviço PyPI usado pelo scanner. | Não declarar esses dois pacotes livres de CVEs; consultar advisories por fonte compatível com o índice/versionamento CPU antes de distribuição ampla. |

As restrições foram elevadas para Pillow 13.0.0 e pytest 9.2.0, versões indicadas
como corrigidas ou posteriores às versões corrigidas. Não foram encontradas
chamadas dinâmicas `eval`/`exec`, subprocessos de shell,
carregamento pickle explícito ou uso de credenciais no código-fonte. As chamadas
`.eval()` encontradas são o modo de avaliação de modelos Torchvision.

## CI e qualidade

O workflow `.github/workflows/ci.yml` roda em push e pull request com permissão
somente de leitura, actions fixadas por SHA, Python 3.12, uv 0.13.13,
`uv sync --locked`, Ruff, verificação de formatação e a suíte sem a marca
`integration`. A exclusão é intencional: os testes integrados precisam dos
checkpoints preparados. A suíte completa local valida esses pesos reais.

## Licenças e limites de distribuição

O código autoral permanece sob MIT. As dependências diretas e os avisos de
terceiros estão em [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). Os
pesos ImageNet publicados pelo Torchvision estão sujeitos também às condições
do ImageNet, que limitam as imagens a pesquisa e educação não comercial. O
ESPCN tem licença do projeto upstream, mas o conjunto DIV2K foi disponibilizado
para pesquisa acadêmica; não foi identificada concessão específica para uso
comercial ou redistribuição irrestrita dos pesos. Os direitos das imagens COCO
seguem termos individuais, mesmo quando as anotações são CC BY 4.0.

Com isso, o uso demonstrativo acadêmico e a publicação do código-fonte com
avisos são adequados ao objetivo declarado. Uso comercial, pacote contendo os
pesos, redistribuição de imagens ou uma alegação de liberação irrestrita exige
nova revisão dos termos de cada fonte e checkpoint.

## Fechamento da etapa

Esta é a última etapa técnica do projeto. O próximo passo esperado é a avaliação
do usuário. A documentação final de publicação e qualquer ação externa ficam
fora desta homologação e dependem dessa avaliação.
