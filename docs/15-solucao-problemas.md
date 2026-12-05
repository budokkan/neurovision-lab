# Solução de problemas

## `uv` não encontrado

Instale uv conforme a documentação oficial e reabra o terminal. Confirme `uv --version` e `python --version`; o projeto requer Python 3.12 (`>=3.12,<3.13`). A configuração validada usa Linux x86_64.

## Falha de instalação ou resolução

Na raiz do projeto, rode `uv sync --locked`. Se estiver sem rede, use `uv sync --locked --offline` somente quando dependências e wheels já estiverem no cache; caso contrário a ausência de artefatos impede a instalação. Não remova `--locked` para contornar divergência do lockfile sem revisar a mudança.

## Download de modelo falha

O primeiro download exige rede e grava os checkpoints em `.cache/torch/checkpoints`. Verifique conexão, espaço em disco e permissões de escrita no projeto. Tente novamente com `uv run python scripts/download_models.py --model classification` (ou `detection`, `segmentation`, `super_resolution`). O script valida hashes; falha de integridade não deve ser ignorada. Para ESPCN, o código também cria uma adaptação local para OpenCV DNN sem substituir o arquivo original.

## Interface abre sem carregar ou porta ocupada

Execute `uv run streamlit run app.py` e use o endereço apresentado no terminal. Se a porta padrão estiver ocupada, encerre o processo anterior ou indique outra porta com `uv run streamlit run app.py --server.port 8502`. Pare a instância correta com `Ctrl+C`.

## Modelo não inicia em execução offline

Confirme que o checkpoint correspondente foi preparado antes de desconectar a rede. Classificação, detecção e segmentação usam pesos Torchvision locais; super-resolução exige ESPCN. Reinicie o app depois de corrigir a preparação. A aplicação não pode recuperar um arquivo que nunca foi baixado sem rede.

## Imagem não é aceita

Use PNG, JPEG ou WebP compatível com a extensão correspondente. O limite é 12 MiB, 8 milhões de pixels e 8192 pixels por lado. Reduza a dimensão ou exporte uma cópia em formato permitido. Se a imagem tiver perfil/formato incomum, converta-a em um editor local e tente novamente.

## O resultado parece errado ou está vazio

Verifique que a imagem contém objetos reconhecíveis nas classes do modelo. Em detecção, reduza o limiar apenas para inspecionar caixas candidatas; isso também pode aumentar falsos positivos. Classificação sempre escolhe entre as classes disponíveis. Segmentação cobre as classes da variante VOC e não fornece anotação de referência. Nenhuma destas saídas garante verdade ou desempenho fora das condições treinadas.

## Super-resolução lenta ou com aparência artificial

A primeira execução inclui carga do modelo e aquecimento; CPU e resolução influenciam o tempo. Compare o mesmo recorte e as mesmas dimensões. ESPCN estima detalhes plausíveis e pode introduzir artefatos; não recupera necessariamente informação perdida. Use interpolação tradicional se priorizar resultado previsível/rápido.

## Uso de memória elevado

Feche outras aplicações, reduza dimensão da imagem e evite deixar várias páginas/processamentos ativos. O pico de 522,6 MiB corresponde ao ensaio integrado com quatro modelos mantidos no mesmo processo e entrada ESPCN 128×128, não é um limite universal.

## Testes de integração falham por checkpoint

Os testes marcados `integration` precisam que os quatro modelos estejam baixados. Prepare-os com `uv run python scripts/download_models.py`; então rode `uv run pytest -v`. A CI hospedada exclui esses testes por projeto. Para rodar somente testes sem checkpoints use `uv run pytest -m "not integration" -v`.

## Ruff ou formatação falham

Execute `uv run ruff check .` para apontar lint. `uv run ruff format --check .` apenas verifica; para corrigir formatação de código Python, rode `uv run ruff format .` e revise o diff.

## Ainda não resolveu

Registre sistema operacional, versão Python, comando, mensagem de erro completa e módulo afetado. Não inclua imagens privadas nem dados pessoais ao abrir uma issue. Não há remoto de GitHub configurado no estado documentado; use o canal definido pelo mantenedor quando houver.
