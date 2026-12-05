# 06 — Classificação de imagens com IA

## Objetivos e escopo

O módulo 03 executa classificação real em CPU com MobileNetV3 Small e os pesos
oficiais MobileNet_V3_Small_Weights.IMAGENET1K_V1. O modelo foi pré-treinado em
ImageNet-1K; o NeuroVision Lab não treinou nem ajustou seus pesos. Uploads são
processados localmente e não são enviados a serviços externos.

O módulo reutiliza o carregador dos módulos 01 e 02: PNG, JPG/JPEG e WEBP, arquivo
até 12 MiB, até 8 milhões de pixels e até 8192 px por dimensão. A imagem é
decodificada em memória.

Não há imagens de demonstração incluídas. Não encontrei no repositório ativos de
animais ou objetos com origem e licença verificáveis; a página solicita upload
em vez de apresentar desenhos sintéticos como exemplos reconhecíveis. O teste
de integração usa uma imagem sintética apenas como fixture técnica, sem
expectativa de uma classe específica.

## Modelo, pesos e compatibilidade

- Arquitetura: torchvision.models.mobilenet_v3_small.
- Pesos: MobileNet_V3_Small_Weights.IMAGENET1K_V1.
- Classes: 1.000 categorias oficiais, obtidas em weights.meta["categories"].
- Parâmetros: 2.542.856, segundo os metadados oficiais.
- Tamanho Torchvision: 9,829 MB (9,8 MB arredondado); arquivo baixado:
  10.306.551 bytes.
- URL oficial: https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth.
- A API de pesos verifica o prefixo SHA-256 da URL com check_hash=True.

Versões travadas: torch 2.14.1+cpu e torchvision 0.29.2+cpu, compatíveis com
Python 3.12 na matriz oficial Torchvision. O índice CPU está marcado explicit =
true; tool.uv.sources direciona somente torch e torchvision a ele. Os demais
pacotes continuam no índice padrão. NumPy 2.5.5 importou junto com os wheels.

Verificado neste ambiente: torch.__version__ é 2.14.1+cpu,
torchvision.__version__ é 0.29.2+cpu, torch.version.cuda é None e
torch.cuda.is_available() é False. A árvore não contém pacotes NVIDIA/CUDA.
Nenhuma dependência além de Torch e Torchvision foi adicionada para classificação.

### Licenças

O código deste projeto continua sob MIT. PyTorch e Torchvision têm licenças de
software próprias; TorchVision declara BSD-3-Clause. A documentação do
Torchvision ressalta que pesos podem estar sujeitos aos termos da fonte de dados
de treinamento. Isso é distinto da licença MIT deste repositório; verifique os
termos aplicáveis ao ImageNet e ao uso pretendido antes de redistribuir ou usar
os pesos em outros contextos.

## Download, armazenamento e modo offline

scripts/download_models.py usa o enum oficial e
weights.get_state_dict(progress=True, check_hash=True). O Torch Hub cache usa
.cache/torch; o checkpoint fica em:

    .cache/torch/checkpoints/mobilenet_v3_small-047dcff4.pth

.cache/ está no .gitignore. Pesos, uploads e caches não são versionados.

Preparação e execução:

    uv sync
    uv run python scripts/download_models.py --model classification
    uv run streamlit run app.py

Depois de instalar dependências e baixar pesos, o serviço lê o checkpoint local
e a inferência funciona sem conexão. Se os pesos estiverem ausentes no primeiro
uso offline, a interface explica a falha e oferece o comando de preparação. O
modelo fica em st.cache_resource e só é carregado quando o usuário solicita
classificação. A importação e inicialização dos módulos 01 e 02 não carregam o
modelo.

O modelo não é carregado de uploads; a origem é a URL declarada pelo enum oficial.
Imagens da sessão não são transmitidas nem gravadas no cache compartilhado.

## Arquitetura MobileNetV3

MobileNetV3 é uma rede neural convolucional (CNN). Camadas convolucionais
aplicam filtros aprendidos. Convoluções depthwise processam canais
separadamente; convoluções pointwise 1×1 combinam canais. Blocos residuais
invertidos expandem canais, aplicam a operação espacial e projetam a saída;
conexões residuais são usadas quando as dimensões permitem.

Blocos Squeeze-and-Excitation agregam contexto espacial e recalibram canais. A
arquitetura combina ativações como ReLU e hard-swish. Pooling adaptativo agrega
cada mapa espacial, e a camada classificadora produz 1.000 logits.

Os kernels manuais do módulo 02 (Sobel, blur, nitidez) ilustram operações
espaciais, mas não são um modelo treinado. Na CNN, os filtros são parâmetros
ajustados a partir de dados e só fazem sentido dentro da rede completa.

## Pré-processamento e tensores

O pipeline é obtido de weights.transforms():

1. Imagem RGB original com forma H×W×C.
2. Resize oficial que preserva proporção, lado menor em 256 px e bilinear.
3. Recorte central para 224×224.
4. Conversão em tensor C×H×W e escala float [0, 1].
5. Normalização RGB com média (0.485, 0.456, 0.406) e desvio-padrão
   (0.229, 0.224, 0.225).
6. Inclusão do eixo do lote, N×C×H×W.

Fórmula: x' = (x - média) / desvio-padrão.

Resize/crop alteram dimensões e conteúdo espacial; normalização altera a escala
numérica. A entrada final é 1×3×224×224, em CPU. O código lê tamanho, crop,
interpolação, média e desvio do transform oficial; confere que a decomposição
explicativa coincide com weights.transforms() e envia o tensor oficial ao modelo.

A interface mostra a imagem original, resize, crop, dimensões e amostras
numéricas dos tensores antes e depois da normalização. Tensor normalizado não é
exibido como imagem RGB de intensidades convencionais.

## Classificação e Softmax

A inferência chama model.eval() e executa o forward em torch.inference_mode().
São produzidos 1.000 logits. O PyTorch calcula a distribuição:

    Softmax(z_i) = exp(z_i) / soma_j exp(z_j)

torch.softmax usa implementação numericamente estável. A ordenação decrescente
produz Top-1 (primeira classe) e Top-5 (cinco primeiras). Índices e rótulos vêm
do enum dos pesos, não de lista manual; o rótulo inglês original é preservado.

Probabilidade Softmax é uma pontuação normalizada, não confiança calibrada nem
garantia de acerto. Acurácia é medida comparando previsões a rótulos em conjunto
de dados; não é calculada para upload isolado. Pontuações elevadas ainda podem
ocorrer para imagens incorretas ou desconhecidas.

A interface exibe imagem, Top-1, tabela e gráfico horizontal Top-5, soma das
probabilidades e tempos de carregamento, obtenção dos pesos, pré-processamento,
inferência e pós-processamento. Resultados ficam no estado da sessão. Fingerprint
SHA-256 dos pixels RGB invalida uma previsão quando a imagem muda ou é removida.
O botão explícito evita nova inferência em reruns irrelevantes.

## Treinamento e inferência

Treinamento: imagens e rótulos alimentam o forward pass; uma função de perda
compara logits a rótulos; backpropagation calcula gradientes; o otimizador
atualiza pesos e o ciclo se repete.

Inferência: um modelo já treinado recebe imagem pré-processada; o forward pass
calcula logits; Softmax e ranking apresentam classes. Não há atualização de pesos.

O NeuroVision Lab não treinou este MobileNetV3; demonstra inferência com pesos
pré-treinados publicados pelo Torchvision.

## Limitações

- Classes limitadas ao ImageNet-1K; o modelo não reconhece qualquer conceito.
- Pode errar e os dados de treinamento podem conter vieses.
- Iluminação, enquadramento, oclusão e imagens fora da distribuição afetam a saída.
- Softmax pode pontuar alto para conteúdo desconhecido.
- Classificação rotula a imagem inteira; não localiza múltiplos objetos. Detecção
  é outra tarefa e continua fora do escopo desta etapa.
- Não há conjunto de validação nem acurácia do usuário.
- Grad-CAM não foi implementado; é opcional e foi deixado de fora para manter a
  classificação principal pequena e verificável.

## Desempenho medido

Medições em CPU no AMD Ryzen 7 5825U, Python 3.12.16, Torch 2.14.1+cpu,
Torchvision 0.29.2+cpu e NumPy 2.5.5. A imagem de benchmark foi gerada para o
teste: 640×480 RGB, batch 1, tensor 224×224 e 8 threads Torch. O padrão
sintético serve apenas como fixture de tempo, não como imagem demonstrativa.

| Etapa | Medição |
| --- | ---: |
| Download frio e hash (10.306.551 bytes) | 4,12 s |
| Leitura/verificação do checkpoint em cache | 0,03 s |
| Carga do modelo com pesos em cache (inclui imports e construção) | 5,762 s |
| Pré-processamento da primeira classificação | 18,34 ms |
| Primeira inferência | 20,25 ms |
| Pós-processamento Softmax e Top-5 | 3,52 ms |
| Inferências seguintes | 10 execuções após 2 aquecimentos; média 9,02 ms, mediana 8,91 ms |

Pico ru_maxrss observado: 360.788 KiB (aprox. 352 MiB) para o processo Python
completo, incluindo imports e runtime; não é consumo incremental só dos pesos.
Os valores descrevem esta sessão, não são garantia de desempenho.

Uma inferência real em fixture sintética produziu 1.000 logits finitos,
probabilidades com soma 1,000000000000 e Top-5 observado: face powder (23,050%),
gong (6,727%), envelope (6,029%), spotlight (4,036%) e ping-pong ball (3,535%).
São apenas rótulos retornados para aquele padrão abstrato, não expectativa
semântica, acurácia ou exemplo de foto real.

## Testes

tests/unit/test_classification.py cobre compatibilidade, metadados, pipeline,
dimensões, normalização, Softmax, Top-5, valores inválidos, estado de sessão,
falhas do carregador e AppTest sem carregar pesos.
tests/integration/test_classification_integration.py usa pesos oficiais em CPU e
verifica 1.000 logits, finitude, soma, ordenação e par índice/rótulo. Um segundo
teste percorre upload, botão, resultado e invalidação após trocar a imagem por
AppTest. Com checkpoint local, integração real não acessa a rede.

Em clone sem pesos, o teste de integração real informa skip explícito; execute o
script de download e depois uv run pytest tests/integration -v -s.

## Roteiro para apresentação

1. Relacione pixels do módulo 01 a H×W×C.
2. Relembre filtros manuais do módulo 02.
3. Inspecione resize, crop, tensor e normalização oficial.
4. Classifique uma foto enviada pelo usuário.
5. Leia logits, Softmax, Top-1 e Top-5; diferencie score de acurácia.
6. Relacione os filtros aprendidos da CNN às operações espaciais anteriores.
7. Explique que o modelo usa pesos pré-treinados e pode errar.

## Referências oficiais

- Torchvision: MobileNetV3 Small e pesos IMAGENET1K_V1:
  https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html
- Torchvision: modelos pré-treinados, cache e ressalva de licença:
  https://docs.pytorch.org/vision/stable/models.html
- Torchvision: matriz de compatibilidade:
  https://github.com/pytorch/vision#installation
- PyTorch: instalação local e CPU:
  https://pytorch.org/get-started/locally/
- Índice oficial CPU:
  https://download.pytorch.org/whl/cpu
- Licença de software TorchVision BSD-3-Clause:
  https://github.com/pytorch/vision/blob/main/LICENSE
- Arquivo de pesos usado:
  https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth
