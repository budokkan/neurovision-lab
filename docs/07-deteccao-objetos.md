# 07 — Detecção de objetos com IA

## Objetivo e decisões

O módulo 04 demonstra a localização e identificação de várias instâncias em uma
imagem. Usa o detector **SSDLite320 MobileNetV3 Large**, com os pesos oficiais
`SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` publicados pelo TorchVision.
O modelo só é instanciado ao pressionar o botão de inferência, roda em CPU e tem
cache de recurso separado do classificador MobileNetV3 Small do módulo 03. Não há
treinamento, modelo alternativo ou detecção simulada.

SSDLite é a versão leve do detector Single Shot MultiBox Detector (SSD), com
backbone MobileNetV3 Large. O SSD produz em uma passagem vários candidatos a
classe e caixa em mapas de características com diferentes escalas. As caixas de
referência (*default boxes*) fornecem posições, escalas e proporções iniciais; a
rede prevê escores de classes e quatro ajustes para os limites de cada caixa.
Isso é diferente da classificação do módulo 03, que pontua classes da imagem
inteira. Segmentação, módulo 05 futuro, atribui rótulos a pixels ou regiões.
SSD/SSDLite e YOLO são famílias diferentes, mesmo sendo detectores de uma etapa.

## Modelo, pesos e COCO

- Construtor: `torchvision.models.detection.ssdlite320_mobilenet_v3_large`.
- Pesos: `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`.
- Origem: [download oficial TorchVision](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth).
- URL: `https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth`.
- Tamanho publicado: 13,418 MiB; arquivo local medido: 14.069.355 bytes.
- Parâmetros: 3.440.060; 0,58 GFLOPS; 80 classes COCO reais.
- Referência TorchVision: box mAP 21,3 no COCO-val2017. É resultado publicado,
  não uma medição deste projeto.
- Diretório: `.cache/torch/checkpoints/`, compartilhado com a classificação e
  ignorado pelo Git. A URL e o hash do prefixo SHA-256 são validados pela API
  oficial `get_state_dict(check_hash=True)` do Torch Hub.
- O enum oficial contém 91 posições de metadados: índice 0 é background e dez
  índices reservados aparecem como `N/A`; restam 80 rótulos utilizáveis. O código
  preserva os índices oficiais, não confunde os 91 slots com classes COCO.

O software TorchVision está sob BSD-3-Clause. Seus pesos pré-treinados podem ter
termos próprios derivados do conjunto de treinamento; a documentação do
TorchVision atribui ao usuário a avaliação dos termos aplicáveis. As anotações
COCO são CC BY 4.0, mas o consórcio COCO não possui os direitos autorais das
fotografias e remete a termos do Flickr. O projeto baixa apenas o checkpoint
oficial e não redistribui o dataset COCO. Consulte [termos COCO](https://cocodataset.org/dataset/termsofuse.htm)
e a [nota de licenciamento de pesos do TorchVision](https://github.com/pytorch/vision#disclaimer-on-datasets).

### Foto licenciada de demonstração

O projeto inclui uma fotografia real para a interface e para validar uma
detecção positiva: “Dog by the pool.jpg”, de **Doriguzzi**, publicada no
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Dog_by_the_pool.jpg)
sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A cópia local foi
redimensionada para 1280 × 960 pixels; a atribuição e alteração também constam
em `assets/demo/ATTRIBUTION.md`. A imagem não foi gerada nem modificada para
introduzir objetos. Outros exemplos usam uploads locais. Os uploads não são
gravados permanentemente.

## Entrada e pipeline

O serviço de imagens compartilhado aceita PNG, JPG/JPEG e WEBP até 12 MiB, 8
milhões de pixels e 8192 pixels por lado. Corrige orientação EXIF, compõe
transparência em branco e fornece matriz RGB `uint8`; o tratamento é feito em
memória.

O preprocessador usa `weights.transforms()` do enum SSDLite. Essa transformação
converte RGB H×W×C em tensor float C×H×W e valores em [0, 1]. Ela é diferente do
resize/crop de classificação ImageNet do módulo 03. O detector aplica
internamente resize mantendo aspecto, com tamanho curto/longo configurado para
320, padding do batch e normalização média `(0.5, 0.5, 0.5)` e desvio
`(0.5, 0.5, 0.5)`. Também converte as caixas pós-processadas de volta para as
dimensões da imagem fornecida. A aplicação não redimensiona as coordenadas outra
vez e apresenta lado a lado a imagem original e a anotada no mesmo tamanho.

O serviço valida finitude, categoria, escore [0, 1], forma de quatro
coordenadas e dimensões. Caixas fora da imagem são limitadas ao retângulo válido;
caixas degeneradas, invertidas ou totalmente externas são descartadas. Saídas
finais usam `(x_min, y_min, x_max, y_max)` em pixels contínuos, origem no canto
superior esquerdo, x para a direita e y para baixo:

```text
largura = x_max - x_min
altura  = y_max - y_min
área    = largura × altura
centro  = ((x_min + x_max) / 2, (y_min + y_max) / 2)
```

## Escore, NMS e filtros

O modelo retorna `boxes`, `labels` e `scores` após seu próprio pós-processamento.
Na configuração oficial observada: limiar interno de escores 0,001, NMS 0,55 e
no máximo 300 caixas por imagem. A interface permite limiar de confiança,
classes, máximo visual de 1–50 e mostrar/ocultar rótulos e escores. Esses
controles filtram as caixas já calculadas; não executam novamente a rede. Uma
troca de imagem invalida os resultados da sessão.

Pontuação é o escore emitido pelo modelo. Embora representada entre zero e um,
não deve ser interpretada como probabilidade calibrada, precisão, acurácia ou
métrica de qualidade independente.

### Intersection over Union

Para caixas válidas A e B:

```text
interseção = área(A ∩ B)
união      = área(A) + área(B) − interseção
IoU        = interseção / união
```

IoU pertence a [0, 1]: 0 indica regiões disjuntas; 1 indica caixas idênticas.
Uma caixa contida em outra tem IoU igual à área da menor dividida pela maior. A
interface oferece quatro exemplos (idênticas, disjuntas, parcial e contida) e
controles editáveis para as coordenadas. Caixas degeneradas são rejeitadas com
IoU indefinida; a política é testada.

### Non-Maximum Suppression

A demonstração isolada usa caixas sintéticas com identificadores, classes e
escores conhecidos (não são detecções). O algoritmo guloso seleciona a maior
pontuação, mede IoU contra candidatas, suprime aquelas com IoU estritamente
acima do limiar e repete. Pode operar por classe, preservando caixas sobrepostas
de rótulos distintos, ou de modo independente de classe. A visualização mostra
caixas candidatas, preservadas e suprimidas, além da tabela de comparações.

O próprio SSDLite já executa seu pós-processamento NMS. A demonstração
matemática não roda um segundo NMS nas detecções finais e não afirma reproduzir
as etapas internas.

## Métricas de avaliação

Com anotações de referência, uma detecção corretamente associada a uma
instância é verdadeiro positivo (TP), uma caixa sem correspondência é falso
positivo (FP), e uma instância anotada sem detecção correspondente é falso
negativo (FN). Precisão e recall são:

```text
Precisão = TP / (TP + FP)
Recall   = TP / (TP + FN)
```

AP (*Average Precision*) resume uma curva precisão-recall de uma classe sob um
critério de matching. mAP (*mean Average Precision*) agrega AP entre classes.
O protocolo COCO publica AP agregado em limiares IoU de 0,50 a 0,95 em passos de
0,05, além de medidas como AP50 e AP75. Confiança é o escore de uma caixa;
precisão é a fração de previsões positivas corretas; acurácia de classificação
mede rótulos da imagem; AP e mAP avaliam detectores frente a anotações e critérios
específicos. O laboratório não calcula mAP de um upload sem ground truth.

## Interface e exportação

O módulo contém oito seções: fundamentos; arquitetura; pipeline; inferência;
caixas; IoU; NMS; métricas e limitações. O botão explícito inicia a inferência.
As visualizações por classe mantêm uma cor determinística. O painel mostra
imagem original/anotada, quantidade bruta do modelo, quantidade visível, contagem
por classe, classe mais frequente, limiar e duração de processamento. A tabela
inclui ID, classe, escore, coordenadas e área; a seção de caixas também mostra
dimensões e centro.

Os downloads são produzidos em memória:

- PNG da imagem anotada.
- CSV com ID, classe, escore, coordenadas e área.
- JSON com modelo, enum dos pesos, dimensões originais, limiar e caixas,
  dimensões, área e centro.

Nenhum arquivo pessoal ou upload é persistido. O JSON não inclui nome de arquivo,
EXIF ou identificador pessoal.

## Offline e execução

O script oferece a preparação antecipada dos dois modelos:

```bash
# ambos os modelos (padrão)
uv run python scripts/download_models.py

# somente o detector
uv run python scripts/download_models.py --model detection

# somente a classificação
uv run python scripts/download_models.py --model classification
```

Com dependências instaladas e o checkpoint em `.cache/torch/checkpoints`, o
carregamento e a inferência não precisam de acesso à rede. Cache ausente ou
inválido produz uma mensagem clara com o comando de preparação. Não há
fallback falso, API paga, CUDA, YOLO, Ultralytics ou MediaPipe.

## Testes, inferência e desempenho medido

Baseline antes de implementar: 51 testes aprovados no commit `4c480d8`. A
validação da Etapa 09 acrescentou testes de unidade para metadados, mapa de
classes, pré-processamento, formato/faixa de resultados, clipping de caixas,
IoU, NMS, filtros, contagens, invalidação de estado e exports. Testes de
integração executaram pesos oficiais em CPU, incluindo saída positiva e
  renderização Streamlit. A suíte integral passa com 80 testes; nenhum teste de
integração foi ignorado nesta execução. O teste também confirmou que o operador
`torchvision.ops.nms` roda em CPU.

Na foto licenciada de 1280 × 960, o detector retornou 300 candidatos no limite
do modelo; a classe **dog** ficou em 0,7380, com caixa
`(304.45, 137.87, 1080.96, 960.00)` após clipping e mapeamento para a imagem
original. Isso valida uma detecção positiva, não qualidade geral ou mAP.

Medição repetida em 2026-12-05 em AMD Ryzen 7 5825U, CPU, Python 3.12.16,
PyTorch 2.14.1+cpu, TorchVision 0.29.2+cpu, oito threads e foto 1280 × 960.
Após dois aquecimentos, foram feitas dez inferências. O checkpoint já estava em
cache; leitura dos pesos e construção do detector levaram 0,30 s nesta execução.
O download frio medido anteriormente levou 8,66 s. As dez inferências
apresentaram:

| Etapa medida | Média | Mediana |
| --- | ---: | ---: |
| Transformação pública/entrada | 40,57 ms | 40,64 ms |
| Forward completo do modelo | 80,69 ms | 78,51 ms |
| Validação e decodificação das caixas | 6,08 ms | 6,07 ms |
| Soma das etapas medidas | 127,34 ms | 125,22 ms |

O *forward completo* inclui resize e normalização internos, inferência e NMS do
TorchVision; não é uma medida isolada de kernels da rede. Em um processo com os
dois modelos carregados, `/proc/self/status` mostrou RSS de 420.496 KiB e pico
residente de 428.188 KiB. Inclui runtime e bibliotecas PyTorch, não apenas
memória dos pesos. O operador NMS da TorchVision também foi invocado diretamente
com tensores em CPU e retornou a caixa esperada.

## Roteiro curto de demonstração

1. Abra o módulo 04 e use a foto licenciada para mostrar uma inferência positiva.
2. Compare os resultados com o classificador (classe global vs instâncias com
   posição) e explique o preprocessamento distinto.
3. Aumente o limiar e filtre classes para mostrar que apenas a visualização muda.
4. Inspecione a caixa e calcule IoU parcial; depois altere para exemplo idêntico.
5. Ajuste limiar/classe da NMS sintética, destacando que as caixas são didáticas e
   que o modelo já faz sua própria NMS.
6. Baixe PNG/CSV/JSON e discuta por que uma imagem sem rótulos não fornece mAP.

## Limitações

O modelo cobre as 80 classes do COCO e tem box mAP publicado 21,3 no protocolo
COCO-val2017. Pode omitir, confundir ou localizar imprecisamente objetos,
especialmente em domínio, escala ou oclusão diferentes do treino. Pontuações não
são probabilidades calibradas. Sem caixas de referência não se calcula precisão,
recall, AP ou mAP local. A webcam não foi implementada; detecção de vídeo
contínuo não está no escopo. A memória inclui modelos e runtime, portanto deve-se
considerar que ativar o módulo 03 e 04 no mesmo processo mantém ambos no cache.

## Referências oficiais

- [SSDLite320 MobileNetV3 Large — TorchVision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)
- [Modelos e pesos pré-treinados — TorchVision](https://docs.pytorch.org/vision/stable/models.html)
- [Implementação, metadados e URL dos pesos — TorchVision](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/ssdlite.py)
- [Aviso de licença dos modelos pré-treinados — TorchVision](https://github.com/pytorch/vision#disclaimer-on-datasets)
- [Termos de uso do COCO](https://cocodataset.org/dataset/termsofuse.htm)
- [Licença do software TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE)
- [Foto demonstrativa e autoria — Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Dog_by_the_pool.jpg)
- [Creative Commons BY 4.0](https://creativecommons.org/licenses/by/4.0/)
