# 08 — Segmentação de imagens com IA

## Objetivos e escopo

O módulo 05 apresenta segmentação semântica e demonstra como uma máscara
categórica pode orientar composição de imagens. A inferência usa exclusivamente
LR-ASPP MobileNetV3 Large com pesos oficiais TorchVision
COCO_WITH_VOC_LABELS_V1, executado localmente em CPU. O modelo não foi treinado
pelo NeuroVision Lab; não são apresentados resultados simulados.

## Classificação, detecção e segmentação

- Classificação (módulo 03) atribui escores a categorias da imagem inteira.
- Detecção (módulo 04) associa classes e caixas a objetos localizados.
- Segmentação semântica atribui uma classe a cada pixel. Regiões distintas da
  mesma categoria compartilham o mesmo ID e não recebem identidade individual.
- Segmentação de instâncias cria uma máscara por objeto e distingue duas
  pessoas, por exemplo.
- Segmentação panóptica combina classes semânticas de regiões de fundo e
  instâncias de objetos contáveis em uma representação de cena.

O LR-ASPP realiza somente segmentação semântica. Uma máscara da classe pessoa
não é uma contagem de pessoas nem separa instâncias.

## Modelo, categorias e dataset

- API: torchvision.models.segmentation.lraspp_mobilenet_v3_large.
- Pesos oficiais: LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1.
- URL: [checkpoint publicado pelo PyTorch](https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth).
- Tamanho publicado: 12,49 MB; arquivo local medido: 13.097.061 bytes.
- Parâmetros: 3.221.538.
- Metadados contêm 21 IDs: fundo e 20 classes Pascal VOC.
- Categorias: aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair,
  cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa,
  train e tvmonitor.
- Os pesos foram treinados em um subconjunto do COCO usando somente as 20
  categorias presentes no Pascal VOC. O modelo não prevê todas as classes COCO.
- Referência publicada em COCO-val2017-VOC-labels: mIoU 57,9 e pixel accuracy
  91,2. Esses valores são do TorchVision, não medições locais.

TorchVision distribui seu software sob BSD-3-Clause. O TorchVision alerta que
pesos pré-treinados podem ter termos derivados do dataset e que cabe a quem usa
avaliar os termos aplicáveis. O COCO licencia as anotações sob CC BY 4.0, mas
não detém os direitos autorais das fotografias. O projeto baixa somente o
checkpoint oficial. A imagem de demonstração é a fotografia existente
Dog by the pool, de Doriguzzi, licenciada CC BY 4.0 e atribuída em
assets/demo/ATTRIBUTION.md.

## Arquitetura e pré-processamento

MobileNetV3 Large atua como backbone convolucional que extrai características.
O cabeçalho Lite R-ASPP combina informação contextual e espacial em baixo custo.
Os pesos são carregados sob demanda, avaliados com model.eval() e executados
sob torch.inference_mode() em CPU. O cache do segmentador é independente dos
caches de classificação e detecção.

O carregador compartilhado aceita PNG, JPG/JPEG e WEBP, até 12 MiB, 8 milhões
de pixels e 8192 pixels por lado. Normaliza orientação EXIF, converte para RGB
uint8 e processa em memória.

O pipeline oficial weights.transforms() redimensiona o lado menor para 520 px,
converte H×W×C RGB em tensor float C×H×W e normaliza com médias
(0,485; 0,456; 0,406) e desvios (0,229; 0,224; 0,225). O lote enviado ao
segmentador tem forma N×C×H×W. A entrada não reutiliza o crop do classificador
nem o transform do detector.

Após o transform oficial, o maior lado do tensor é limitado a 1600 px para
controlar o consumo de memória em imagens panorâmicas. Essa redução preserva
proporção, mas pode reduzir detalhes. A rede retorna logits N×C×H×W. O código
seleciona a classe por argmax no eixo C no tamanho de saída da rede e amplia os
IDs discretos à resolução original usando interpolação por vizinho mais próximo.
Assim não cria um tensor de logits ampliado para a imagem inteira nem mistura
IDs de classes com interpolação bilinear. Para a foto 1280×960 da integração, o
transform oficial produziu entrada 3×520×693 e a máscara final mede 960×1280.

## Logits, Softmax e máscara

Para cada pixel (x,y), Z(c,x,y) é o logit real para classe c:

M(x,y) = argmax_c Z(c,x,y)

Softmax normaliza escores ao longo das classes. O cálculo didático usa a forma
numericamente estável, subtraindo o maior logit antes da exponenciação:

P(c,x,y) = exp(Z(c,x,y) − m) / soma_j exp(Z(j,x,y) − m)

onde m = max_j Z(j,x,y). Um exemplo 2×2 de logits e probabilidades sintéticas
na interface explica a operação; está explicitamente separado da inferência.

## Máscaras, estatísticas e exportação

Os IDs categóricos da saída são preservados na máscara final. Uma paleta
determinística por ID gera a visualização colorida; essa imagem RGB é apenas
para leitura. A máscara categórica em PNG de tons de cinza preserva os IDs de
classe 0–20 como valores de pixel para processamento posterior.

O módulo mostra imagem original, máscara colorida, sobreposição e legenda.
Controles de classe e alfa modificam apenas visualização. Máscaras binárias
podem selecionar várias classes; a inversão mostra a região complementar.
Estatísticas incluem total de pixels, contagem e percentual por classe,
percentual de fundo e classe predominante. As contagens por classe somam o
total de pixels. São áreas de pixels, não quantidades de objetos.

Composição alfa:

I_resultado = alfa × I_frente + (1 − alfa) × I_fundo

Máscara binária contém 0/1; uma máscara contínua permite transparência
fracionária; canal alfa compõe o formato RGBA. Os cálculos usam ponto flutuante,
limitam alfa ao intervalo [0,1] e arredondam o resultado ao inteiro mais
próximo. A demonstração compõe diretamente em RGB codificado por simplicidade;
isso não equivale necessariamente à composição em espaço de luz linear.

Os arquivos são gerados em memória: PNG colorido, PNG categórico, máscara
binária, sobreposição, PNG RGBA transparente, composições com novo fundo,
estatísticas CSV e metadados JSON. Nenhum upload é persistido. O fundo pode ser
uma cor, gradiente local ou imagem enviada. Imagens de fundo usam ajuste cover,
que mantém a proporção e recorta o centro. Desfoque gaussiano seletivo é uma
operação gráfica determinística guiada pela máscara, não uma nova inferência nem
uma simulação física de profundidade de campo.

Remover fundo com uma máscara semântica não é image matting. Cabelos, pelos,
transparências e objetos finos podem ficar imperfeitos; a qualidade depende da
previsão do modelo. Suavização opcional da borda é pós-processamento, não uma
nova máscara de IA.

## Métricas

Pixel accuracy é a fração de pixels classificados corretamente. IoU por classe
usa TP/(TP+FP+FN); mIoU calcula a média das IoUs das classes avaliadas. Dice é
2TP/(2TP+FP+FN). A interface compara máscaras 4×4 sintéticas. Para duas máscaras
vazias, a política é considerar coincidência perfeita (IoU=Dice=1); quando a
união é positiva e a interseção zero, ambas as medidas são zero.

O projeto não calcula métrica de qualidade para uploads sem máscara de
referência. Valores publicados pelos pesos permanecem identificados como
referências, não como resultados medidos localmente.

## Execução offline

Instale as dependências travadas e prepare o checkpoint oficial:

- Ambos os modelos: uv run python scripts/download_models.py
- Somente segmentação: uv run python scripts/download_models.py --model segmentation

O arquivo é armazenado em .cache/torch/checkpoints/, diretório ignorado pelo Git.
O downloader usa a URL e valida o hash do prefixo SHA-256 por meio do Torch Hub.
Com dependências e checkpoint disponíveis, carregar e inferir não requer rede.
Se os pesos estiverem ausentes, a interface informa o comando de preparação.

## Testes e validação real

A fotografia demonstrativa licenciada Dog by the pool foi segmentada com os
pesos oficiais em CPU. Na validação desta etapa, a máscara 1280×960 continha
fundo e classe dog: 877.003 pixels de fundo (71,37%) e 351.797 pixels dog
(28,63%) dos 1.228.800 pixels. A contagem foi obtida diretamente da máscara
retornada pelo modelo. A integração verifica saída de primeiro plano positiva,
IDs válidos, dimensões originais e renderização Streamlit. Testes unitários cobrem
pré-processamento, logits/argmax, resize categórico, Softmax, estatísticas,
máscaras binárias, métricas, composição, fundos, desfoque e exports.

### Desempenho medido

Medição em 2026-12-05: AMD Ryzen 7 5825U, CPU, 8 threads, Python 3.12.16,
PyTorch 2.14.1+cpu, TorchVision 0.29.2+cpu. Imagem 1280×960; tensor da rede
3×520×693; saída logits 1×21×520×693. O download frio e a verificação do hash
levaram 1,33 s. Com o checkpoint em cache, carregamento/construção levaram
0,23 s. A primeira inferência após o carregamento levou 0,341 s. Após dois
aquecimentos, dez execuções apresentaram:

| Etapa medida | Média | Mediana |
| --- | ---: | ---: |
| Transform oficial e preparo | 27,10 ms | 24,58 ms |
| Forward LR-ASPP | 127,09 ms | 122,08 ms |
| Argmax e resize categórico para original | 80,88 ms | 78,16 ms |
| Composição: paleta, troca de fundo e desfoque | 394,11 ms | 392,83 ms |

A composição agrega três operações sobre 1,23 milhão de pixels e não faz parte
do tempo de inferência. Com os três modelos carregados no mesmo processo,
/proc/self/status reportou RSS de 440.868 KiB e pico residente de 469.604 KiB;
esses valores incluem bibliotecas e runtime PyTorch, não apenas checkpoints.

## Roteiro de demonstração

1. Abra o módulo 05 e execute a foto licenciada; observe a classe dog na máscara.
2. Compare classificação global, caixa de detecção e classe por pixel.
3. Mostre que a mesma classe semântica não distingue instâncias.
4. Selecione classes, altere alfa e confira percentuais de pixels.
5. Exporte o PNG transparente; compare substituição de fundo e desfoque.
6. Use as máscaras sintéticas para explicar IoU e Dice sem alegar métrica real.

## Referências oficiais

- [API LR-ASPP e metadados dos pesos — TorchVision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.lraspp_mobilenet_v3_large.html)
- [Implementação do modelo — TorchVision](https://github.com/pytorch/vision/blob/main/torchvision/models/segmentation/lraspp.py)
- [Aviso de licenciamento de modelos pré-treinados — TorchVision](https://github.com/pytorch/vision#disclaimer-on-datasets)
- [Termos de uso do COCO](https://cocodataset.org/dataset/termsofuse.htm)
- [Foto demonstrativa — Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Dog_by_the_pool.jpg)
- [Creative Commons BY 4.0](https://creativecommons.org/licenses/by/4.0/)
