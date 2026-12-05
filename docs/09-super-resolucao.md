# 09 — Super-resolução de imagens

O módulo 06 demonstra ampliação espacial com três interpoladores determinísticos
e uma inferência real com ESPCN x2. O processamento ocorre em CPU, sem treino
local, sem pesos aleatórios e sem enviar a imagem para serviços externos.

## Ampliação e informação

Uma imagem digital amostra uma cena em uma grade. A resolução espacial é o
número de amostras (largura × altura); ao reduzir a grade, detalhes finos podem
ser perdidos e padrões próximos podem sofrer aliasing. Ampliar exige calcular
valores nas novas posições. Interpoladores usam as amostras existentes; a
super-resolução de imagem única aprende uma função que estima uma imagem de
maior resolução a partir de uma entrada menor.

As estimativas de uma rede podem parecer plausíveis sem corresponder ao detalhe
real que foi perdido. A saída não é uma recuperação garantida da cena original.

## Métodos clássicos

Os três métodos usam `cv2.resize` no mesmo fator x2 e dimensões. São
determinísticos e não dependem de treino:

| Método | Cálculo | Vantagem | Limitação |
| --- | --- | --- | --- |
| Vizinho mais próximo | Seleciona a amostra mais próxima | Rápido; mantém valores de origem | Forma blocos e degraus |
| Bilinear | Média ponderada dos quatro vizinhos | Suave e econômico | Pode suavizar bordas e texturas |
| Bicúbico | Pesos cúbicos em uma vizinhança 4×4 | Boa nitidez aparente | Pode criar overshoot perto de bordas |

Na demonstração de vizinho mais próximo, centros alinhados fazem cada pixel
formar um bloco 2×2. A biblioteca implementa a amostragem em `INTER_NEAREST`.
A bilinear é apresentada por:

```text
I(x,y) = (1-a)(1-b)I00 + a(1-b)I10 + (1-a)bI01 + abI11
```

`a` e `b` são distâncias fracionárias horizontal e vertical. Os quatro pesos
somam 1; cada produto contribui para o valor interpolado.

A bicúbica combina até 16 amostras através de um kernel cúbico. Este projeto usa
OpenCV `INTER_CUBIC` (parâmetro `a = -0.75`); outras bibliotecas podem usar
kernels e convenções de coordenadas diferentes. A conversão final para `uint8`
limita valores fora de 0–255.

## Modelo e pesos

O modelo é ESPCN (Efficient Sub-Pixel Convolutional Neural Network), x2. A
arquitetura processa características em baixa resolução com camadas
convolucionais e a camada final produz `C × r²` mapas. Para esta exportação,
convoluções intermediárias usam 64 filtros 5×5 e 32 filtros 3×3; a camada final
produz quatro mapas para a luminância com `r=2`. DepthToSpace, equivalente à
operação PixelShuffle, reorganiza canais em posições espaciais:

```text
N × (C × r²) × H × W  →  N × C × (H × r) × (W × r)
```

PixelShuffle, mostrado separadamente com valores inteiros conhecidos, só
reorganiza dados. O modelo depende das convoluções e pesos aprendidos para
estimar os mapas. Referência: Shi et al., CVPR 2016.

O checkpoint vem do repositório público [TF-ESPCN de Fanny Monori], que contém
os exports x2/x3/x4 e identifica o projeto como trabalho Google Summer of Code
2019 com OpenCV. Este módulo usa somente `ESPCN_x2.pb`, com 86.446 bytes e
SHA-256:

```text
59f77351e1d7c0057bf6fe088b4a8a07e42c468c8c8aebb674a6b4ea1823221d
```

O [LICENSE do repositório declara Apache-2.0]. Não há licença separada junto ao
arquivo de pesos; a aplicação o trata como parte do repositório licenciado e
faz download direto, sem redistribuí-lo no Git. O autor registra treino com
DIV2K; os [termos do DIV2K restringem o conjunto a pesquisa acadêmica e apontam
que os direitos das imagens pertencem a seus autores]. O uso aqui é acadêmico.
Essas informações devem ser revistas antes de redistribuir os pesos ou usá-los
com finalidade comercial.

OpenCV contrib documenta o export ESPCN como pequeno (~100 KB), disponível nos
fatores 2, 3 e 4. O projeto não instala TensorFlow nem `opencv-contrib`: usa o
OpenCV DNN já presente na dependência `opencv-python-headless`. O importador
OpenCV desta instalação espera a grafia `blocksize`, enquanto o atributo
protobuf original do TensorFlow é `block_size`. O checkpoint original é
preservado; o serviço valida seu hash e escreve uma cópia compatível no cache,
alterando somente esse nome e os comprimentos dos campos protobuf envolvidos.

## Entrada, memória e pré-processamento

O carregador comum aceita PNG, JPEG e WEBP até 12 MiB, 8 milhões de pixels e
8.192 pixels por dimensão. Para limitar memória de ampliação, o módulo calcula a
saída antes de processar e exige no máximo 6 milhões de pixels na imagem x2 (até
1,5 milhão na entrada). Não reduz a entrada silenciosamente; uma entrada que
exceder o limite é recusada com explicação.

O pipeline ESPCN deste checkpoint opera na luminância. RGB uint8 é convertido
para YCrCb; Y é transformado em NCHW float32 no intervalo [0,1]. OpenCV DNN
executa o grafo em CPU. A saída deve ter exatamente o dobro da altura e largura
e conter valores finitos. Y é limitado a [0,1], multiplicado por 255 e
arredondado para uint8. Cr e Cb são ampliados com bilinear e reunidos com Y para
voltar a RGB. A interface mostra dimensões e forma dos tensores, peso, fator e
tempo de inferência.

O serviço não baixa arquivos ao abrir o app e não aceita uploads de checkpoints.
Prepare uma vez:

```bash
uv run python scripts/download_models.py --model super_resolution
```

O download usa HTTPS do repositório de origem, grava arquivo temporário e valida
tamanho e SHA-256 antes da substituição atômica em
`.cache/torch/checkpoints/neurovision-espcn-x2.pb`. Após instalar dependências e
preparar o cache, a inferência funciona offline. Nenhum peso é versionado no
Git.

## Comparação e avaliação

A comparação mostra entrada, vizinho mais próximo, bilinear, bicúbica e ESPCN;
um controle seleciona a mesma região em cada ampliação. Cada método informa
tempo. A inferência AI só acontece ao clicar e permanece em cache por processo.

O experimento toma uma imagem como referência de alta resolução, remove apenas
a borda necessária para dimensões divisíveis por 2, reduz cada eixo pela metade
com `INTER_AREA` e compara os quatro resultados na dimensão original. Para cada
resultado calcula-se MSE RGB e PSNR RGB:

```text
MSE = média((referência − resultado)²)
PSNR = 10 log10(255² / MSE)
```

Identidade resulta em PSNR infinito. MSE/PSNR medem erro numérico, não qualidade
perceptual; esta degradação sintética não reproduz todas as câmeras e processos
de perda. Os números dependem da imagem e da execução e não são fixados como
resultado universal. O CSV contém as métricas do experimento executado.

## Verificação medida nesta implementação

Em 2026-12-05, foi executado o experimento com a fotografia licenciada incluída
no projeto: referência RGB 1280×960, redução `INTER_AREA` para 640×480 e
ampliação x2. Cinco execuções do processamento dos quatro resultados tiveram
média de 588,0 ms e mediana de 572,1 ms. Valores observados:

| Método | MSE RGB | PSNR RGB | Tempo médio da ampliação |
| --- | ---: | ---: | ---: |
| Vizinho mais próximo | 72,6905 | 29,5160 dB | 6,1 ms |
| Bilinear | 79,4570 | 29,1295 dB | 6,6 ms |
| Bicúbica | 72,0082 | 29,5570 dB | 7,1 ms |
| ESPCN x2 | 67,5901 | 29,8320 dB | 448,2 ms |

São resultados deste arquivo e desta execução, não uma garantia de que ESPCN
supere os interpoladores em outras imagens.

### Desempenho e memória

Medição em AMD Ryzen 7 5825U com Radeon Graphics, Python 3.12.16, OpenCV 4.14.0,
16 threads OpenCV, fator x2 e canal Y de 640×480 para saída 1280×960. O checkpoint
já estava em cache e passou pela verificação SHA-256; por isso, não há tempo de
download reportado. O serviço carregou o grafo em 5,5 ms neste processo.

| Medida | Execuções | Média | Mediana |
| --- | ---: | ---: | ---: |
| Primeira inferência, somente `forward` | 1 | 442,1 ms | — |
| Primeira inferência, pipeline completo | 1 | 493,8 ms | — |
| `forward` após aquecimento | 5 | 406,1 ms | 411,4 ms |
| Pré e pós-processamento após aquecimento (estimado por diferença) | 5 | 42,1 ms | 41,3 ms |
| Pipeline ESPCN após aquecimento | 5 | 448,2 ms | 450,7 ms |
| Experimento com quatro métodos e métricas | 5 | 588,0 ms | 572,1 ms |

Os interpoladores clássicos demoraram 6–7 ms em média para ampliar a mesma
entrada 640×480. O pico RSS do processo Python com bibliotecas importadas e
inferência foi 393,9 MiB. Retendo simultaneamente os quatro modelos dos módulos
03–06, o pico medido foi 410,4 MiB. RSS inclui runtime e bibliotecas; não é uma
medida isolada de RAM dos pesos. O download não foi cronometrado porque o arquivo
já estava presente.

### Métricas e exportação

MSE e PSNR são calculados nos três canais RGB, após conversão para float64 para
evitar overflow uint8. SSIM não está implementado; é opcional e foi deixado de
fora para não introduzir dependência ou alegar uma janela/bordas sem validação
contra uma referência independente. O relatório de avaliação mostra dimensões,
MSE, PSNR, tempo por método e os melhores valores observados. Não há métricas de
referência quando apenas uma imagem LR é ampliada.

O módulo permite baixar cada resultado como PNG, a comparação em folha de
contato PNG, métricas CSV e metadados JSON. Se PSNR for infinito, JSON contém
`null` em `psnr_db` e `true` em `psnr_infinite`, preservando JSON válido.
Arquivos são codificados em memória; uploads não são gravados em disco.

### Aplicações e roteiro para seminário

Ampliação pode apoiar visualização de fotografias pequenas, materiais para
texturas 3D, conteúdo legado em jogos e etapas de renderização. ESPCN recebe uma
imagem isolada: não usa movimento, profundidade nem quadros anteriores. Métodos
de super-resolução temporal podem aproveitar essas fontes de informação. A
comparação conceitual com tecnologias de renderização como DLSS não implica que
ESPCN implemente o pipeline, entradas ou arquitetura dessas tecnologias.

Roteiro sugerido: (1) mostrar uma matriz 2×2 e o vizinho mais próximo;
(2) mover `a` e `b` na média bilinear; (3) comparar os kernels e localizar
overshoot bicúbico; (4) mostrar a entrada de quatro canais e a saída do
PixelShuffle; (5) executar ESPCN x2 e identificar luminância, pesos e fator;
(6) executar avaliação controlada, ler MSE/PSNR e tempo; (7) discutir detalhes
plausíveis, limites do benchmark e diferença para super-resolução temporal.

## Validação manual

```bash
uv sync --locked
uv run python scripts/download_models.py --model super_resolution
uv run streamlit run app.py
```

Abra `http://localhost:8501`, escolha `06 · Super-resolução de imagens`, confira
as abas, selecione a foto licenciada, execute a interpolação, a inferência e o
experimento controlado. Baixe PNG, CSV e JSON e confira o SHA-256 apresentado.
Depois de preparar o checkpoint, a inferência e as exportações executam offline.

## Referências

- [Artigo ESPCN — CVPR 2016, CVF Open Access](https://openaccess.thecvf.com/content_cvpr_2016/html/Shi_Real-Time_Single_Image_CVPR_2016_paper.html)
- [Repositório TF-ESPCN e checkpoint x2](https://github.com/fannymonori/TF-ESPCN/tree/master/export)
- [LICENSE Apache-2.0 do TF-ESPCN](https://github.com/fannymonori/TF-ESPCN/blob/master/LICENSE)
- [OpenCV contrib: modelos e módulo dnn_superres](https://github.com/opencv/opencv_contrib/blob/4.x/modules/dnn_superres/README.md)
- [Página do conjunto DIV2K e condições de uso](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

[TF-ESPCN de Fanny Monori]: https://github.com/fannymonori/TF-ESPCN
[LICENSE do repositório declara Apache-2.0]: https://github.com/fannymonori/TF-ESPCN/blob/master/LICENSE
[termos do DIV2K restringem o conjunto a pesquisa acadêmica e apontam que os direitos das imagens pertencem a seus autores]: https://data.vision.ee.ethz.ch/cvl/DIV2K/
