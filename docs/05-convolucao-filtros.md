# 05 — Convolução e filtros de imagens

## Objetivos

O módulo 02 explora filtros espaciais em imagens RGB ou em escala de cinza. A
interface permite editar kernels, comparar convolução matemática e correlação
cruzada, conferir uma soma à mão, alterar padding e stride, visualizar bordas e
examinar mapas de características. O processamento é determinístico, local e
executado em CPU; não há modelo treinado.

## Fundamentação matemática

Uma imagem em cinza é uma matriz `X` de altura `H` e largura `W`; uma imagem RGB
é um tensor `H × W × 3`. Um kernel `K` é uma matriz pequena de pesos. Para cada
posição, toma-se uma vizinhança do mesmo tamanho, multiplica-se cada par de
valores elemento a elemento e soma-se o resultado. A soma é o valor de saída
naquela posição; a matriz de todas as somas é um mapa de características.

A fórmula de **correlação cruzada** usada na interface é:

```text
Y(i,j) = soma_u soma_v K(u,v) * X(i+u,j+v)
```

Na **convolução matemática**, o kernel é invertido nos eixos espacial vertical
e horizontal antes dessa soma. Escrito com índices centrados, isso equivale a
usar `K(-u,-v)`. Os nomes não representam operações idênticas para kernels
assimétricos. O editor inclui um kernel assimétrico e permite comparar as duas
respostas. Para kernels simétricos por rotação de 180°, como os filtros de
desfoque apresentados, os resultados coincidem. Bibliotecas de Deep Learning
frequentemente chamam de “convolução” a correlação cruzada, sem inverter o
kernel.

O **padding** define valores além das bordas para que regiões próximas à margem
também sejam processadas. O **stride** `S` é o número de pixels entre posições
consecutivas do kernel. Sem dilatação, a dimensão de saída em cada eixo é:

```text
O = floor((N + 2P - K) / S) + 1
```

`N` é a dimensão de entrada, `P` é o padding simétrico em cada lado, `K` é a
dimensão do kernel e `S` é o stride. A fórmula é aplicada uma vez à altura e
outra à largura. A opção chamada “zero · mesma dimensão no stride 1” usa kernel
ímpar e `P = K // 2` em cada lado; assim, para `S=1`, a saída tem as dimensões
da entrada. Para strides 2 e 3, a saída diminui de acordo com a fórmula.

## Filtros implementados

Os sete kernels podem ser escolhidos no editor e na seção de filtros:

| Filtro | Kernel | Finalidade e comportamento |
| --- | --- | --- |
| Identidade | `[[0,0,0],[0,1,0],[0,0,0]]` | Copia a amostra central; referência para testar alinhamento. |
| Desfoque médio | `1/9 * [[1,1,1],[1,1,1],[1,1,1]]` | Faz a média da vizinhança; simples, mas borra detalhes e bordas. |
| Desfoque gaussiano | `1/16 * [[1,2,1],[2,4,2],[1,2,1]]` | Dá peso maior ao centro; suaviza ruído, removendo detalhes finos. |
| Sobel X | `[[-1,0,1],[-2,0,2],[-1,0,1]]` | Estima mudança horizontal e responde a bordas verticais. |
| Sobel Y | `[[-1,-2,-1],[0,0,0],[1,2,1]]` | Estima mudança vertical e responde a bordas horizontais. |
| Laplaciano | `[[0,-1,0],[-1,4,-1],[0,-1,0]]` | Aproxima `4*centro - vizinhos`, sensível a mudanças rápidas e ruído. |
| Realce de nitidez | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` | Amplifica o centro em relação aos vizinhos; pode acentuar ruído. |

Os sinais Sobel usam coordenadas de imagem: X cresce para a direita e Y para
baixo. Com a correlação cruzada mostrada, Sobel X responde positivamente a
intensidade crescente da esquerda para a direita; Sobel Y responde
positivamente a intensidade crescente de cima para baixo. A transição contrária
inverte o sinal. O Laplaciano usa centro `+4` e vizinhos `−1`, aproximação do
negativo da soma das segundas diferenças; inverter todos os coeficientes
inverteria a resposta. Os filtros de derivada têm soma zero e não são
normalizados.

O editor aceita kernels 3 × 3 e 5 × 5, edição coeficiente por coeficiente,
restauração do preset inicial, operação, padding e stride. A normalização
opcional divide os coeficientes pela soma quando ela não é zero. Isso preserva
a escala média de kernels de suavização; kernels com soma zero mantêm seus
valores e não são normalizados.

## Cálculo passo a passo

A demonstração oferece uma matriz de intensidades 5 × 5 conhecida ou um recorte
pequeno da imagem atual em cinza. Ela permite selecionar uma posição de saída e
mostra a região de entrada (incluindo os zeros, quando há padding zero), o
kernel efetivamente orientado, os produtos elemento a elemento, o somatório, o
resultado bruto e o mapa visualizado. O valor apresentado é obtido pela mesma
rotina de referência que preenche a saída; testes comparam cada resultado
passo a passo com a posição correspondente do mapa completo.

A referência didática usa loops explícitos e limita o cálculo a 1 milhão de
multiplicações. O caminho otimizado usa `cv2.filter2D` sobre arrays `float64` e
amostra os centros conforme o stride. Os dois caminhos compartilham a mesma
convenção de kernel e padding e são comparados em testes com tolerância
`rtol=1e-12`, `atol=1e-12` em matrizes pequenas.

## Padding, stride e imagens pequenas

As opções são `valid` (sem padding), preenchimento de zeros simétrico,
replicação da borda e reflexão da borda. Strides disponíveis: 1, 2 e 3. A
validação rejeita kernel maior que a entrada em `valid`, formas de saída vazias,
strides inválidos e reflexão em eixos com menos de dois pixels. `reflect` segue a
semântica de `numpy.pad(mode="reflect")`, sem repetir o pixel de borda; `replicate`
repete o pixel da margem.

## Visualização e valores

As respostas são mantidas como `float64`, incluindo valores negativos e valores
acima de 255. O controle visual oferece clipping para 0–255, normalização
min-max, magnitude absoluta e mapa divergente azul-negativo/vermelho-positivo
para respostas escalares. Normalização min-max de uma resposta constante mostra
uma imagem preta. A conversão para exibição não modifica o mapa bruto; mínimo,
máximo e dimensões são informados junto da imagem. Para uma resposta RGB, as
opções de visualização escalar aplicam min-max ao tensor como um todo.

Tempo de processamento, quando exibido na seção de filtros, mede uma aplicação
otimizada em memória. Não inclui leitura do arquivo, upload, conversão de cor ou
renderização do navegador; portanto, não é uma comparação de ponta a ponta.

Medição simples realizada em 2026-12-04 nesta sessão: uma aplicação de Sobel X,
padding zero, em imagens cinza `uint8` geradas com NumPy e dimensões indicadas
abaixo. O caminho converte a entrada para `float64`; cada valor é uma única
execução, sem aquecimento, e varia conforme carga e estado do sistema.

| Resolução | Tempo observado |
| --- | ---: |
| 320 × 240 | 9,03 ms |
| 640 × 480 | 22,74 ms |
| 1920 × 1080 | 64,14 ms |

CPU identificada pelo ambiente: AMD Ryzen 7 5825U with Radeon Graphics. Os
valores são indicativos desta execução, não garantias de desempenho.

## Detecção de bordas

As respostas são `Gx = SobelX(I)` e `Gy = SobelY(I)`. A magnitude combinada é:

```text
G = sqrt(Gx² + Gy²)
```

Gx responde à variação horizontal, Gy à variação vertical, e a magnitude resume
a intensidade da mudança sem preservar seu sinal. A interface mostra a imagem,
as duas respostas direcionais e a magnitude.

## Mapas de características e CNNs

A seção de feature maps aplica Sobel X, Sobel Y, nitidez, desfoque e Laplaciano à
mesma imagem. Em uma rede neural convolucional (CNN), mapas de características
representam respostas de filtros e os kernels podem ser ajustados durante o
treinamento. Aqui os kernels são definidos manualmente; as operações não
constituem um modelo de IA treinado. A demonstração opcional aplica
`ReLU(x) = max(0,x)` ao mapa Sobel X e compara a visualização antes e depois.

## Decisões arquiteturais e segurança

- `core/convolution.py` concentra validação, kernels, dimensões, operações,
  visualização, gradiente, ReLU e referência didática.
- `modules/image_convolution.py` contém a interface Streamlit. O módulo reutiliza
  `services/image_loader.py`, preservando limites de upload de 12 MiB, 8 milhões
  de pixels, 8192 pixels por dimensão, EXIF, transparência e formatos aceitos.
- Não foram adicionadas dependências. OpenCV e NumPy já faziam parte do projeto.
- Imagens de entrada precisam conter valores reais finitos. Kernels são
  quadrados 3 × 3 ou 5 × 5 com coeficientes reais finitos.
- O caminho otimizado processa também RGB, aplicando o mesmo kernel a cada
  canal, sem misturar canais.

## Limitações

- O modo `valid` não calcula saídas quando qualquer eixo é menor que o kernel.
- A implementação trabalha com kernels quadrados ímpares 3 × 3 ou 5 × 5 e não
  implementa dilatação.
- Um filtro em RGB aplica os mesmos coeficientes independentemente a R, G e B.
- O mapa divergente é oferecido para resultados escalares; respostas RGB são
  normalizadas globalmente para exibição.
- O benchmark é uma medição local simples de uma execução e varia com CPU,
  tamanho, carga do sistema e versão das bibliotecas.
- Os kernels do módulo são exemplos determinísticos, não pesos aprendidos.

## Testes

`tests/test_image_convolution.py` cobre kernels predefinidos, normalização,
convenções de correlação e convolução, kernels assimétricos, quatro paddings,
stride e dimensões, entradas inválidas, valores negativos, overflow `uint8`,
estratégias de visualização, gradiente, ReLU, equivalência didática/otimizada,
cálculo manual e navegação/renderização Streamlit. A suíte existente do módulo
01 continua cobrindo carregamento seguro, propriedades de imagem e regressão da
interface anterior.

## Roteiro sugerido para o seminário

1. Escolha a matriz conhecida e percorra a soma do kernel, mostrando os produtos.
2. No editor, mantenha o kernel assimétrico e alterne correlação e convolução.
3. Troque para identidade, blur gaussiano e Sobel X; compare os valores brutos e
   as visualizações.
4. Altere padding e stride e calcule à mão altura e largura da saída.
5. Mostre Gx, Gy e magnitude na seção de detecção de bordas.
6. Compare os cinco mapas de características e aplique ReLU.
7. Relacione filtros definidos manualmente com kernels que uma CNN aprende,
   deixando claro que este módulo não contém um modelo treinado.
