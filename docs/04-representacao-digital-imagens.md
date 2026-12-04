# 04 — Representação digital de imagens e pixels

## Objetivos

Permitir explorar uma imagem como uma grade finita de pixels, compreender canais
RGB e relacionar valores de intensidade a matrizes, histogramas e quantização.
As operações são determinísticas, executadas localmente em CPU e não usam modelos
treinados.

## Fundamentação matemática

Uma imagem RGB de altura `H` e largura `W` é representada como um tensor
`H × W × 3`. Para cada posição, `I(x,y) = [R(x,y), G(x,y), B(x,y)]`. Em RGB de
8 bits, cada componente é um inteiro entre 0 e 255, oferecendo
`256³ = 16.777.216` combinações. Alguns frameworks de Deep Learning organizam o
mesmo tensor como `C × H × W`.

A contagem de pixels é `N = largura × altura`. A matriz RGB bruta ocupa
`largura × altura × 3` bytes em `uint8`. Essa estimativa não inclui metadados,
buffers temporários nem overhead de objetos Python, e não é o tamanho do arquivo
comprimido.

A média de canais é `round((R + G + B) / 3)`. A segunda conversão usa luma BT.601:
`Y' = round(0,299R + 0,587G + 0,114B)`. Os coeficientes descrevem luma de sinais
codificados; `Y'` não é uma medida de luminância linear física. Cálculos ocorrem
em ponto flutuante para evitar overflow de `uint8`; o arredondamento usa
`np.rint` (mais próximo, empates para o par) antes da conversão de volta a `uint8`.

Para quantização uniforme por canal, `L = 2^b`, com `b` entre 1 e 8. O valor é
associado ao nível mais próximo e reconstruído em uma grade uniforme que inclui
0 e 255. Em 8 bits a matriz é copiada sem alteração. Quantização limita níveis
disponíveis; não comprime o arquivo.

## Funcionalidades

1. Fundamentos de amostragem, pixels, resolução, canais, matrizes, tensores e
   relação com redes neurais convolucionais.
2. Imagens locais geradas programaticamente: gradiente RGB, formas geométricas,
   tabuleiro quadriculado e gradiente em cinza.
3. Upload de PNG, JPG/JPEG ou WEBP com dimensões, pixels e memória estimada.
4. Explorador com coordenadas, RGB, hexadecimal, amostra de cor e vizinhança
   ampliada por vizinho mais próximo.
5. Canais vermelho, verde e azul em intensidade cinza ou em cor isolada.
6. Comparação de média aritmética e luma BT.601.
7. Matrizes pequenas R, G, B e cinza associadas a uma região destacada.
8. Histogramas de 256 níveis com frequência e estatísticas.
9. Quantização RGB interativa de 1 a 8 bits por canal.

## Algoritmos e exemplos

- A seleção de pixel usa coordenadas cartesianas `(x, y)`, convertidas para a
  indexação de matriz `imagem[y, x]`. A origem é o canto superior esquerdo.
- Uma região quadrada é centralizada no ponto selecionado e deslocada para dentro
  da imagem nas bordas. Se a imagem for menor que a janela, retorna-se a área
  disponível sem padding artificial.
- Para o pixel RGB `[250, 128, 0]`, a cor hexadecimal é `#FA8000`.
- O histograma é calculado com 256 bins por canal. A soma das frequências é igual
  ao número de pixels daquele canal; frequência não retém localização espacial.
- Pillow fornece RGB. Se futuramente houver chamadas OpenCV que esperem BGR, a
  conversão de ordem deve ser explícita.

## Decisões técnicas

- A matemática fica em funções NumPy fora da interface Streamlit, facilitando
  testes com matrizes pequenas de valores conhecidos.
- Uploads permanecem em memória, não são gravados no repositório e não são
  persistidos em cache. O limite é 12 MiB, 8 milhões de pixels e 8192 pixels por
  lado para restringir consumo de memória e arquivos malformados.
- `ImageOps.exif_transpose` aplica a orientação registrada. Transparência é
  composta sobre branco opaco antes de converter para RGB. Para arquivos
  animados, a demonstração usa apenas o primeiro quadro.
- Demonstrações não dependem de serviços externos. Não foi adicionada dependência.

## Limitações

- A entrada é convertida para RGB de 8 bits; perfis de cor ICC, profundidade
  superior a 8 bits e animações completas não são preservados.
- O arquivo original não é modificado, mas o navegador e o Streamlit mantêm o
  upload durante a sessão para suportar a interação.
- A escala de cinza é luma BT.601 ou média simples, não calibração radiométrica.
- A ampliação nearest-neighbor é uma visualização de pixels, não super-resolução.
- A quantização é uma paleta uniforme por canal, sem compressão de arquivo.

## Resultados dos testes

`uv run pytest -v`: **21 testes aprovados**. A suíte cobre geração de exemplos,
normalização de escala de cinza e transparência, orientação EXIF, entradas
malformadas e limites, metadados, coordenadas, canais, conversões, regiões,
histogramas, quantização, casos 1 × 1 e renderização/navegação com Streamlit
AppTest. `ruff check`, `ruff format --check` e `git diff --check` também passaram.
O tempo observado da suíte foi de aproximadamente 2 segundos; isso não é um
benchmark de desempenho de imagens grandes.

## Sugestão de demonstração no seminário

1. Abra **01 · Representação digital de imagens e pixels** e escolha o gradiente RGB.
2. Compare um pixel selecionado e sua cor hexadecimal com a vizinhança ampliada.
3. Observe o canal verde em cinza e em cor isolada; destaque a ordem RGB.
4. Compare média e luma em uma imagem com formas coloridas.
5. Selecione uma região 3 × 3 para relacionar visualmente pixels e matriz.
6. Mostre como o histograma conta intensidades sem registrar posição.
7. Reduza a quantização para 2 ou 3 bits e retorne a 8 bits para observar a
   preservação dos valores originais.
