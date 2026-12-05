# Relatório técnico e acadêmico

**Projeto:** NeuroVision Lab — versão candidata 1.0.0<br>
**Curso:** Engenharia de Software, Universidade do Distrito Federal (UnDF)<br>
**Disciplina:** Computação Gráfica<br>
**Equipe registrada:** Tiago, Giovanna, João Pedro e Camila. O registro disponível atribui a João Pedro a responsabilidade pelo desenvolvimento técnico; não há evidência suficiente para detalhar contribuições individuais adicionais.

## Resumo

O NeuroVision Lab é uma aplicação didática local que conecta representação digital de imagens, operações espaciais e modelos de visão computacional por uma interface interativa. Seis módulos cobrem pixels, convolução/filtros, classificação, detecção, segmentação e super-resolução. Os módulos clássicos são explicados com operações determinísticas; quatro modelos pré-treinados de terceiros podem executar em CPU. A validação documentada foi feita em Linux x86_64, com Python 3.12, 128 testes aprovados e inferência conjunta offline. Os resultados são evidências de funcionamento em um ambiente delimitado, não uma avaliação científica geral de acurácia.

**Palavras-chave:** computação gráfica; visão computacional; processamento digital de imagens; redes neurais convolucionais; aplicações educacionais.

## 1. Problema e objetivos

Conceitos de imagem digital, transformações locais e redes neurais costumam ser estudados separadamente. O objetivo geral foi construir um laboratório visual que torne observáveis as relações entre pixels, operações matriciais e tarefas de visão. Objetivos específicos: (1) permitir manipulação de imagens e parâmetros; (2) mostrar operações clássicas intermediárias; (3) executar modelos existentes localmente; (4) registrar limitações, dependências e condições de reprodução.

## 2. Método e escopo

Trata-se de um artefato educacional de engenharia de software, com implementação incremental e testes automatizados. Não houve treinamento de novos modelos nem protocolo de avaliação estatística de qualidade sobre conjunto de teste próprio. Os modelos usam pesos publicados pelo Torchvision ou checkpoint ESPCN de terceiros. Resultados pontuais abaixo são ensaios funcionais/temporais reproduzidos na máquina da auditoria.

## 3. Arquitetura e tecnologias

A interface é implementada com Streamlit; NumPy e OpenCV apoiam transformações de imagem; Pillow decodifica formatos permitidos; PyTorch/Torchvision executam modelos de classificação, detecção e segmentação; OpenCV DNN executa o grafo ESPCN. `uv.lock` fixa dependências e origem CPU dos wheels PyTorch/Torchvision. A separação em `src/neurovision/core`, `modules`, `services` e `ui` separa operações puras, páginas, inferência e componentes de interface. Checkpoints ficam em cache local, verificados por hashes, e não são versionados.

## 4. Fundamentos matemáticos

Uma imagem colorida pode ser modelada como tensor discreto `I: {0,…,H−1} × {0,…,W−1} → {0,…,255}³`. Em escala de cinza, uma transformação usual combina os canais com pesos de luminância; a quantização uniforme reduz os níveis possíveis por canal. Histograma `h(k)` conta pixels de intensidade `k`, útil para observar distribuição, mas não preserva a disposição espacial.

Uma transformação linear local associa a vizinhança a um kernel (K). A correlação cruzada é

\[
Y(i,j)=\sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}K(u,v)I(i+u,j+v),
\]

com ajustes nos índices conforme padding e stride. A convolução matemática inverte o kernel nas duas dimensões; filtros simétricos produzem o mesmo resultado para as duas operações. Padding define tratamento de fronteira, e stride define o passo da janela. Sobel aproxima derivadas espaciais; magnitude dos gradientes evidencia transições, sem constituir segmentação semântica.

Uma CNN aplica convoluções, não linearidades, normalizações e reduções para transformar tensores em representações. Classificação produz logits `z_c`, frequentemente convertidos em `p_c = e^{z_c}/Σⱼe^{zⱼ}` pelo Softmax. Esse vetor é condicionado às classes do modelo. Detecção associa classe, escore e caixa delimitadora; IoU compara caixa prevista `A` e referência `B`: `IoU = |A ∩ B|/|A ∪ B|`. Segmentação semântica prevê uma classe por pixel. Super-resolução aprende uma função de baixa para alta resolução; ESPCN usa reorganização de canais (PixelShuffle) para ampliar a grade espacial.

## 5. Módulos e relação com computação gráfica

| Módulo | Operação explorada | Relação com IA / CG |
| --- | --- | --- |
| 01 | Amostragem, canais, quantização, histogramas | Representação e transformação do sinal visual |
| 02 | Correlação/convolução e filtros espaciais | Operação fundamental de filtragem e componente de CNN |
| 03 | Top-k e Softmax | Inferência de classe condicionada a um vocabulário |
| 04 | Caixas, limiar, IoU e NMS | Localização de instâncias e composição de sobreposições |
| 05 | Máscara por pixel e alfa | Rotoscopia/recorte semântico aproximado e composição gráfica |
| 06 | Interpolação e ESPCN x2 | Reconstrução espacial, comparação de métricas e visualização |

## 6. Modelos e dados

- **MobileNetV3 Small ImageNet-1K V1:** classificação em mil categorias, conforme pesos selecionados pelo Torchvision.
- **SSDLite320 MobileNetV3 Large COCO V1:** detecção de objetos com classes COCO.
- **LR-ASPP MobileNetV3 Large COCO_WITH_VOC_LABELS_V1:** segmentação com as 20 classes Pascal VOC mais fundo.
- **ESPCN x2:** super-resolução por fator 2, checkpoint do projeto TF-ESPCN.

Os conjuntos associados têm termos próprios. A variante de segmentação não transforma as imagens de entrada em ground truth. A licença do código do projeto não concede automaticamente direitos sobre pesos ou imagens. Detalhes em [Avisos de terceiros](../THIRD_PARTY_NOTICES.md).

## 7. Procedimento de validação

A auditoria foi realizada em Linux x86_64, Python 3.12.16, uv 0.13.13, AMD Ryzen 7 5825U com 8 GB RAM e CPU, sem CUDA. O ambiente resolveu dependências travadas offline. A suíte local aprovada contém 128 testes, dos quais 8 são integrações com checkpoints reais. O ensaio integrado carregou os quatro modelos, executou inferência com conexões externas bloqueadas e verificou outputs. O fluxo CI existe, mas não foi executado remotamente; ele exclui testes de integração. Não houve inspeção visual em navegador.

## 8. Resultados observados

| Modelo / ensaio integrado | Carregamento do cache | Inferência após warmup | Observação |
| --- | ---: | ---: | --- |
| MobileNetV3 Small | 2,857 s | 0,052 s | Top-1 Rhodesian ridgeback |
| SSDLite320 MobileNetV3 Large | 0,304 s | 0,145 s | 300 detecções brutas; dog entre as classes |
| LR-ASPP MobileNetV3 Large | 0,205 s | 0,311 s | máscara 960 × 1280; 351.797 pixels dog |
| ESPCN x2, entrada 128 × 128 | 0,003 s | 0,011 s | saída 256 × 256 × 3 |

Pico RSS combinado: 522,6 MiB, medido com ESPCN 128 × 128. Esses tempos e saídas correspondem à fotografia e máquina especificadas na [auditoria](10-auditoria-homologacao.md); não são métricas de acurácia generalizáveis.

Em outro experimento, separado do ensaio integrado, uma imagem HR de 1280 × 960 foi reduzida para 640 × 480 e reconstruída por quatro métodos. MSE/PSNR medidos: vizinho mais próximo 72,6905 / 29,5160 dB; bilinear 79,4570 / 29,1295 dB; bicúbica 72,0082 / 29,5570 dB; ESPCN 67,5901 / 29,8320 dB. Cinco execuções do experimento completo: média 588 ms e mediana 572,1 ms. As condições estão em [docs/09](09-super-resolucao.md); os números não devem ser comparados diretamente com inferência integrada por serem diferentes protocolos.

## 9. Limitações e ameaças à validade

Uma imagem de demonstração e uma máquina não medem precisão, robustez ou generalização. Tempos variam com CPU, threads, carga e warmup. A classe prevista pode não corresponder ao conteúdo real; classes não cobertas não podem ser detectadas. Máscaras e caixas são estimativas. Linux CPU é o único ambiente documentado. A CI remota ainda precisa de execução. O scanner de advisories não reconheceu os wheels PyTorch/Torchvision CPU, portanto não há resultado desse scanner para eles. Termos dos datasets restringem usos possíveis.

## 10. Reprodutibilidade

```bash
uv sync --locked
uv run python scripts/download_models.py
uv run streamlit run app.py
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

Para ambiente já em cache, a instalação pode ser feita com `uv sync --locked --offline`. Verifique a versão do Python e os hashes dos checkpoints conforme `scripts/download_models.py`.

## Referências

1. Howard, A. et al. “Searching for MobileNetV3.” ICCV, 2019. [Artigo](https://openaccess.thecvf.com/content_ICCV_2019/papers/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.pdf).
2. Liu, W. et al. “SSD: Single Shot MultiBox Detector.” ECCV, 2016. [Google Research](https://research.google/pubs/ssd-single-shot-multibox-detector/).
3. Shi, W. et al. “Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network.” CVPR, 2016. [Artigo](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shi_Real-Time_Single_Image_CVPR_2016_paper.pdf).
4. Torchvision, [documentação de modelos](https://docs.pytorch.org/vision/stable/models.html).
5. OpenCV, [DNN Super Resolution](https://docs.opencv.org/4.1.2/d9/de0/group__dnn__superres.html).

## Conclusão

O artefato atende ao escopo didático de reunir processamento clássico e inferência de visão computacional em uma aplicação local. A homologação observada sustenta uma demonstração acadêmica no ambiente documentado. Avaliação de acurácia ampla, compatibilidade multiplataforma, execução de CI hospedada e liberação irrestrita de artefatos exigem trabalho adicional.
