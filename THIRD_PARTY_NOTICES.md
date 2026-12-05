# Avisos de terceiros

O NeuroVision Lab usa bibliotecas e modelos de terceiros. Este arquivo identifica
as dependências diretas e os conjuntos de dados associados aos pesos. Ele não
substitui os arquivos de licença distribuídos dentro dos pacotes, nem é uma
conclusão jurídica sobre todo uso possível. As versões concretas estão travadas
em `uv.lock`; as licenças dos artefatos instalados devem ser consultadas junto
com cada distribuição.

## Dependências diretas

| Componente | Uso | Licença indicada pelo projeto upstream |
| --- | --- | --- |
| NumPy | Matrizes e operações numéricas | BSD 3-Clause; [licença](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| OpenCV Python headless | Operações de imagem e DNN | Apache 2.0; a distribuição inclui avisos de terceiros |
| Pillow | Leitura e escrita de imagens | MIT-CMU; [licença](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| Streamlit | Interface web local | Apache 2.0; [licença](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| PyTorch | Tensores e execução dos modelos | BSD-style; a distribuição inclui avisos e licenças de componentes agrupados |
| Torchvision | Modelos e transformações pré-treinados | BSD; [licença](https://github.com/pytorch/vision/blob/main/LICENSE) e avisos na distribuição |
| pytest (desenvolvimento) | Testes automatizados | MIT |
| Ruff (desenvolvimento) | Lint e formatação | MIT |
| Hatchling (build) | Construção do pacote | MIT |

As versões transitivas também têm termos próprios. A lista resolvida, com hashes
e origens, está em `uv.lock`; mantenha os avisos/licenças de cada distribuição ao
redistribuí-la. PyTorch e OpenCV incorporam componentes de terceiros, cujos
avisos são mais extensos que a licença principal.

## Pesos pré-treinados e dados

Os checkpoints não são versionados no Git. O script de preparação os baixa para
um cache local ignorado. O código informa a origem, versão dos pesos e hash:

- MobileNetV3 Small ImageNet-1K V1, SSDLite320 MobileNetV3 Large COCO V1 e
  LR-ASPP MobileNetV3 Large COCO_WITH_VOC_LABELS_V1 são pesos publicados pelo
  Torchvision. O código-fonte do Torchvision é BSD, mas as condições do conjunto
  de treinamento também importam. [Os termos do ImageNet](https://www.image-net.org/download)
  limitam o uso das imagens ao contexto de pesquisa e educação não comercial.
- O checkpoint ESPCN x2 vem do projeto
  [TF-ESPCN](https://github.com/fannymonori/TF-ESPCN), sob Apache 2.0. O modelo
  foi treinado com [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/); os termos
  desse conjunto restringem o uso à pesquisa acadêmica. Não foi encontrada
  licença específica que amplie os direitos de redistribuição do checkpoint.
- A foto demonstrativa de detecção é creditada ao autor e publicada sob CC BY 4.0.
  Para COCO, as anotações são CC BY 4.0, enquanto os direitos das imagens seguem
  os termos individuais do Flickr. [Termos oficiais do COCO](https://cocodataset.org/dataset/termsofuse.htm).

## Uso e distribuição

O código autoral deste repositório está sob MIT, conforme `LICENSE`. A aptidão
para demonstração acadêmica decorre da finalidade educacional declarada e das
licenças das dependências; não é uma opinião jurídica. A publicação do código
fonte sem os checkpoints mantém essa separação, mas a aplicação pode baixá-los
sob demanda. O projeto não declara liberados o uso comercial, o reempacotamento
ou a redistribuição dos pesos ou das imagens de treinamento. Reavalie os termos
dos dados e de cada checkpoint antes de ampliar o uso.
