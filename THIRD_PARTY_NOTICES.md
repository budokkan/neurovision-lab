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

## Pesos pré-treinados, dados e imagem demonstrativa

Os checkpoints não são versionados no Git. O script de preparação os baixa para
um cache local ignorado. O código informa a origem, versão dos pesos e hash:

- MobileNetV3 Small ImageNet-1K V1, SSDLite320 MobileNetV3 Large COCO V1 e
  LR-ASPP MobileNetV3 Large COCO_WITH_VOC_LABELS_V1 são pesos publicados pelo
  Torchvision. A licença BSD do código-fonte do Torchvision não determina, por
  si só, os termos dos dados associados aos pesos. [O acordo de acesso do
  ImageNet](https://image-net.org/accessagreement) limita o uso do conjunto a
  pesquisa não comercial e educação.
- O projeto upstream [TF-ESPCN](https://github.com/fannymonori/TF-ESPCN) declara
  Apache 2.0 para seu projeto. O checkpoint ESPCN x2 baixado pelo NeuroVision
  Lab não tem uma licença específica identificada que confirme direitos de
  redistribuição do arquivo. O modelo está associado ao [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/),
  cujo material é disponibilizado para pesquisa acadêmica e mantém direitos dos
  titulares originais. Não presumir autorização comercial ou de redistribuição.
- A fotografia de demonstração de detecção é “Dog by the pool”, de Doriguzzi,
  disponibilizada sob CC BY 4.0; a cópia do projeto foi redimensionada. Consulte
  `assets/demo/ATTRIBUTION.md` e a [página do arquivo](https://commons.wikimedia.org/wiki/File:Dog_by_the_pool.jpg).
- Para COCO, as anotações são CC BY 4.0, enquanto direitos das fotografias
  seguem os termos individuais do Flickr. Consulte os [termos oficiais do
  COCO](https://cocodataset.org/dataset/termsofuse.htm) e o [aviso do
  Torchvision sobre datasets](https://github.com/pytorch/vision#disclaimer-on-datasets).

## Uso e distribuição

O código autoral deste repositório está sob MIT, conforme `LICENSE`. Essa licença
não se estende automaticamente a bibliotecas, checkpoints, datasets ou imagens.
A demonstração acadêmica local é o escopo considerado pela auditoria, não uma
opinião jurídica nem autorização universal. O código pode baixar pesos de suas
origens sob demanda; o projeto não declara liberados uso comercial,
reempacotamento ou redistribuição dos pesos e imagens de treinamento. Reavalie
os termos de cada fonte e checkpoint antes de ampliar o uso.

## Tipografia da interface

- Instrument Serif, de Rodrigo Fuenzalida e Jordan Egstad, distribuída sob
  SIL Open Font License 1.1. Consulte [a licença local](assets/fonts/InstrumentSerif-OFL.txt).
- Instrument Sans, distribuída sob SIL Open Font License 1.1.
  Consulte [a licença local](assets/fonts/InstrumentSans-OFL.txt).
