# Guia de demonstração — 19 minutos

O roteiro assume que dependências e checkpoints já foram preparados e que o app está aberto. Use a foto de demonstração licenciada para classificação, detecção e segmentação; cite sua atribuição em `assets/demo/ATTRIBUTION.md`. Para módulos 01 e 02, use uma imagem gerada localmente. Para super-resolução, use a foto licenciada ou imagem local. Se a rede da sala for instável, prepare tudo antes.

## Roteiro cronometrado

| Tempo | Etapa | Objetivo |
| --- | --- | --- |
| 00:00–02:00 | Introdução | Explicar imagem como dados, processamento e inferência local |
| 02:00–04:00 | Módulo 01 | Mostrar pixels, canais e quantização |
| 04:00–07:00 | Módulo 02 | Demonstrar kernel, convolução e bordas |
| 07:00–10:00 | Módulo 03 | Classificar e interpretar Top-k/Softmax |
| 10:00–13:00 | Módulo 04 | Localizar objetos em caixas |
| 13:00–16:00 | Módulo 05 | Comparar máscara semântica e composição |
| 16:00–18:00 | Módulo 06 | Comparar interpolação tradicional e ESPCN |
| 18:00–19:00 | Fechamento | Resumir limites, reprodutibilidade e licença |

## Preparação antes da apresentação

- Execute `uv sync --locked` e `uv run python scripts/download_models.py` com antecedência.
- Inicie `uv run streamlit run app.py`; confirme o endereço local e abra as páginas.
- Teste a foto e uma imagem alternativa em cada módulo. Verifique exports caso vá mostrá-los.
- Desative notificações do sistema e deixe o terminal disponível para diagnóstico.
- Evite depender de internet durante a demonstração. Pesos devem estar no cache local.

## Fala e ações sugeridas

### 00:00–02:00 — Introdução

**Fala:** “O laboratório acompanha o caminho de uma imagem: primeiro representamos seus pixels, depois aplicamos transformações locais e, por fim, observamos tarefas de visão computacional com modelos pré-treinados.” Explique que modelos são inferência local em CPU e que o projeto não treinou esses modelos.

**Tela:** mostre a navegação com seis módulos e a fonte da imagem. Diga que tempos são relativos à máquina usada.

### 02:00–04:00 — Módulo 01: representação digital

**Objetivo:** demonstrar que imagem é uma grade de amostras e canais discretos.

**Ação:** selecione Tabuleiro quadriculado ou Gradiente RGB; abra Explorador de pixels e Canais RGB; altere “Bits por canal” na aba Quantização.

**Resultado observável:** valores de pixels/canais e redução de níveis visível na imagem e histograma.

**Conceito:** amostragem espacial e quantização de intensidade.

**Aplicação:** pré-processamento, compressão e inspeção de imagens.

**Se houver falha:** selecione uma das imagens geradas localmente ou recarregue a página.

### 04:00–07:00 — Módulo 02: convolução e filtros

**Objetivo:** relacionar kernel com transformação de vizinhanças.

**Ação:** use uma imagem geométrica, abra Editor de kernel, compare filtro de suavização com Sobel, inspecione Cálculo passo a passo; varie padding e stride.

**Resultado observável:** suavização ou realce de contornos e alteração da dimensão/valores com padding/stride.

**Conceito:** soma ponderada local; ressalve que o cálculo interativo é correlação cruzada, equivalente à convolução para kernels simétricos.

**Aplicação:** extração de características e filtragem em pipelines gráficos.

**Se houver falha:** restaure os valores iniciais do filtro. Explique o kernel 3×3 na tela sem executar outro cálculo.

### 07:00–10:00 — Módulo 03: classificação

**Objetivo:** mostrar inferência de uma classe entre categorias conhecidas pelo modelo.

**Ação:** envie a foto licenciada e pressione **Classificar imagem com MobileNetV3 Small**. Mostre Top-1/Top-5, logits e Softmax.

**Resultado observável:** classes ranqueadas e tempos do processamento; a saída específica pode variar conforme o conteúdo e as versões.

**Conceito:** logits normalizados pelo Softmax e escolha Top-k.

**Aplicação:** triagem ou indexação visual, sempre com validação humana.

**Se houver falha:** não fabrique previsão. Explique o fluxo e apresente o resultado registrado na auditoria apenas como medição histórica naquela foto/máquina.

### 10:00–13:00 — Módulo 04: detecção

**Objetivo:** distinguir classificação de localização.

**Ação:** escolha Foto licenciada de demonstração e execute **Detectar objetos com SSDLite320**. Ajuste o limiar e mostre caixas, rótulos e opção de exportação.

**Resultado observável:** caixas de objetos detectados com escores; quantidade depende do limiar.

**Conceito:** caixa delimitadora, confiança e supressão de sobreposição; IoU ajuda a comparar caixas.

**Aplicação:** inventário visual e percepção em robótica, como exemplos que exigem validação.

**Se houver falha:** não crie caixas manualmente como se fossem saída. Explique a diferença para classificação e mencione que a auditoria obteve detecções reais na foto testada.

### 13:00–16:00 — Módulo 05: segmentação

**Objetivo:** mostrar saída densa por pixel em vez de uma caixa por objeto.

**Ação:** execute **Segmentar imagem com LR-ASPP**, abra Máscaras e estatísticas e Composição alfa; altere opacidade ou fundo.

**Resultado observável:** mapa de classes e composição visual que muda com os controles.

**Conceito:** rótulo semântico por pixel; máscara não é ground truth nem separa necessariamente instâncias.

**Aplicação:** recorte aproximado, edição visual e composição.

**Se houver falha:** explique a distinção entre máscara, caixa e classe global; não apresente máscara simulada como inferência.

### 16:00–18:00 — Módulo 06: super-resolução

**Objetivo:** comparar interpolação com uma rede neural de fator x2.

**Ação:** clique **Ampliar com métodos tradicionais**, compare vizinho mais próximo, bilinear e bicúbica; depois **Executar super-resolução ESPCN x2** e examine a mesma região.

**Resultado observável:** saída com dimensões ampliadas e diferenças de bordas/textura; uma imagem maior não garante recuperar detalhe verdadeiro.

**Conceito:** interpolar amostras versus estimar detalhes plausíveis a partir de um modelo aprendido.

**Aplicação:** visualização e restauração experimental, sem prometer informação perdida.

**Se houver falha:** use método tradicional para manter a comparação e explique ESPCN com o resultado documentado em [docs/09](09-super-resolucao.md).

### 18:00–19:00 — Fechamento

Reforce: operações clássicas são transparentes e controláveis; modelos aprendidos oferecem saídas condicionadas a dados/classes; resultados precisam de interpretação. Cite que validação é Linux/CPU local, 128 testes aprovados, CI remota ainda sem execução documentada e restrições de terceiros em [avisos](../THIRD_PARTY_NOTICES.md). Termine com a pergunta: “Qual informação visual cada representação preserva ou descarta?”

## Plano de contingência

| Problema | Ação durante a apresentação |
| --- | --- |
| Modelo demora ou falha | Aguarde uma única tentativa; se persistir, mostre o módulo clássico e explique a diferença entre fluxo e inferência. |
| Checkpoint ausente | Não tente depender de download ao vivo. Apresente operação matemática/limites e use a medição histórica identificada como tal. |
| Upload rejeitado | Use imagem local menor que 12 MiB, 8 MP e 8192 px por lado. |
| Resultado inesperado | Trate como exemplo de limite do modelo; não ajuste a imagem até obter resposta desejada sem declarar a mudança. |
| Aplicação fecha | Reinicie pelo terminal com `uv run streamlit run app.py`; se não houver tempo, use capturas previamente preparadas e identificadas como capturas, não saída ao vivo. |
