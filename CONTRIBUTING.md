# Contribuindo

Obrigado por considerar melhorias no NeuroVision Lab. O projeto é um laboratório acadêmico; este guia descreve uma forma de contribuir, sem impor uma política formal de revisão já estabelecida.

## Ambiente

Requer Python 3.12 e uv. Na raiz do repositório:

```bash
uv sync --locked
uv run python scripts/download_models.py
```

Os pesos são necessários para os testes de integração e ficam em cache local ignorado pelo Git. Se dependências já estiverem em cache, `uv sync --locked --offline` pode ser usado.

## Alterações

- Mantenha operações numéricas testáveis e separadas da interface Streamlit quando possível.
- Preserve as verificações de formato, dimensão e tamanho de uploads.
- Não adicione pesos, imagens de dataset, dados pessoais, cache, `.venv` ou credenciais ao Git.
- Ao adicionar dependência ou modelo, atualize `pyproject.toml`, `uv.lock`, origem/hash, testes e avisos de terceiros.
- Atualize documentação e changelog quando o comportamento visível mudar.
- Evite afirmar métricas de desempenho/qualidade sem descrever dados, hardware e protocolo.

## Verificações locais

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
git diff --check
```

Os testes de integração usam os pesos reais. A CI configurada roda testes sem a marca `integration`.

## Pull requests

Descreva motivação, comportamento alterado e verificações executadas. Inclua evidência visual para mudanças de interface quando apropriado. Informe limitações conhecidas e confirme as licenças dos novos recursos. Uma convenção observada no histórico usa prefixos como `feat:`, `fix:`, `docs:`, `test:` e `chore:`; são exemplos, não regra obrigatória. Não inclua segredos nem conteúdo de terceiros sem atribuição e autorização.
