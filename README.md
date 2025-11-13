# Desafio MBA Engenharia de Software com IA - Full Cycle

Este projeto implementa um pipeline de RAG (Retrieval-Augmented Generation) para consultar conteúdos extraídos de PDFs por meio de agentes baseados em LangChain. A solução é compatível com modelos Gemini (Google) e OpenAI, com prioridade para Gemini quando ambas as credenciais estiverem configuradas.

## Pré-requisitos
- Python 3.9+
- `pip` (não utilize `uv`)
- Docker e Docker Compose
- Banco PostgreSQL com extensão `pgvector` (provisionado pelo `docker-compose.yml`)

## Configuração
1. Crie um ambiente virtual (opcional, porém recomendado):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
3. Copie o arquivo de variáveis e configure as credenciais:
   ```bash
   cp .env.example .env
   ```
   - Defina `GOOGLE_API_KEY` (preferencial) e/ou `OPENAI_API_KEY`.
   - Ajuste `DATABASE_URL`, `PG_VECTOR_COLLECTION_NAME` e `PDF_PATH` com seus valores locais.
4. Inicialize a infraestrutura:
   ```bash
   docker compose up -d
   ```

## Ingestão de documentos
Carregue o PDF indicado em `PDF_PATH` para o vetor de embeddings:
```bash
python3 src/ingest.py
```
O script divide o PDF em chunks, gera embeddings e salva tudo na coleção configurada no Postgres. Execute novamente sempre que atualizar o conteúdo do PDF.

## Execução do chat RAG
Com a base vetorial populada, execute o chat:
```bash
python3 src/chat.py
```
Digite as perguntas no terminal e finalize com `exit`, `quit` ou `sair`. O assistente exibe as fontes (página e arquivo) e o consumo de tokens observado na requisição.

## Comandos úteis
- Atualizar coleção vetorial sem redeployar: basta repetir `python3 src/ingest.py`.
- Verificar os serviços ativos: `docker compose ps`.
- Encerrar infraestrutura: `docker compose down`.

## Notas adicionais
- O projeto utiliza chunking recursivo e busca semântica com `langchain-postgres`.
- Caso o provedor preferencial falhe, a aplicação alterna automaticamente para o próximo disponível.
- Para testar novos PDFs sem persistir dados, altere `PG_VECTOR_COLLECTION_NAME` para um nome temporário antes de rodar a ingestão.
