# Repository Guidelines

## Project Structure & Module Organization
- `src/ingest.py`, `src/search.py`, and `src/chat.py` form the ingestion, retrieval, and chat entry points. Keep shared helpers close to their primary caller until more than one module needs them.
- `requirements.txt` locks the Python stack; update it when you add libraries and confirm the pinned versions remain compatible.
- `docker-compose.yml` provisions a PostgreSQL instance with the pgvector extension; treat it as the authoritative development datastore.
- `curso-langchain/` contains study material and experiments; do not depend on it at runtime. Keep production code inside `src/`.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` creates and activates the local virtualenv.
- `pip install -r requirements.txt` installs the LangChain, database, and tooling dependencies.
- `docker compose up -d` boots the pgvector database; run it before executing ingestion or chat flows.
- `PDF_PATH=/path/to/file python src/ingest.py` ingests a PDF once `ingest_pdf()` is implemented; prefer `.env` for persistent values.
- `python src/chat.py` starts the interactive assistant; expand `search_prompt()` to return the configured chain before calling this.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Use type hints on public functions.
- Keep functions single-purpose, raise explicit exceptions, and document non-obvious behavior with short docstrings.
- Before opening a PR, run a formatter (e.g., `python -m black src`) and lint with `python -m ruff check src` once we vendor those tools.

## Testing Guidelines
- Use `pytest` for unit and integration coverage; place tests under `tests/`, mirroring the `src/` structure (`tests/test_ingest.py`, etc.).
- Name files and test functions `test_*` and favor fixture-driven setups for database or vector store integration.
- Run `python -m pytest` locally and target meaningful assertions around ingestion output, prompt assembly, and chat orchestration.

## Commit & Pull Request Guidelines
- Adopt Conventional Commit prefixes (`feat:`, `fix:`, `chore:`, `docs:`) to keep history searchable.
- Keep commits scoped to a single concern and include relevant context (e.g., affected module or ticket).
- PRs should link to issues, describe behavior changes, list manual or automated test evidence, and note any required `.env` additions or migrations.

## Configuration & Secrets
- Store secrets in `.env`; at minimum define `PDF_PATH` and provider API keys (`OPENAI_API_KEY`, `GOOGLE_API_KEY`, etc.).
- Never commit `.env` or credentials. Update the contributor guide whenever new configuration values become mandatory.
