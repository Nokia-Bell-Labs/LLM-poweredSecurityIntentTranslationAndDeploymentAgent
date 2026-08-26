# Contributing to IBSS

Thank you for your interest in contributing.

## Development setup

1. Clone the repository and create a virtual environment.
2. Copy `.env.example` to `.env` and configure a local LLM provider.
3. Start backing services with Docker Compose when needed:

   ```bash
   docker compose up -d
   ```

4. Run the test suite:

   ```bash
   SKIP_DATASTORE_INIT=true pytest
   ```

## Pull requests

- Keep changes focused and include tests when behavior changes.
- Run `SKIP_DATASTORE_INIT=true pytest` before opening a PR.
- Do not commit secrets, `.env` files, virtual environments, or generated artifacts.
- Update documentation when you change user-facing behavior or configuration.

## Code style

Match the existing style in the files you edit. Prefer clear, minimal diffs over broad refactors.
