# Repository Guidelines

## Project Structure & Module Organization

This is a small Python 3.10+ package using a `src/` layout. Runtime code lives in `src/codex_api/`: `cli.py` handles command-line parsing, `server.py` exposes the OpenAI-compatible HTTP API, `translate.py` maps Chat Completions and Responses payloads, and `auth.py`, `models.py`, `security.py`, `upstream.py`, and `config.py` hold supporting concerns. Tests live in `tests/` and mirror those areas with files such as `test_translate.py`, `test_auth.py`, `test_security.py`, and `test_server.py`. Project metadata and pytest configuration are in `pyproject.toml`.

## Build, Test, and Development Commands

Create a local environment and install development dependencies:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

Run all offline unit tests:

```bash
pytest
```

Start the local API server after `codex login` has created `~/.codex/auth.json`:

```bash
codex-api
codex-api --host 0.0.0.0 --allow-cidr 192.168.1.0/24 --api-key local-key
```

Use `codex-api --help` to verify CLI options after changing argument parsing.

## Coding Style & Naming Conventions

Use idiomatic Python with 4-space indentation, type hints where they clarify interfaces, and short functions with explicit error handling. Keep module names lowercase with underscores, functions and variables in `snake_case`, and constants in `UPPER_SNAKE_CASE`. Preserve the dependency-light design: prefer the standard library and existing `httpx` usage over adding new runtime packages. There is no configured formatter or linter, so keep edits consistent with the surrounding code.

## Testing Guidelines

Tests use `pytest` and should remain offline by default. Add new tests under `tests/test_*.py`, with function names beginning `test_`. Cover request/response translation, auth refresh behavior, security checks, and server edge cases when changing those modules. End-to-end checks that need a real `auth.json` or network access should be documented separately and not required for the default `pytest` run.

## Commit & Pull Request Guidelines

This checkout has no existing commit history to infer a convention from. Use concise, imperative commit subjects such as `Add CIDR host validation` or `Fix streaming usage aggregation`. Pull requests should describe the behavior change, list tests run, call out any security implications, and include sample requests or responses when API compatibility changes.

## Security & Configuration Tips

Treat `~/.codex/auth.json` as password-equivalent. Do not commit tokens, captured authorization headers, or real account identifiers. When binding outside loopback, require both `--allow-cidr` and `--api-key`; the proxy is otherwise able to forward requests using the local account credentials. Browser CORS should stay disabled unless trusted origins are explicitly configured with `--allow-origin` and a strong API key.
