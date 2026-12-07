# Contributing to prompt-eval-harness

Contributions are welcome! Please follow these guidelines to keep the codebase clean and reliable.

## Development Setup

```bash
uv sync --python 3.12
```

## Code Quality & Tests

Before opening a pull request, ensure formatting, linting, and tests pass:

```bash
uv run ruff format .
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## Pull Request Checklist

- Add unit tests in `tests/` for new scorers, providers, CLI flags, or API endpoints.
- Keep functions focused, typed, and documented with concise docstrings.
- Ensure all HTML and XML outputs properly escape untrusted text.
- Update `README.md` or `CHANGELOG.md` when adding user-facing features.
