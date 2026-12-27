# Contributing

Bug reports and pull requests are welcome. For a larger change, please open an issue first, so we can agree on
the approach before you spend time on it.

**Never attach a real receipt that shows personal details.** Cover names, card digits and loyalty numbers, or
describe the problem in words.

## Setting up

Follow the [quick start](README.md#quick-start), then add the development tools:

```bash
python -m pip install -e ".[local,dev]"
```

## Before you open a pull request

CI runs these same checks on Linux and Windows:

```bash
ruff check .
ruff format .
mypy
pytest
```

The tests use fake models, so they need no GPU, downloads or network. Without the `local` extra, the tests for
the local backend are skipped.

- Add a test that fails without your change.
- If you change the prompt or the cropping, please also [compare models](docs/comparing-models.md) before and
  after, and include both results. Small wording changes can help one receipt and break another.
- Descriptions in `schema.py` are published in the API's documentation, so write them for the people calling it.

[docs/architecture.md](docs/architecture.md) explains how the code fits together.
