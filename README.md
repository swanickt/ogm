# OGM

OGM provides reusable graph-node abstractions for agentic workflows and an RDF object-graph mapper built on Pydantic and RDFLib.

## Development

```bash
uv sync --group test
uv run pytest
```

The Python API is available under `ogm.abstraction` and `ogm.akg`.

## Releases

Releases are published to PyPI through GitHub Trusted Publishing. Update the version in `pyproject.toml`, commit it, then push a matching tag such as `v0.0.1`; GitHub Actions verifies the tag, runs the complete test suite, builds the distributions, and publishes them without a long-lived PyPI token.
