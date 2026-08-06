# Codex decisions

- The standalone distribution and Python namespace are both named `ogm`; the retained historical branches remain unchanged snapshots.
- `ogm.abstraction` owns its minimal Pydantic AI agent construction and does not depend on the original Grafico runtime, tool registry, or dependency container.
- Releases are tag-driven: a `vX.Y.Z` tag must match `project.version`, pass the full suite, and publish through the `pypi` GitHub environment using PyPI Trusted Publishing rather than a long-lived token.
