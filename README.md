# OGM

OGM is a Python library for building agent workflows and working with RDF knowledge graphs. It includes reusable nodes for Pydantic Graph, an object-graph mapper built on Pydantic and RDFLib, and a converter that turns OWL/RDF ontologies into Python models.

For the **OWL/RDF-to-Python converter**, start with the [parser README](ogm/akg/parser/README.md). It includes a worked example and [suggested starting points in the code](ogm/akg/parser/README.md#suggested-starting-points).

## What's included

- **Agent workflow nodes** (`ogm.abstraction`): base nodes, LLM-backed nodes, structured routing, shared workflow state, and hooks for building and saving the final result. See [graph.py](ogm/abstraction/graph.py), [schema.py](ogm/abstraction/schema.py), and [graph_end.py](ogm/abstraction/graph_end.py).
- **RDF object mapper** (`ogm.akg.ogm`): define ontologies, properties, and model classes in Python, export them to RDF, and push or pull instances through a query client. The implementation is in [core.py](ogm/akg/ogm/core.py), with local RDFLib and remote SPARQL clients in [query.py](ogm/akg/query.py).
- **Ontology converter** (`ogm.akg.parser`): load an OWL/RDF file, build an intermediate representation, resolve definition dependencies, and generate a Python module. See the [converter documentation](ogm/akg/parser/README.md).

## Getting started

OGM requires **Python 3.12**. With `uv` installed:

```bash
git clone https://github.com/swanickt/ogm.git
cd ogm
uv sync --frozen
```

### Work with a local RDF graph

Save this as `example.py` and run it with `uv run --frozen python example.py`:

```python
from ogm.akg.ogm import BaseOntology, GraphBaseModel
from ogm.akg.query import RdflibClient


class People(BaseOntology):
    base_url = "https://example.org/"
    namespace = "people"


has_name = People.create_datatype_property("hasName")


@People.irirefs(name=has_name)
class Person(GraphBaseModel):
    name: str


client = RdflibClient()
person = Person(name="Ada")
person.push_to_kg(client)

# Clear the in-memory lookup so the next call loads a fresh object from the graph.
Person.clear_object_lookup()
loaded = Person.pull_from_kg(person.instance_iri, client)[0]
print(loaded.name)  # Ada
```

The `irirefs` decorator maps a model field to an RDF property. Each instance gets an `instance_iri`, and `RdflibClient` stores the triples in a local RDFLib graph. To connect to a SPARQL endpoint, use `SparqlClient` from `ogm.akg.query`.

### Generate models from an ontology

```python
from ogm.akg.parser.ontology_to_ogm import convert_ontology_to_ogm

convert_ontology_to_ogm("ontology.ttl", output_file="models.py")
```

The [parser quick start](ogm/akg/parser/README.md#quick-start) provides a complete input ontology and shows the generated model.

For an example of how conversion is validated, see the [round-trip preservation test](tests/ogm/akg/parser/end_to_end_testing/test_round_trip_preservation.py). It exports a Python model to RDF, regenerates the model from that graph, and verifies that the original and regenerated models produce isomorphic RDF graphs after normalization.

## Development

```bash
uv sync --frozen --group test
uv run --frozen pytest -q
```

To run just the parser tests:

```bash
uv run --frozen pytest -q tests/ogm/akg/parser
```

CI runs the full test suite and builds the package on pull requests and pushes to `main`. See [ci.yml](.github/workflows/ci.yml) for the commands used there.

## Releases

Releases are published to PyPI through GitHub Trusted Publishing. Update the version in `pyproject.toml`, commit it, then push a matching tag such as `v0.0.1`; GitHub Actions verifies the tag, runs the complete test suite, builds the distributions, and publishes them without a long-lived PyPI token.
