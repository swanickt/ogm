# OWL/RDF-to-Python Converter

The converter in `ogm.akg.parser` reads OWL/RDF ontologies and knowledge graphs and writes Python modules using OGM's Pydantic models.

The generated classes use [OGM's RDF object mapper](../ogm/core.py). See the [main README](../../../README.md) for an overview of the library.

---

## Table of Contents

- [Overview](#overview)
- [Suggested Starting Points](#suggested-starting-points)
- [Limitations & Assumptions](#limitations--assumptions)
- [Setup](#setup)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Tests](#tests)
- [OWL to Python Mapping Samples](#owl-to-python-mapping-samples)
- [Supported Features](#supported-features)
- [Unsupported Features](#unsupported-features-all-documented-in-docstrings)
- [Examples](#examples)

---

## Overview

This tool ingests OWL/RDF files (e.g. Turtle, RDF/XML, JSON-LD) and emits Python modules that:

- Define **type-safe** Python classes for every ontology concept.
- Leverage Pydantic for **automated input validation**.
- Allow round-trip **synchronization with RDF triple stores**.
- Preserve labels, comments, annotations, and other custom metadata in docstrings.
- Enable AI-agent workflows via structured Pydantic models (e.g. reduce hallucinations, validate outputs).

---

## Suggested Starting Points

Start with the conversion function, then follow the intermediate models through post-processing and code generation:

| File | What to look at |
|------|-----------------|
| [ontology_to_ogm.py](ontology_to_ogm.py) | `convert_ontology_to_ogm` connects the loading, parsing, post-processing, and generation stages. |
| [metamodels.py](metamodels.py) | Pydantic models represent ontology classes, properties, restrictions, instances, and metadata. |
| [metamodel_post_processor.py](metamodel_post_processor.py) | Dependency analysis, cycle diagnostics, cleanup, and ordering of class and instance definitions. |
| [dump_metamodel_to_ogm_classes.py](dump_metamodel_to_ogm_classes.py) | The intermediate representation becomes Python class definitions, field annotations, and instance declarations. |
| [test_round_trip_preservation.py](../../../tests/ogm/akg/parser/end_to_end_testing/test_round_trip_preservation.py) | The end-to-end test exercises export, conversion, and re-export. |

For the RDF extraction logic, see [parsing_helpers.py](parsing_helpers.py). The [parser test guide](../../../tests/ogm/akg/parser/README.md) describes the test layout and example ontologies.

---

## Limitations & Assumptions

- **Structural Validity**: We only perform simple structural checks to the input ontologies (e.g., inheritance cycles, missing IRIs). Mal-formed inputs may lead to omissions of key features in the final Python script.
- **Feature subset**: Only OWL constructs representable in [OGM's RDF object mapper](../ogm/core.py) are guaranteed to be fully parsed. Complex or incompatible features are flattened or documented.
- **Semantic well-formedness**: Input ontologies should be logically consistent. Contradictory property restrictions, illegal instance inputs, etc. may yield valid Python that violates intended semantics.
- **Imports**: `owl:imports` statements are parsed and documented in ontology class docstrings but not fetched or merged.

For full OWL spec details, see the [W3C OWL 2 Web Ontology Language Document](https://www.w3.org/TR/owl-ref/).

---

## Setup

The package requires **Python 3.12**. With `uv` installed, clone the repository and install OGM with its test dependencies:

```bash
git clone https://github.com/swanickt/ogm.git
cd ogm
uv sync --frozen --group test
```

Run the examples and test commands below from the repository root.

### Input Requirements and Optimization
Some implicit deduction logic is implemented throughout the pipeline for circumventing missing definitions.
However, for best performance, we recommend inputting ontologies which satisfy these constraints:

- **Well-formed RDF/OWL**: Input files must be syntactically valid RDF (not circumventable)
- **Explicit type declaration**: Ontologies should have explicit type declarations
- **Unique IRIs**: All entities should have unique identifiers
- **Resolvable references**: All referenced classes/properties should be defined explicitly (e.g. not solely used in instance declarations)

---

## Quick Start

Save this small ontology as `people.ttl`:

```turtle
@prefix : <https://example.org/people/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<https://example.org/people> a owl:Ontology .

:Person a owl:Class ;
    rdfs:isDefinedBy <https://example.org/people> .

:hasName a owl:DatatypeProperty, owl:FunctionalProperty ;
    rdfs:isDefinedBy <https://example.org/people> ;
    rdfs:domain :Person ;
    rdfs:range xsd:string .
```

Start Python with `uv run --frozen python`, then convert the file and use the generated model:

```python
from ogm.akg.parser.ontology_to_ogm import convert_ontology_to_ogm

convert_ontology_to_ogm("people.ttl", output_file="people.py")

from people import Person

person = Person(hasName="Ada")
print(person.hasName)  # Ada
```

The generated `people.py` contains the ontology and property definitions, along with this model:

```python
@people.irirefs(hasName=hasName)
class Person(GraphBaseModel):
    hasName: Optional[str] = None
```

### Conversion options

For an existing ontology, you can choose the output path, RDF format, and property style:

```python
convert_ontology_to_ogm(
    input_file="my_ontology.owl",
    output_file="generated_models.py",  # Defaults to the input path with a .py suffix
    rdf_format="xml",                   # Read RDF/XML explicitly
    property_style="compact",           # The default is "explicit"
    print_process=True,
)
```
The `convert_ontology_to_ogm` function contains the following parameters:

| **Parameter**        | **Description**                                                                                                   |
|----------------------|-------------------------------------------------------------------------------------------------------------------|
| `input_file`         | Path to your ontology file (Turtle, RDF/XML, N-Triples, JSON-LD)                                                  |
| `output_file`        | Destination Python module (defaults to `input_file.py`)                                                           |
| `rdf_format`         | File format for the input ontology `"ttl"`, `"xml"`, `"nt"`, or `"json-ld"`. Auto-detection attempted if omitted  |
| `property_style`     | `"explicit"` (individual classes) or `"compact"` (factory methods) for property definitions in code gen           |
| `print_process`      | Whether to print the statements describing the execution of the pipeline                                                                   |

`property_style` options:
- **"explicit":**
```python
class MyObjectProperty(ObjectProperty):
    rdfs_isDefinedBy = MyOntology
    rdfs_label_clz = {'uses unit'}
```
- **"compact":**
```python
MyObjectProperty = MyOntology.create_object_property('MyObjectProperty')
MyObjectProperty.rdfs_label_clz = {'uses unit'}
```

---

## Architecture

The pipeline consists of four main stages:

### 1. Loading (`load_ontology.py`)
- Loads OWL/RDF files into an RDFLib graph.
- Auto-detects file format by extension.
- Supports multiple formats: Turtle (.ttl), RDF/XML (.rdf, .owl), N-Triples (.nt), JSON-LD (.jsonld).

### 2. Parsing (`parsing_helpers.py`)
Walk the graph to build the in-memory Pydantic models defined in [metamodels.py](metamodels.py).

- Extracts ontology components into structured metamodel classes.
- Handles complex OWL expressions and property restrictions.
- Flattens blank node expressions into relevant metamodel class definitions and restrictions.
- Flattens collections and nested expressions (e.g. Unions for property domains) into native Python collection types.

### 3. Post-Processing (`metamodel_post_processor.py`)
- Cleans and removes redundant properties and restrictions.
- Resolves inheritance hierarchies.
- Detects and reports circular dependencies.
- Topologically sorts entities (classes and instances) based on their reference dependencies for valid code generation.

### 4. Code Generation (`dump_metamodel_to_ogm_classes.py`)
- Generates executable Python code from the data stored in the metamodels.
- Maps OWL constructs to OGM/Pydantic patterns.
- Preserves metadata currently unsupported by the OGM in docstrings.
- Dynamically determines necessary imports and high-level script docstring.

---

## Tests

After installing the test dependencies, run the parser suite from the repository root:

```bash
uv run --frozen pytest -q tests/ogm/akg/parser
```

See the [main README](../../../README.md#development) for the full test command and CI configuration.

---

## OWL to Python Mapping Samples
In this section we outline some of the most common examples of mappings from OWL constructs to OGM/Python code. The list is not an exhaustive outline of the pipeline's capabilities.

### Classes
| **OWL Construct**    | **Python/OGM Representation**                  | **Example**                                                         |
|----------------------|------------------------------------------------|---------------------------------------------------------------------|
| `owl:Class`          | Python class inheriting from `GraphBaseModel`  | `class Person(GraphBaseModel):`                                     |
| `rdfs:subClassOf`    | Python class inheritance                       | `class Employee(Person):`                                           |
| Class IRI            | Auto-generated `rdf_type` (not manually set)   | `rdf_type = "http://example.org/Employee"` #Automatically set by OGM |
| `rdfs:label`         | Class variable `rdfs_label_clz` (set)          | `rdfs_label_clz = {"Person", "Human"}`                              |
| `rdfs:comment`       | Class variable `rdfs_comment_clz` (set)        | `rdfs_comment_clz = {"Represents a person"}`                        |
| `rdfs:isDefinedBy`   | Links class to ontology                        | `rdfs_isDefinedBy = MyOntology` or `@MyOntology.irirefs`            |

### Properties
| **OWL Construct**                                                              | **Python/OGM Representation**                                 | **Example**                                    |
|--------------------------------------------------------------------------------|---------------------------------------------------------------|------------------------------------------------|
| `owl:ObjectProperty`                                                           | Class inheriting from `ObjectProperty` + field annotations    | `class hasChild(ObjectProperty):`              |
| `owl:DatatypeProperty`                                                         | Class inheriting from `DatatypeProperty` + field annotations  | `class hasAge(DatatypeProperty):`              |
| `owl:FunctionalProperty` (or implicitly inferred from cardinality restrictions) | Single-valued field (no list)                                 | `age: int`                  |
| Non-functional property                                                        | list field                                                    | `children: list[Person] = []`         |
| `rdfs:domain`                                                                  | Property appears as field in domain class                     | Field added to `Person` class                  |
| `rdfs:range`                                                                   | Field type annotation                                         | `hasAge: int`, `hasChild: Person`              |
| Property IRI                                                                   | Stored in `predicate_iri` class variable                      | `predicate_iri = "http://example.org/hasAge"`  |
| Linking defined properties to class fields                                     | Linked via `@irirefs` decorator                               | `@MyOntology.irirefs(hasAge=hasAge)`           |

### Cardinality Restrictions
| **OWL Construct**                                                                         | **Python/OGM Representation**                                  | **Example**                                                  |
|-------------------------------------------------------------------------------------------|----------------------------------------------------------------|--------------------------------------------------------------|
| `owl:minCardinality`                                                                      | `Annotated` with `Field(min_length=n)`                         | `Annotated[list[Person], Field(min_length=1)]`               |
| `owl:maxCardinality`                                                                      | `Annotated` with `Field(max_length=n)`                         | `Annotated[list[Person], Field(max_length=5)]`               |
| `owl:cardinality`                                                                         | Both min and max length                                        | `Annotated[list[Person], Field(min_length=2, max_length=2)]` |
| `owl:minQualifiedCardinality`, `owl:maxQualifiedCardinality`, `owl:qualifiedCardinality`  | Same as above with type constraint                             | Applied to `owl:onClass` value                               |
| Required property (min ≥ 1)                                                               | Non-optional field                                             | `name: str` (no `Optional`)                                  |

### Datatype Restrictions
| **OWL Construct**                           | **Python/OGM Representation**             | **Example**                                        |
|---------------------------------------------|-------------------------------------------|----------------------------------------------------|
| `xsd:minInclusive`                          | `Field(ge=value)`                         | `age: Annotated[int, Field(ge=0)]`                 |
| `xsd:maxInclusive`                          | `Field(le=value)`                         | `age: Annotated[int, Field(le=150)]`               |
| `xsd:minExclusive`                          | `Field(gt=value)`                         | `temperature: Annotated[float, Field(gt=-273.15)]` |
| `xsd:maxExclusive`                          | `Field(lt=value)`                         | `probability: Annotated[float, Field(lt=1.0)]`     |
| `xsd:minLength`                             | `Field(min_length=n)`                     | `name: Annotated[str, Field(min_length=1)]`        |
| `xsd:maxLength`                             | `Field(max_length=n)`                     | `code: Annotated[str, Field(max_length=10)]`       |
| `xsd:pattern`                               | `Field(pattern="regex")`                  | `email: Annotated[str, Field(pattern=r".*@.*")]`   |

### Value Restrictions
| **OWL Construct**                | **Python/OGM Representation**               | **Example**                                          |
|----------------------------------|---------------------------------------------|------------------------------------------------------|
| `owl:hasValue`                   | Default value                               | `status: str = "active"`                             |
| Multiple `owl:hasValue` (lists)  | List with default values                    | `colors: list[str] = ["red", "blue"]`                |
| `owl:oneOf` (datatypes)          | `Literal` type                              | `size: Literal["S", "M", "L"]`                       |
| `owl:someValuesFrom`             | Type constraint (documented)                | Preserved in docstring only                          |
| `owl:allValuesFrom`              | Overrides property range                    | `hasParent: list[Adult] = []`                        |

### Datatypes
| **XSD/RDF Datatype**                          | **Python Type**           | **Notes**                  |
|-----------------------------------------------|---------------------------|----------------------------|
| `xsd:string`                                  | `str`                     | Default for unknown types  |
| `xsd:integer`, `xsd:nonNegativeInteger`, etc. | `int`                     | (All integer variants)     |
| `xsd:float`, `xsd:double`                     | `float`                   |                            |
| `xsd:boolean`                                 | `bool`                    |                            |
| `xsd:decimal`                                 | `float`                   | Precision loss possible    |
| `xsd:date`, `xsd:dateTime`, `xsd:time`        | `str`                     | ISO format strings         |
| Union types                                   | `Union[...]`              | Example: `Union[str, int]` |

### Instances (Individuals)
| **OWL Construct**        | **Python/OGM Representation**               | **Example**                                          |
|--------------------------|---------------------------------------------|------------------------------------------------------|
| `rdf:type`               | Class used for instantiation                | `john = Employee(...)`                               |
| Property assertions      | Constructor arguments                       | `Person(hasAge=30, hasChild=[jane])`                 |

---

## Supported Features
### Class Hierarchy
- Simple and multiple inheritance
- Deep inheritance chains
- Property inheritance

### Properties
- Object and datatype properties
- Functional properties
- Property hierarchies (`rdfs:subPropertyOf`)
- Property domains and ranges (including simple unions)
- Parent class property annotation override

### Cardinality
- Min, max, and exact cardinality
- Qualified cardinality restrictions
- Implicit Functional property inference

### Datatypes
- All common XSD datatypes
- Datatype restrictions (facets)
- Literal enumerations
- Union types for ranges and domains
- Custom, named datatypes

### Metadata
- Labels, comments, and version info
- Custom annotation properties
- Dublin Core metadata
- Ontology-level metadata

### Individuals
- Typed instances with property values
- Instance-to-instance relationships and references

### Property Characteristics
- `TransitiveProperty` - Supported with special base class
- `FunctionalProperty` - Fully supported
- `InverseFunctionalProperty` - Documented only
- `SymmetricProperty` - Documented only
- `AsymmetricProperty` - Documented only
- `ReflexiveProperty` - Documented only
- `IrreflexiveProperty` - Documented only

### Class Expressions
- Simple intersections (converted to multiple inheritance)
- Named class unions (for domains/ranges)
- Other complex expressions preserved in docstrings

### Restrictions
- Property restrictions on classes
- `hasValue` restrictions (mapped as default values for Pydantic fields)
- `allValuesFrom` restrictions override property range
- `someValuesFrom` (documented in docstring only)

---

## Unsupported Features (all documented in docstrings)
### Advanced OWL Constructs
- Property chains
- Equivalent classes (beyond simple cases)
- Disjoint classes
- Class complements
- Complex intersections/unions

### Advanced Property Features
- Inverse properties
- Property keys
- Negative property assertions
- Property chain axioms

### Ontology Management
- `owl:imports` (parsed but not dereferenced)

---

## Examples

### Simple Ontology Input (Turtle/ttl):
```
@prefix : <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

:MyOntology a owl:Ontology ;
    rdfs:label "My Ontology" .

:Person a owl:Class ;
    rdfs:label "Person" ;
    rdfs:comment "Represents a human being" ;
    rdfs:isDefinedBy <http://example.org/MyOntology> .

:hasAge a owl:DatatypeProperty ;
    rdfs:isDefinedBy <http://example.org/MyOntology> ;
    rdfs:domain :Person ;
    rdfs:range xsd:integer ;
    rdfs:label "has age" .

:hasChild a owl:ObjectProperty ;
    rdfs:isDefinedBy <http://example.org/MyOntology> ;
    rdfs:domain :Person ;
    rdfs:range :Person ;
    rdfs:label "has child" .

:Employee a owl:Class ;
    rdfs:isDefinedBy <http://example.org/MyOntology> ;
    rdfs:subClassOf :Person ;
    rdfs:subClassOf [
        a owl:Restriction ;
        owl:onProperty :hasAge ;
        owl:minCardinality 18
    ] .
```
### Output (Python):
```python
"""
Auto-generated Pydantic/OGM models from OWL ontologies or RDF Knowledge Graph
Generated from input file: simple_test.ttl
Generated (UTC): 2025-07-19T14:58:54.639570+00:00

Ontologies:
  - MyOntology: http://example.org/MyOntology
"""

from __future__ import annotations

from typing import Annotated
from pydantic import Field
from ogm.akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel, ObjectProperty


# ==========================================================================================
#                                       ONTOLOGIES
# ==========================================================================================

class MyOntology(BaseOntology):
    """
    Label(s): My Ontology
    """
    base_url = "http://example.org/"
    namespace = "MyOntology"


# ==========================================================================================
#                                OBJECT PROPERTIES
# ==========================================================================================

class hasChild(ObjectProperty):
    rdfs_isDefinedBy = MyOntology
    rdfs_label_clz = {'has child'}


# ==========================================================================================
#                               DATATYPE PROPERTIES
# ==========================================================================================

class hasAge(DatatypeProperty):
    rdfs_isDefinedBy = MyOntology
    rdfs_label_clz = {'has age'}


# ==========================================================================================
#                                  CLASSES AND INSTANCES
# ==========================================================================================

@MyOntology.irirefs(
    hasChild=hasChild,
    hasAge=hasAge,
)
class Person(GraphBaseModel):
    rdfs_label_clz = {'Person'}
    rdfs_comment_clz = {'Represents a human being'}
    hasChild: list[Person] = []
    hasAge: list[int] = []

@MyOntology.irirefs(hasAge=hasAge)
class Employee(Person):
    hasAge: Annotated[list[int], Field(min_length=18)]
```
### Complex Restrictions Input:
```
:hasColor a owl:DatatypeProperty ;
    rdfs:isDefinedBy <http://example.org/MyOntology> .

:hasPrice a owl:DatatypeProperty ;
    a owl:FunctionalProperty ;
    rdfs:isDefinedBy <http://example.org/MyOntology> .

:Product a owl:Class ;
    rdfs:isDefinedBy <http://example.org/MyOntology> ;
    rdfs:subClassOf [
        a owl:Restriction ;
        owl:onProperty :hasColor ;
        owl:hasValue "red"
    ], [
        a owl:Restriction ;
        owl:onProperty :hasColor ;
        owl:hasValue "blue"
    ], [
        a owl:Restriction ;
        owl:onProperty :hasPrice ;
        owl:allValuesFrom [
            a rdfs:Datatype ;
            owl:onDatatype xsd:decimal ;
            owl:withRestrictions (
                [ xsd:minInclusive 0 ]
                [ xsd:maxInclusive 1000 ]
            )
        ]
    ] .
```
### Output (Python):
```python
@MyOntology.irirefs(
    hasColor=hasColor,
    hasPrice=hasPrice,
)
class Product(GraphBaseModel):
    hasColor: list[str] = ['red', 'blue']
    hasPrice: Optional[float] = Field(default=None, ge=0, le=1000)
```
