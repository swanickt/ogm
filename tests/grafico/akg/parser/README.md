# AKG Parser Tests

A comprehensive test suite for the Ontology to OGM Mapper pipeline (`grafico.akg.parser`),
split into unit tests and end-to-end roundtrip validation.

## Directory Structure
```
akg_parser_tests/
├── unit_tests/                             # Individual unit tests
├── end_to_end_testing/                     # Roundtrip and end-to-end tests
│   ├── ontology_of_units_of_measure/       # OM related scripts
│   ├── ogm_scripts_for_testing/            # Testing OGM Python scripts
│   ├── serialized_ontologies_for_testing/  # Test ontology files
│   ├── complex_datatype_parsing/           # Example parsing for datatypes
│   ├── test_round_trip_preservation.py
│   └── parse_and_print.py
└── README.md
```

---

## Unit Tests
The `unit_tests/` folder contains unit tests for individual functions and components
in the `grafico.akg.parser` pipeline. Each unit test file corresponds to a module in the `grafico.akg.parser` package.

---

## End-to-End Tests

### Round-Trip Preservation Test
The `test_round_trip_preservation.py` script validates the parser's semantic preservation through a complete conversion cycle:

**Test Process:**
1. **Import -> Export:** Load an existing OGM Python module and export it to Turtle (.ttl) format using `export_to_owl()`
2. **Parse -> Regenerate:** Run the exported .ttl file through the parser pipeline to generate new Python code
3. **Re-export:** Import the regenerated Python module and export it again to .ttl format
4. **Graph Comparison:** Load both RDF graphs (from .ttl files) and verify they are isomorphic after normalization

The test **normalizes graphs** by:
- Removing timestamps (`dc:date` triples)
- Sorting `owl:unionOf` lists for deterministic comparison

### Debug Utility
`parse_and_print.py` is a utility script for debugging that:
- Loads an ontology file and runs it through parsing and post-processing
- Prints the contents of the metamodel before code generation
- Helps identify issues in the parsing/post-processing stages or the code generation script

### OGM Scripts for Testing
The `ogm_scripts_for_testing/` directory contains pre-existing Python/OGM scripts used as input for round-trip testing through `test_round_trip_preservation.py`.

### Serialized Ontologies for Testing
The `serialized_ontologies_for_testing/` directory contains a diverse collection of ontology files for manual pipeline testing.

**Test Ontology Sources**

- **Manually Created Ontologies:** Hand-crafted test cases targeting specific OWL constructs and edge cases (e.g., cardinality restrictions, property hierarchies, complex class expressions, etc.)
- **GPT-Generated Ontologies:** Synthetic ontologies created using language models with carefully designed prompts to test specific OWL features (e.g., datatype restrictions and facets, class expressions and intersections, etc.)
- **World Avatar Test Cases:** Files named `sample-tbox-template-input-{i}.ttl` (for i = 1 to 9) are sourced from [The World Avatar project](https://github.com/TheWorldAvatar/baselib/tree/main/src/test/resources/TBoxManagerTest)

### Complex Datatype Parsing
The `complex_datatype_parsing/` directory contains:
- The `datatypes_test.ttl` ontology showcasing every common `XSD datatype`, the most common datatype restrictions, and named custom datatypes (including enumerations and unions of existing types).
- The `datatypes_test.py` Python module, obtained from running `datatypes_test.ttl` through the `grafico.akg.parser` pipeline.

This end-to-end conversion demonstrates the pipeline's ability to handle both standard and highly customized datatypes.

### Ontology of Units of Measure (OM)

During the development of `grafico.akg.parser`, special attention was given to the *Ontology of Units of Measure (OM)*,
both for its application in scientific domains and its usefulness as a stress test for various features of the pipeline due to its size and complexity.

All relevant files can be found in the `end_to_end_testing/ontology_of_units_of_measure/` directory.

- **Original Source**: The [om-2.0.rdf](https://github.com/HajoRijgersberg/OM/blob/0ae80866e9bc3e1d430cdeec82af8d7b019b8793/om-2.0.rdf) file comes from the [official OM repository](https://github.com/HajoRijgersberg/OM).
- **Format Conversion**: We converted `om-2.0.rdf` (RDF/XML format) to `om-2.0.ttl` (Turtle format) using RDFLib for improved readability and easier manual inspection.
- **Ontology Cleaning**: Created `cleaned_om.ttl` with minimal modifications to resolve certain issues that prevent representation in Python/OGM. These changes are explicitly outlined in `om_changes.md` and the modified ontology script is `cleaned_om.ttl`.
- **Code Generation**: The `cleaned_om.ttl` was processed through the `grafico.akg.parser` pipeline to generate `cleaned_om.py`, a complete Pythonic/OGM representation of the OM ontology.

The successful conversion of OM to OGM Python code demonstrates the parser's capability to handle production-scale ontologies.
