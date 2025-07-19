# AKG Parser Tests

This directory contains comprehensive test suites for the Ontology to OGM Mapper pipeline (akg.parser), 
split into unit tests and roundtrip end-to-end tests.

## Directory Structure
```
akg_parser_tests/
├── ontology_of_units_of_measure/           # OM related scripts   
├── unit_tests/                             # Individual unit tests
├── end_to_end_testing/                     # Roundtrip end-to-end tests
│   ├── test_round_trip_preservation.py
│   ├── ogm_scripts_for_testing/            # Testing OGM Python scripts
│   └── serialized_ontologies_for_testing/  # Testing ontology files
└── README.md
```

## Unit Tests
The `unit_tests/` folder contains unit tests for individual functions and components
in the `akg.parser` pipeline. The tests are split up based on the various scripts from the pipeline.

## End-to-End Tests

### Round-Trip Preservation Test
The `test_round_trip_preservation.py` script validates the parser's correctness 
by ensuring that pre-existing OGM scripts can be exported into a serialized format,
passes through the `akg.parser` pipeline and re-dumped into a Python script semantically equivalent to the original.

1. **Import -> Export:** Load an existing OGM Python module and export it to Turtle (.ttl) format using export_to_owl()
2. **Parse -> Regenerate:** Run the exported .ttl file through the parser pipeline to generate new Python code
3. **Re-export:** Import the regenerated Python module and export it again to .ttl format
4. **Graph Comparison:** Load both RDF graphs (from .ttl files) and verify they are isomorphic after normalization

The test normalizes graphs by:
- Removing timestamps (`dc:date` triples)
- Sorting `owl:unionOf` lists for deterministic comparison

This ensures that the parser preserves all semantic information through the conversion cycle.

### OGM Scripts for Testing
The `ogm_scripts_for_testing/` directory contains pre-existing Python/OGM scripts that serve as input for round-trip testing.

### Test Ontologies
The `serialized_ontologies_for_testing/` directory contains a diverse collection of ontology files for manual pipeline testing.
The `end_to_end_testing/parse_and_print.py` script can be used to view the contents of the post-processed metamodels before code generation to debug any issues with the dumping logic
in `akg.parser/dump_metamodel_to_ogm_classes.py`.

#### Test Ontology Sources
- **Manually Created Ontologies:** Hand-crafted test cases targeting specific OWL constructs and edge cases
- **GPT-Generated Ontologies:** Synthetic ontologies created using language models with prompts designed to test specific OWL features (e.g., complex restrictions, property characteristics, class expressions)
- **World Avatar Test Cases:** Files named `sample-tbox-template-input-{i}` (for i = 1 to 9) are sourced from *The World Avatar project.* Link to their GitHub folder containing these files: https://github.com/TheWorldAvatar/baselib/tree/main/src/test/resources/TBoxManagerTest

## Ontology of Units of Measure (OM)

During the development of `akg.parser`, special attention was given to the *Ontology of Units of Measure (OM)*,
both for its application in scientific domains and its usefulness as a stress test for various features of the pipeline due to its size and complexity.

- **Original Source**: The `om-2.0.rdf` file comes from the [official OM repository](https://github.com/HajoRijgersberg/OM).
- **Format Conversion**: Translated `om-2.0.rdf` (RDF/XML format) to `om-2.0.ttl` (Turtle format) for better readability.
- **Ontology Cleaning**: Several small changes to the ontology were required to make it "Pythonic" and representable in our OGM classes. These changes
are outlined in `om_changes.md` and the modified ontology script is `cleaned_om.ttl`. This script was run through the `akg.parser` pipeline to obtain
`cleaned_om.py`, a fully Pythonic representation of the modified OM ontology using our OGM classes.
  - The modifications to the ontology (mostly circular reference resolution) were very minimal and in our opinion do not affect the expressive power of `cleaned_om.py`.
  - However, `owl:allValuesFrom` constructs needed to be omitted in the final `cleaned_om.py` due to semantic inconsistencies stemming from their usage in the original `om-2.0.ttl`. The reason for this decision is outlined in `om_changes.md`.