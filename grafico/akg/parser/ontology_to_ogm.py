"""
Ontology to OGM Converter
========================
Main entry point for converting OWL/RDF ontology files to Python OGM classes.

This module provides a single high-level entry point:

    convert_ontology_to_ogm(
        input_file: str,
        rdf_format: Optional[str] = None,
        output_file: Optional[str] = None,
        property_style: str = "explicit",
        print_process: bool = True
    )

Use it to load an ontology and dump out a fully self-contained .py file
defining all the ontological classes, properties, and instances.

Example:
    >> convert_ontology_to_ogm("my_ontology.ttl") # output file will default to my_ontology.py
"""

from pathlib import Path
from typing import Optional

from grafico.akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from grafico.akg.parser.load_ontology import load_ontology_graph
from grafico.akg.parser.metamodel_post_processor import post_process_metamodel
from grafico.akg.parser.parsing_helpers import extract_complete_ontology


def convert_ontology_to_ogm(
    input_file: str,
    rdf_format: Optional[str] = None,
    output_file: Optional[str] = None,
    property_style: str = "explicit",
    print_process: bool = True,
) -> None:
    """
    Convert an ontology file to OGM Python code.

    Args:
        input_file: Path to input ontology file
        output_file: Path to output Python file (defaults to input_file.py)
        rdf_format: RDF format (auto-detected if None)
        property_style: "explicit" (classes) or "compact" (factory methods)
            - "explicit" example:
                class MyObjectProperty(ObjectProperty):
                    rdfs_isDefinedBy = MyOntology
                    rdfs_label_clz = {'uses unit'}
            - "compact" example:
                MyObjectProperty = MyOntology.create_object_property('MyObjectProperty')
                MyObjectProperty.rdfs_label_clz = {'uses unit'}
        print_process: Whether to print the statements describing the execution of the pipeline
    """
    # Validate input
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    # Determine output file
    if output_file is None:
        output_file = str(input_path.with_suffix(".py"))

    # load input into in-memory RDFLib graph
    if print_process:
        print(f"Loading ontology from {input_file}...")
    graph = load_ontology_graph(input_file, rdf_format)
    if print_process:
        print(f"  Loaded {len(graph)} triples")

    # parse graph into metamodel classes
    if print_process:
        print("Parsing graph into metamodel classes...")
    metamodel = extract_complete_ontology(graph)
    if print_process:
        print(f"  Found {len(metamodel.ontologies)} ontologies")
        print(f"  Found {len(metamodel.classes)} classes")
        print(f"  Found {len(metamodel.properties)} properties")
        print(f"  Found {len(metamodel.instances)} instances")

    # post-process and clean metamodel for code gen
    if print_process:
        print("Post-processing metamodel for code generation...")
    ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(
        metamodel
    )
    if print_process:
        print("  Resolved inheritance hierarchies")
        print("  Cleaned redundant properties")
        print("  Sorted entities topologically")

    # generate python script
    if print_process:
        print(f"Generating Python code to {output_file}...")
    dump_to_py(
        metamodel,
        ordered_ontology_data,
        sorted_instances_and_classes,
        input_file,
        output_file,
        property_style,
    )
    if print_process:
        print("Conversion complete!")
