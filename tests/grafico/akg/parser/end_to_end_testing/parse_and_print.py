"""
Script to parse and pretty print the post-processed metamodel representation of
the ontologies in akg_parser_tests/end_to_end_testing/serialized_ontologies_for_testing for manual visual inspection.

- Use this script to load an ontology file, extract the Metamodel, and pretty print the result.
- Can then manually compare the resulting Metamodel instance to the ontology file or the final generated script,
  produced when passing the ontology through the grafico.akg.parser pipeline.
"""

from pathlib import Path

from rich.console import Console

import grafico.akg.parser.parsing_helpers as parsing_helpers
from grafico.akg.parser.load_ontology import load_ontology_graph
from grafico.akg.parser.metamodel_post_processor import post_process_metamodel


def parse_and_print(ontology_file: str):
    """
    Load the given TTL file, parse ontology, and pretty print the Metamodel for manual inspection.
    """
    graph = load_ontology_graph(ontology_file)
    model = parsing_helpers.extract_complete_ontology(graph)
    post_process_metamodel(model)
    console = Console(width=200)
    console.print(
        model
    )  # pretty-print with rich (note: lines longer than 200 characters will be split)
    console.print(model.ontologies)
    print(f"The post-processed metamodel contains {len(model.ontologies)} ontologies")
    print(f"The post-processed metamodel contains {len(model.classes)} classes")
    print(f"The post-processed metamodel contains {len(model.properties)} properties")
    print(f"The post-processed metamodel contains {len(model.instances)} instances")


if __name__ == "__main__":
    # Change this file name as desired
    file_name = "simple_test.ttl"
    THIS_DIR = Path(__file__).parent.resolve()
    path = THIS_DIR / "serialized_ontologies_for_testing/"
    parse_and_print(str(path / file_name))
