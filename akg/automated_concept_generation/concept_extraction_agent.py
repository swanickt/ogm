import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Agent, BinaryContent

from akg.automated_concept_generation.llm_prompts import system_prompt
from akg.automated_concept_generation.ontology_schema import OntologySchema
from akg.automated_concept_generation.ontology_schema_to_parser_metamodels import ontology_schema_to_metamodel
from akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from akg.parser.metamodel_post_processor import post_process_metamodel

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
gpt_model = os.getenv("GPT_MODEL", "gpt-4o")  # default to gpt-4o if not set


pdf_path = Path('student_friendly_molecular_integrals_h5.pdf')


inputs = BinaryContent(data=pdf_path.read_bytes(), media_type='application/pdf')


agent = Agent(
    model='openai:gpt-4.1',
    output_type=OntologySchema,
    retries=2,
    system_prompt=system_prompt,
    model_settings={
        'temperature': 0.0
    }
)

if __name__ == '__main__':

    result = agent.run_sync(
        [
            "Read the PDF file and use your internal knowledge. Extract key domain classes, properties, and relationships relating to implementing all aspects of the Hartree-Fock algorithm. Output as OntologySchema JSON.",
            BinaryContent(data=pdf_path.read_bytes(), media_type='application/pdf')
        ]
    ).output

    print(isinstance(result, OntologySchema))
    print(json.dumps(result.model_dump(), indent=3))
    metamodel = ontology_schema_to_metamodel(result)
    ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(metamodel)
    dump_to_py(metamodel, ordered_ontology_data, sorted_instances_and_classes, "false_input.ttl", f"{result.name.lower()}.py")
