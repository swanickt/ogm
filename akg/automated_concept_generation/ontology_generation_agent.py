import keyword
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union
import re
import logfire
import time

import pandas as pd
import json

from PyPDF2 import PdfMerger
from dotenv import load_dotenv
from mistralai.extra.run.result import RunResult
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.messages import ModelResponse, ToolCallPart

from akg.automated_concept_generation.llm_prompts import system_prompt_for_ontology_schema
from akg.automated_concept_generation.ontology_generation_agent_utils import \
    _path_rel_to_akg, collect_user_requirements, pretty_print_ontology_schema, \
    user_message_builder
from akg.automated_concept_generation.ontology_schema import ClassDefinition, \
    DatatypePropertyDefinition, ObjectPropertyDefinition, OntologySchema
from akg.automated_concept_generation.ontology_schema_to_parser_metamodels import \
    ontology_schema_to_metamodel
from akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from akg.parser.metamodel_post_processor import post_process_metamodel

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
gpt_model = os.getenv("GPT_MODEL", "gpt-4.1")  # default to gpt-4.1 if not set
logfire_token = os.getenv("LOGFIRE_WRITE_TOKEN")

def review_loop(schema: OntologySchema, agent: Agent, result: AgentRunResult, tmpdir: Path) -> OntologySchema:
    # All review files in tmpdir
    review_path = tmpdir / "current_ontology_schema"
    pretty_path = tmpdir / "pretty_printed_ontology_schema"
    script_path = tmpdir / "ogm_script_preview"

    def _write_schema(sch, iteration: int):

        # Delete the old files
        Path(f"{review_path}_{iteration - 1}.json").unlink(missing_ok=True)
        Path(f"{pretty_path}_{iteration - 1}.txt").unlink(missing_ok=True)
        Path(f"{script_path}_{iteration - 1}.py").unlink(missing_ok=True)

        with open(f"{review_path}_{iteration}.json", "w", encoding="utf-8") as f:
            f.write(sch.model_dump_json(indent=3))
        pretty_print_ontology_schema(sch, str(f"{pretty_path}_{iteration}.txt"))

        iteration_metamodel = ontology_schema_to_metamodel(sch)
        ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(iteration_metamodel)
        dump_to_py(iteration_metamodel, ordered_ontology_data, sorted_instances_and_classes, "mock_input.ttl", f"{script_path}_{iteration}.py", fresh_llm_generation=True)

        return f"{review_path}_{iteration}.json", f"{pretty_path}_{iteration}.txt", f"{script_path}_{iteration}.py"

    iteration = 1
    max_iterations = 5  # Prevent infinite loops

    message_history = result.all_messages()

    while iteration <= max_iterations:

        review_file, pretty_file, script_file = _write_schema(schema, iteration)
        print(f"\n>>> The generated ontology schema (JSON) has been written to: {_path_rel_to_akg(review_file)}")
        print(f">>> The pretty-printed version of the ontology schema has been written to: {_path_rel_to_akg(pretty_file)}")
        print(f">>> The preview of the OGM Python script has been written to: {_path_rel_to_akg(script_file)}")
        print(">>> Please open and inspect any of these files.")

        print(f"\n{'=' * 60}")
        if iteration == max_iterations:
            print(f"REVIEW ITERATION {iteration} (last allowed review session!)")
        else:
            print(f"REVIEW ITERATION {iteration}")
        print(f"{'=' * 60}")

        action = ""
        while True:
            print("\nChoose an action:")
            print("  [n] Provide natural language instructions to refine the schema with the agent")
            print("  [e] Edit the JSON file manually and reload")
            print("  [a] Accept and continue")
            inputted_action = input("\nYour choice: ").strip().lower()
            if inputted_action == "a" or inputted_action == "e" or inputted_action == "n":
                action = inputted_action
                break
            else:
                print("\n====== Invalid Action Input. Try again. ======")

        if action == "a":
            print("\n====== Schema accepted. ======")
            return schema

        elif action == "e":
            while True:
                input(f"\n>>> Edit and save '{_path_rel_to_akg(review_file)}', then press Enter to reload and validate... ")

                try:
                    with open(review_file, "r", encoding="utf-8") as f:
                        schema_json = json.load(f)

                    # Re-validate
                    from akg.automated_concept_generation.ontology_schema import OntologySchema
                    schema = OntologySchema.model_validate(schema_json)

                    print("\n====== Successfully reloaded and validated the edited schema! ======")

                    # update message history to make the agent think it returned this modified version
                    # Find the last agent message and update its content
                    updated = False
                    for i in range(len(message_history) - 1, -1, -1):  # Go backwards
                        if updated:
                            break
                        if isinstance(message_history[i], ModelResponse):
                            new_parts = message_history[i].parts
                            for part in new_parts:
                                if isinstance(part, ToolCallPart) and part.tool_name == 'final_result':
                                    part.args = repr(schema)
                                    updated = True
                                    message_history[i].parts = new_parts
                                    break
                    break

                except Exception as exc:
                    print(f"\n>>> Please try again. Error loading or validating: {exc}")

        elif action == "n":
            feedback = ""
            while feedback == "":
                feedback = input("\n>>> Describe the changes you want (natural language):\n> ")
                if feedback == "":
                    print("\n====== No feedback provided. Try again. ======")

            refinement_prompt = "Modify your most recently returned version of the OntologySchema according to the following feedback and return the complete updated schema. IMPORTANT: Do not make changes which are not explicitly requested.\n\n"
            refinement_prompt += f"FEEDBACK:\n{feedback}"

            # result = agent.run_sync(refinement_prompt, message_history=result.all_messages())
            result = agent.run_sync(refinement_prompt, message_history=message_history)
            schema = result.output
            message_history = result.all_messages()
            print("\n====== Schema refinement complete! ======")

        iteration += 1

    # Max iterations reached
    print(f"\n====== Maximum iterations ({max_iterations}) reached. ======")
    print("\n>>> Accepting current schema...")
    return schema

def main():
    # logfire setup
    logfire.configure(token=logfire_token, console=False)
    time.sleep(1)

    # You can also instrument a specific agent with logfire.instrument_pydantic_ai(agent)
    logfire.instrument_pydantic_ai()

    ontology_generation_agent = Agent(
        model=gpt_model,
        output_type=OntologySchema,
        retries=2,
        system_prompt=system_prompt_for_ontology_schema,
        model_settings={
            'temperature': 0.0  # deterministic output
        }
    )

    # Create temp directory in current working directory
    tmpdir = Path.cwd() / f"ontology_agent_files_{os.getpid()}"
    tmpdir.mkdir(exist_ok=True)  # Create directory if it doesn't exist

    try:
        user_requirements = collect_user_requirements(tmpdir)
        user_messages = user_message_builder(user_requirements, tmpdir)

        print("\n>>> The agent is creating your ontology schema...")
        result = ontology_generation_agent.run_sync(user_messages)
        print("\n====== Initial schema generated successfully! ======")

        print("\n====== Entering review and refinement phase... ======")

        final_schema = review_loop(result.output, ontology_generation_agent, result, tmpdir=tmpdir)

        print("\n====== Converting schema to metamodel for akg.parser... ======")
        metamodel = ontology_schema_to_metamodel(final_schema)

        print("\n====== Post-processing metamodel... ======")
        ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(metamodel)

        output_file = f"{final_schema.name.lower()}.py"
        print(f"\n====== Generating Python code: {output_file} ======")
        dump_to_py(metamodel, ordered_ontology_data, sorted_instances_and_classes, "mock_input.ttl", f"{final_schema.name.lower()}.py", fresh_llm_generation=True)

        print(f"\n====== Success! Generated OGM script: {output_file} ======")

    finally:
        # Ask user about cleanup
        keep_files = input(f"\n>>> Keep review files in '{tmpdir}'? (y/n): ").strip().lower()
        if keep_files != 'y':
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
            print("\n====== Cleaned up temporary files ======")
        else:
            print(f"\n====== Review files kept in: {tmpdir} ======")

if __name__ == '__main__':
    main()
