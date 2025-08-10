from __future__ import annotations

import asyncio
import keyword
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional

from pydantic_graph import BaseNode, End, Graph, GraphRunContext
from pydantic_graph.mermaid import MermaidConfig
from rich.prompt import Prompt

from akg.automated_concept_generation.Graph.ontology_agent_utils import _path_rel_to_akg4pyscf, default_agent_dir, find_ogm_ontology, merge_unique_paths
from akg.automated_concept_generation.ontology_schema import OntologyPatchSchema, OntologySchema
from akg.parser.metamodels import Metamodel

@dataclass
class OntologyGenerationState:
    agent_files_directory: Path = field(default_factory=default_agent_dir)
    mode: Optional[Literal["generate", "patch"]] = None
    user_prompt: Optional[str] = None
    prompt_file_path: Optional[str] = None
    ontology_domain: Optional[str] = None
    input_file_paths: List[str] = field(default_factory=list)
    ontology_name: Optional[str] = None # either the user's desired name for fresh generation, or the name of the ontology to be edited in a patch
    original_ogm_script_path: Optional[str] = None
    original_metamodel: Optional[Metamodel] = None
    proposed_ontology: Optional[OntologySchema] = None
    proposed_ontology_patch: Optional[OntologyPatchSchema] = None
    max_review_iterations: int = 5
    current_review_iteration: int = 0
    review_choice: Optional[Literal["accept", "refine", "edit_json"]] = None

class GenerateOrPatch(BaseNode[OntologyGenerationState]):
    async def run(self, ctx: GraphRunContext[OntologyGenerationState]) -> CollectGenerationRequirements | CollectPatchRequirements:
        if ctx.state.mode not in ("generate", "patch"):
            ctx.state.mode = Prompt.ask(
                "\n>>> Select mode\n" +
                "  • 'generate' - create a new ontology from scratch.\n" +
                "  • 'patch' - modify or extend an existing ontology.\n",
                choices=["generate", "patch"],
                show_choices=True
            )

        return CollectGenerationRequirements() if ctx.state.mode == "generate" else CollectPatchRequirements()

class CollectPatchRequirements(BaseNode[OntologyGenerationState]):
    async def run(self, ctx: GraphRunContext[OntologyGenerationState]) -> ValidateRequirements:

        # 1) Preconditions
        if ctx.state.mode != "patch":
            raise ValueError("CollectPatchRequirements called outside 'patch' mode.")

        print("\n==================== Ontology Patch Requirements ====================")

        if not ctx.state.original_ogm_script_path:
            ogm_script = Prompt.ask("\nEnter the path to the OGM-based Python script you wish to modify").strip()
            ctx.state.original_ogm_script_path = ogm_script or None
        if not ctx.state.ontology_name:
            ontology_name = Prompt.ask("\nEnter the name of the BaseOntology class you wish to modify").strip()
            ctx.state.ontology_name = ontology_name or None

        # 2) User Prompt Information
        if not (ctx.state.user_prompt or "").strip(): # skip if user_prompt already provided

            prompt_from_file = Prompt.ask(
                    "\n>>> Load the patch description/prompt from a file?\n(use this option for multi-line descriptions)",
                    choices=["y", "n"],
                    show_choices=True
                ).strip()

            if prompt_from_file == 'y':
                ctx.state.prompt_file_path = Prompt.ask("\n>>> Path to your prompt/requirements file").strip()
            else:
                ctx.state.user_prompt = Prompt.ask("\n>>> Give a description/prompt for your desired ontology patch (natural language)").strip()

        # input file paths
        if ctx.state.input_file_paths:
            print(f"\n>>> Current input files/data: {ctx.state.input_file_paths}")
            input_files = Prompt.ask("\n>>> Enter paths to any additional input files/data (comma separated, no enclosing quotation marks), or leave blank if none")
        else:
            input_files = Prompt.ask("\n>>> Enter paths to any input files/data (comma separated, no enclosing quotation marks), or leave blank if none")

        new_paths = [fp.strip() for fp in input_files.split(",") if fp.strip()]
        ctx.state.input_file_paths = merge_unique_paths(ctx.state.input_file_paths, new_paths)

        return ValidateRequirements()


class CollectGenerationRequirements(BaseNode[OntologyGenerationState]):
    async def run(self, ctx: GraphRunContext[OntologyGenerationState]) -> ValidateRequirements:
        # 1) Preconditions
        if ctx.state.mode != "generate":
            raise ValueError("CollectGenerationRequirements called outside 'generate' mode.")

        print("\n==================== Ontology Generation Requirements ====================")

        # 2) User Prompt Information
        if not (ctx.state.user_prompt or "").strip(): # skip if user_prompt already provided

            prompt_from_file = Prompt.ask(
                    "\n>>> Load the ontology description/prompt from a file?\n(use this option for multi-line descriptions)",
                    choices=["y", "n"],
                    show_choices=True
                ).strip()

            if prompt_from_file == 'y':
                ctx.state.prompt_file_path = Prompt.ask("\n>>> Path to your prompt/requirements file").strip()
            else:
                ctx.state.user_prompt = Prompt.ask("\n>>> Give a description/prompt for your desired ontology (natural language)").strip()

        if not ctx.state.ontology_name:
            name = Prompt.ask("\n>>> Optionally enter the desired ontology class name (e.g. MyDomainOntology).\nLeave blank if you want the agent to decide").strip()
            ctx.state.ontology_name = name or None
        if not ctx.state.ontology_domain:
            domain = Prompt.ask("\n>>> Optionally enter the ontology's relevant domain (e.g., chemistry, finance)").strip()
            ctx.state.ontology_domain = domain or None

        # input file paths
        if ctx.state.input_file_paths:
            print(f"\n>>> Current input files/data: {ctx.state.input_file_paths}")
            input_files = Prompt.ask("\n>>> Enter paths to any additional input files/data (comma separated, no enclosing quotation marks), or leave blank if none")
        else:
            input_files = Prompt.ask("\n>>> Enter paths to any input files/data (comma separated, no enclosing quotation marks), or leave blank if none")

        new_paths = [fp.strip() for fp in input_files.split(",") if fp.strip()]
        ctx.state.input_file_paths = merge_unique_paths(ctx.state.input_file_paths, new_paths)

        return ValidateRequirements()

class ValidateRequirements(BaseNode[OntologyGenerationState, None, None]):
    async def run(self, ctx: GraphRunContext[OntologyGenerationState]) -> CollectGenerationRequirements | CollectPatchRequirements | End:
        if ctx.state.prompt_file_path:
            try:
                ctx.state.user_prompt = Path(ctx.state.prompt_file_path).read_text(encoding="utf-8").strip() or None
            except Exception as e:
                print(f"\n>>> Could not read prompt input file. Please retry: {e}")
                ctx.state.user_prompt = None
                return CollectGenerationRequirements() if ctx.state.mode == 'generate' else CollectPatchRequirements()
            if not ctx.state.user_prompt:
                print("\n>>> Prompt input file was empty. Please retry.")
                return CollectGenerationRequirements() if ctx.state.mode == 'generate' else CollectPatchRequirements()

        if ctx.state.input_file_paths:
            unlocated_files = [fp for fp in ctx.state.input_file_paths if not Path(fp).exists()]
            ctx.state.input_file_paths = [fp for fp in ctx.state.input_file_paths if Path(fp).exists()]
            if unlocated_files:
                print(f"\n>>> Could not locate the following input files: {unlocated_files}")
                proceed = Prompt.ask(
                        "\n>>> Proceed without them? (y = drop missing, n = re-enter)",
                        choices=["y", "n"],
                        show_choices=True
                    ).strip()

                if proceed == 'n':
                    return CollectGenerationRequirements() if ctx.state.mode == 'generate' else CollectPatchRequirements()

        if ctx.state.ontology_domain and (not ctx.state.ontology_domain.isidentifier() or keyword.iskeyword(ctx.state.ontology_domain)):
            print(f"'{ctx.state.ontology_domain}' is not a valid Python identifier. Please retry.")
            return CollectGenerationRequirements() if ctx.state.mode == 'generate' else CollectPatchRequirements()

        if ctx.state.mode == 'patch':
            if not ctx.state.original_ogm_script_path or not ctx.state.ontology_name:
                print("\n>>> Please try again. Patch mode requires both an OGM script path and ontology name.")
                return CollectPatchRequirements()
            try:
                ctx.state.original_metamodel = find_ogm_ontology(ctx.state.original_ogm_script_path, ctx.state.ontology_name, ctx.state.agent_files_directory)
            except Exception as e:
                print(f"\n>>> Please try again. Error exporting metamodel from original OGM script: {e}")
                ctx.state.original_ogm_script_path = None
                ctx.state.ontology_name = None
                return CollectPatchRequirements()

        return End(None)


#
# class AgentProposedSchema(BaseNode[OntologyGenerationState]):
#
# class AgentProposedPatch(BaseNode[OntologyGenerationState]):

ontology_generation_graph = Graph(nodes=[GenerateOrPatch, CollectGenerationRequirements, CollectPatchRequirements, ValidateRequirements])


async def main():
    # Create temp directory in current working directory
    tmpdir = Path.cwd() / f"ontology_agent_files_{os.getpid()}"
    tmpdir.mkdir(exist_ok=True)  # Create directory (if it doesn't already exist)

    print("\n==================== Ontology Agent ====================")
    f"All review files will be stored in: {_path_rel_to_akg4pyscf(tmpdir)}"

    state = OntologyGenerationState(agent_files_directory=tmpdir)
    await ontology_generation_graph.run(GenerateOrPatch(), state=state)

if __name__ == "__main__":
    from dotenv import load_dotenv
    import logfire
    import time
    import os

    load_dotenv()
    logfire_token = os.getenv("LOGFIRE_WRITE_TOKEN")
    logfire.configure(token=logfire_token, console=False)

    # You can also instrument a specific agent with logfire.instrument_pydantic_ai(agent)
    logfire.instrument_pydantic_ai()

    asyncio.run(main())
