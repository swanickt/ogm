"""
LLM-Guided Ontology Generation & Patching Orchestrator
======================================================
This script provides an interactive, human-in-the-loop pipeline that lets an LLM either:
1) **Generate** a brand-new ontology schema and dump it to an OGM-based Python module, or
2) **Patch** an existing OGM script by proposing changes, validating them, and safely applying
   LibCST edits (including version bumping and docstring updates).

Key Concepts & Purpose:
-----------------------
- Wraps two PydanticAI agents (generation & patch) with strict output schemas.
- Guides the user through requirements capture, validation, review, refinement, and finalization using a small finite state machine/graph.
- Persists review artifacts (JSON, pretty-print, code preview) to a temp folder.
- Applies accepted patches safely to source via LibCST and bumps version info.

Main Components:
----------------
- **OntologyGenerationState**: User-agent conversation state (inputs, outputs, review files, etc.).
- **Agents**: `ontology_generation_agent` (outputs OntologySchema) and `ontology_patch_agent` (outputs OntologyPatchSchema and has inspection + validation tools).
- **Tools** (for patch agent):
    - `get_class_details` and `get_property_details` to inspect the currently loaded metamodel during patch design.
    - `validate_patch` to validate proposed patch against baseline metamodel.
- **Graph Nodes**:
  • ChooseGenerationOrPatch -> Collect{Generation|Patch}Requirements -> ValidateUserRequirements ->
  • GenerateInitialOntology{Schema|Patch} -> ReviewOntology{Schema|Patch} -> {ManualRevision|AgentRevision} ->
  • FinalizeAccepted{Ontology|Patch}

Intended Use:
-------------
- Run directly in terminal (% python ontology_agent.py) and follow the prompts.
- Use "generate" mode for a brand-new ontology; use "patch" mode to extend an existing OGM script safely in place.

Environment Variables:
----------------------
- `OPENAI_API_KEY` (required)
- `LOGFIRE_WRITE_TOKEN` (optional) – enable logging through Pydantic Logfire
"""

from __future__ import annotations

import asyncio
import json
import keyword
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional
from uuid import uuid4

import libcst as cst
import logfire
from dotenv import load_dotenv
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_graph import BaseNode, End, Graph, GraphRunContext
from rich.console import Console
from rich.prompt import Prompt

from akg.automated_ontology_generation.modify_ogm_script import (
    OGMPatchApplier,
    finalize_version_info,
    get_owl_version_info,
    set_owl_version_info,
    upsert_class_docstring_bump,
)
from akg.automated_ontology_generation.ontology_agent_utils import (
    _path_rel_to_akg4pyscf,
    build_generation_messages,
    build_patch_messages,
    default_agent_dir,
    find_ogm_ontology,
    list_ogm_ontologies,
    merge_unique_paths,
    output_generation_review,
    output_patch_review,
)
from akg.automated_ontology_generation.ontology_schema import (
    OntologyPatchSchema,
    OntologySchema,
)
from akg.automated_ontology_generation.LLM_schema_to_parser_metamodels import (
    apply_ontology_patch_with_validation,
    ontology_schema_to_metamodel,
)
from akg.automated_ontology_generation.system_prompts import (
    ontology_generation_system_prompt,
    ontology_patch_system_prompt,
    ontology_generation_refinement_prompt,
    ontology_patch_refinement_prompt,
)
from akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from akg.parser.metamodel_post_processor import post_process_metamodel
from akg.parser.metamodels import Metamodel


# ==========================================================
# ========================= Const ==========================
# ==========================================================

CONSOLE = Console(width=200)
MAX_TOOL_LIST = 10  # limit for tool lookup lists
MODEL_NAME = "gpt-5"


# ==========================================================
# ==================== Environment =========================
# ==========================================================

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

logfire_token = os.getenv("LOGFIRE_WRITE_TOKEN")
if logfire_token:
    logfire.configure(token=logfire_token, console=False)
    # We can also instrument a specific agent with logfire.instrument_pydantic_ai(agent)
    logfire.instrument_pydantic_ai()


# ==========================================================
# ==================== State Model =========================
# ==========================================================


@dataclass
class OntologyGenerationState:
    """
    Conversation state shared across graph nodes.
    """

    # Where review artifacts are written
    agent_files_directory: Path = field(default_factory=default_agent_dir)

    # mode & inputs
    mode: Optional[Literal["generate", "patch"]] = None
    reasoning_effort: Optional[Literal["medium", "high"]] = None
    user_prompt: Optional[str] = None
    prompt_file_path: Optional[str] = None
    ontology_domain: Optional[str] = None
    input_file_paths: List[str] = field(default_factory=list)

    # "ontology_name" means: for generate = desired name; for patch = existing class to modify
    ontology_name: Optional[str] = None

    # patch-only inputs & context
    original_ogm_script_path: Optional[str] = None
    original_metamodel: Optional[Metamodel] = None
    current_source_code: Optional[str] = (
        None  # live working buffer during patch previews
    )

    # agent outputs
    proposed_ontology: Optional[OntologySchema] = (
        None  # Latest OntologySchema produced by the agent.
    )
    proposed_ontology_patch: Optional[OntologyPatchSchema] = (
        None  # Latest OntologyPatchSchema produced by the agent.
    )
    agent_message_history: Optional[List[ModelMessage]] = (
        None  # Full PydanticAI message history (for human in-the-loop refinements).
    )

    # review loop control
    max_review_iterations: int = 6
    current_review_iteration: int = 0


# ==========================================================
# ==================== Agents & Tools ======================
# ==========================================================


def _effort_settings(effort: Optional[str]) -> dict:
    """Build per-run model settings while keeping parallel tool calls on."""
    if effort is not None:
        return {
            "parallel_tool_calls": True,
            "extra_body": {"reasoning": {"effort": effort}},
        }
    return {"parallel_tool_calls": True}


model = OpenAIResponsesModel(MODEL_NAME)

ontology_generation_agent = Agent(
    model=model,
    output_type=OntologySchema,
    retries=3,
    system_prompt=ontology_generation_system_prompt,
    model_settings={"parallel_tool_calls": True},
)

ontology_patch_agent = Agent(
    model=model,
    retries=3,
    deps_type=OntologyGenerationState,
    output_type=OntologyPatchSchema,
    system_prompt=ontology_patch_system_prompt,
    model_settings={"parallel_tool_calls": True},
)


@ontology_patch_agent.tool(retries=3)
def get_class_details(
    ctx: RunContext[OntologyGenerationState], class_names: List[str]
) -> str:
    """
    Get complete details for specific classes from the ontology.

    IMPORTANT CONTEXT:
    - "BASELINE": Classes that already exist in the original ontology (DO NOT recreate these)
    - "PATCH_ADDITION": Classes you are adding in this patch (you can modify these)
    - "NOT_FOUND": Classes that don't exist (you may need to create these)

    Args:
        class_names: List of class names to inspect (max 10)

    Returns:
        JSON string mapping name -> details/source/action.
    """
    if not class_names:
        raise ModelRetry("Please provide at least one class name to look up")

    if len(class_names) > MAX_TOOL_LIST:
        raise ModelRetry(
            f"Too many classes requested. Please limit to {MAX_TOOL_LIST}."
        )

    metamodel = ctx.deps.original_metamodel
    patch = ctx.deps.proposed_ontology_patch
    results = {}

    for name in class_names:
        # Check baseline metamodel
        if metamodel and name in metamodel.classes:
            results[name] = {
                "SOURCE": "BASELINE - THIS CLASS ALREADY EXISTS",
                "ALLOWED_ACTION": "Use extend_classes to modify, DO NOT add to add_classes",
                "DETAILS": metamodel.classes[name].model_dump(
                    exclude_none=True, exclude_defaults=True
                ),
            }

        # Check patch additions
        elif patch and any(c.name == name for c in patch.add_classes):
            cls = next(c for c in patch.add_classes if c.name == name)
            results[name] = {
                "SOURCE": "PATCH_ADDITION - YOU ARE ADDING THIS CLASS",
                "ALLOWED_ACTION": "You can modify this class in your current patch",
                "DETAILS": cls.model_dump(exclude_none=True, exclude_defaults=True),
            }

        else:
            results[name] = {
                "SOURCE": "NOT_FOUND",
                "ALLOWED_ACTION": "Add to add_classes if you need this class",
                "ERROR": f"Class '{name}' does not exist in baseline or current patch",
            }

    if not results:
        raise ModelRetry("No valid class names were processed")

    return json.dumps(results, indent=2, default=str)


@ontology_patch_agent.tool(retries=3)
def get_property_details(
    ctx: RunContext[OntologyGenerationState], property_names: List[str]
) -> str:
    """
    Get complete details for specific properties from the ontology.

    IMPORTANT CONTEXT:
    - "BASELINE": Properties that already exist in the original ontology (DO NOT recreate these)
    - "PATCH_ADDITION": Properties you are adding in this patch (you can modify these)
    - "NOT_FOUND": Properties that don't exist (you may need to create these)

    CRITICAL RULES:
    - NEVER add a property to add_object_properties or add_datatype_properties if it's marked BASELINE
    - Properties marked BASELINE can be referenced in classes but must not be redefined

    Args:
        property_names: List of property names to inspect (max 10)

    Returns:
        JSON string mapping name -> details/source/action.
    """
    if not property_names:
        raise ModelRetry("Please provide at least one property name to look up")

    if len(property_names) > MAX_TOOL_LIST:
        raise ModelRetry(
            f"Too many properties requested. Please limit to {MAX_TOOL_LIST}"
        )

    metamodel = ctx.deps.original_metamodel
    patch = ctx.deps.proposed_ontology_patch
    results = {}

    for name in property_names:
        # Check baseline metamodel
        if metamodel and name in metamodel.properties:
            prop_info = metamodel.properties[name]
            results[name] = {
                "SOURCE": "BASELINE - THIS PROPERTY ALREADY EXISTS",
                "ALLOWED_ACTION": "You can reference it in classes but DO NOT add to add_object_properties or add_datatype_properties",
                "PROPERTY_TYPE": "object_property"
                if prop_info.is_object_property
                else "datatype_property",
                "DETAILS": prop_info.model_dump(
                    exclude_none=True, exclude_defaults=True
                ),
            }
        # Check patch object properties
        elif patch and any(p.name == name for p in patch.add_object_properties):
            prop = next(p for p in patch.add_object_properties if p.name == name)
            results[name] = {
                "SOURCE": "PATCH_ADDITION - YOU ARE ADDING THIS OBJECT PROPERTY",
                "ALLOWED_ACTION": "You can modify this property in your current patch",
                "PROPERTY_TYPE": "object_property",
                "DETAILS": prop.model_dump(exclude_none=True, exclude_defaults=True),
            }
        # Check patch datatype properties
        elif patch and any(p.name == name for p in patch.add_datatype_properties):
            prop = next(p for p in patch.add_datatype_properties if p.name == name)
            results[name] = {
                "SOURCE": "PATCH_ADDITION - YOU ARE ADDING THIS DATATYPE PROPERTY",
                "ALLOWED_ACTION": "You can modify this property in your current patch",
                "PROPERTY_TYPE": "datatype_property",
                "DETAILS": prop.model_dump(exclude_none=True, exclude_defaults=True),
            }
        else:
            results[name] = {
                "SOURCE": "NOT_FOUND",
                "ALLOWED_ACTION": "Add to add_object_properties or add_datatype_properties if you need this property",
                "ERROR": f"Property '{name}' does not exist in baseline or current patch",
            }

    if not results:
        raise ModelRetry("No valid property names were processed")

    return json.dumps(results, indent=2, default=str)


@ontology_patch_agent.tool(retries=3)
def validate_patch(
    ctx: RunContext[OntologyGenerationState], patch: OntologyPatchSchema
) -> str:
    """
    Validate a draft patch against the baseline metamodel - call exactly once per draft.

    Contract:
      - Use this tool after drafting a patch to check whether it is correct.
      - If "status" == "VALID": return the same OntologyPatchSchema JSON as your final output.
      - If "status" == "INVALID": revise your patch and validate again until it becomes VALID.


    IMPORTANT: This tool only CHECKS your patch. After validation succeeds, you must
    still RETURN the patch as your final output.

    Args:
        patch: The proposed OntologyPatchSchema JSON to validate.

    Returns:
        A report of the validation result.
    """
    if not patch:
        raise ModelRetry("No patch to validate. Create a patch first.")

    if not ctx.deps.original_metamodel:
        raise ModelRetry("No baseline metamodel available for validation.")

    base_metamodel = ctx.deps.original_metamodel

    # Get namespace
    ontology_namespace_iri = None
    for iri, ont in base_metamodel.ontologies.items():
        if ont.python_name == ctx.deps.ontology_name:
            ontology_namespace_iri = iri
            break
    if ontology_namespace_iri is None:
        if len(base_metamodel.ontologies) == 1:
            ontology_namespace_iri = next(iter(base_metamodel.ontologies.keys()))
        else:
            raise ValueError(
                "Ambiguous ontology namespace: specify the ontology_name or disambiguate ontologies."
            )

    # Apply patch with error accumulation
    patched_metamodel, errors, warnings = apply_ontology_patch_with_validation(
        base_metamodel, patch, ontology_namespace_iri
    )

    # Try post-processing if no errors so far
    post_processing_error = None
    if patched_metamodel and not errors:
        try:
            post_process_metamodel(patched_metamodel)
        except Exception as e:
            post_processing_error = str(e)

    # Build report
    report = {
        "status": "INVALID"
        if (errors or post_processing_error or warnings)
        else "VALID",
        "errors": errors + warnings,
        "post_processing_error": post_processing_error,
        "summary": {
            "error_count": len(errors) + len(warnings),
            "can_use_patch_as_output": not errors and not post_processing_error,
        },
    }

    preview = {
        "adds": {
            "classes": [c.name for c in patch.add_classes],
            "object_properties": [p.name for p in patch.add_object_properties],
            "datatype_properties": [p.name for p in patch.add_datatype_properties],
        },
        "properties_added_to_existing_classes": {
            c.class_name: len(c.add_object_properties) + len(c.add_datatype_properties)
            for c in patch.extend_classes
        },
    }
    report["preview"] = preview

    return json.dumps(report, indent=2)


# ==========================================================
# ==================== Graph Nodes =========================
# ==========================================================


@dataclass
class ChooseGenerationOrPatch(BaseNode[OntologyGenerationState]):
    """
    First step: choose mode and reasoning effort.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> CollectGenerationRequirements | CollectPatchRequirements:
        if ctx.state.mode not in ("generate", "patch"):
            ctx.state.mode = Prompt.ask(
                "\n>>> Select mode\n"
                + "  • 'generate' - create a new ontology from scratch.\n"
                + "  • 'patch' - modify or extend an existing ontology.\n",
                choices=["generate", "patch"],
                show_choices=True,
                console=CONSOLE,
            )

        if ctx.state.reasoning_effort not in {"medium", "high"}:
            ctx.state.reasoning_effort = Prompt.ask(
                "\n>>> Choose GPT-5 reasoning effort\n",
                choices=["medium", "high"],
                show_choices=True,
                console=CONSOLE,
            )

        return (
            CollectGenerationRequirements()
            if ctx.state.mode == "generate"
            else CollectPatchRequirements()
        )


@dataclass
class CollectPatchRequirements(BaseNode[OntologyGenerationState]):
    """
    Collect inputs for patch mode (OGM path, ontology name, prompt, input files).
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ValidateUserRequirements | CollectPatchRequirements:
        # Preconditions
        if ctx.state.mode != "patch":
            raise ValueError("CollectPatchRequirements called outside 'patch' mode.")

        print("\n==================== Ontology Patch Requirements ====================")

        if not ctx.state.original_ogm_script_path:
            ogm_script = Prompt.ask(
                "\n>>> Enter the path to the OGM-based Python script you wish to modify",
                console=CONSOLE,
            ).strip()
            ctx.state.original_ogm_script_path = ogm_script or None

        # Discover available BaseOntology subclasses in the script and let the user pick.
        try:
            candidates = list_ogm_ontologies(ctx.state.original_ogm_script_path)

        except Exception as e:
            print(f"\n>>> Could not analyze OGM script: {e}")
            ctx.state.original_ogm_script_path = None
            return CollectPatchRequirements()

        if not candidates:
            print(
                "\n>>> No BaseOntology subclasses were found in that script. "
                "Please pick a different file or ensure it defines at least one ontology class."
            )
            ctx.state.original_ogm_script_path = None
            return CollectPatchRequirements()

        if len(candidates) == 1:
            ctx.state.ontology_name = candidates[0]
            print(
                f"\n>>> Found one ontology in the script. Will proceed with proposing patch for: {ctx.state.ontology_name}"
            )

        else:
            choice = Prompt.ask(
                "\n>>> Multiple ontologies found in the script. Please choose one\n",
                choices=candidates,
                show_choices=True,
                console=CONSOLE,
            ).strip()
            ctx.state.ontology_name = choice

        # User Prompt Information
        if not (
            ctx.state.user_prompt or ""
        ).strip():  # skip if user_prompt already provided
            prompt_from_file = Prompt.ask(
                "\n>>> Load the patch description/prompt from a file?\n    (use this option for multi-line descriptions)",
                choices=["y", "n"],
                show_choices=True,
                console=CONSOLE,
            ).strip()

            if prompt_from_file == "y":
                ctx.state.prompt_file_path = Prompt.ask(
                    "\n>>> Path to your prompt/requirements file", console=CONSOLE
                ).strip()
            else:
                ctx.state.user_prompt = Prompt.ask(
                    "\n>>> Give a description/prompt for your desired ontology patch (natural language)",
                    console=CONSOLE,
                ).strip()

        # input file paths
        if ctx.state.input_file_paths:
            print(f"\n>>> Current input files/data: {ctx.state.input_file_paths}")
            input_files = Prompt.ask(
                "\n>>> Enter paths to any additional input files/data (comma separated, no enclosing quotation marks), or leave blank if none",
                console=CONSOLE,
            )
        else:
            input_files = Prompt.ask(
                "\n>>> Enter paths to any input files/data (comma separated, no enclosing quotation marks), or leave blank if none",
                console=CONSOLE,
            )

        new_paths = [fp.strip() for fp in input_files.split(",") if fp.strip()]
        ctx.state.input_file_paths = merge_unique_paths(
            ctx.state.input_file_paths, new_paths
        )

        return ValidateUserRequirements()


@dataclass
class CollectGenerationRequirements(BaseNode[OntologyGenerationState]):
    """
    Collect inputs for generation mode (prompt, name, domain, files).
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ValidateUserRequirements:
        # Preconditions
        if ctx.state.mode != "generate":
            raise ValueError(
                "CollectGenerationRequirements called outside 'generate' mode."
            )

        print(
            "\n==================== Ontology Generation Requirements ===================="
        )

        # User Prompt Information
        if not (
            ctx.state.user_prompt or ""
        ).strip():  # skip if user_prompt already provided
            prompt_from_file = Prompt.ask(
                "\n>>> Load the ontology description/prompt from a file?\n    (use this option for multi-line descriptions)",
                choices=["y", "n"],
                show_choices=True,
                console=CONSOLE,
            ).strip()

            if prompt_from_file == "y":
                ctx.state.prompt_file_path = Prompt.ask(
                    "\n>>> Path to your prompt/requirements file", console=CONSOLE
                ).strip()
            else:
                ctx.state.user_prompt = Prompt.ask(
                    "\n>>> Give a description/prompt for your desired ontology (natural language)",
                    console=CONSOLE,
                ).strip()

        if not ctx.state.ontology_name:
            name = Prompt.ask(
                "\n>>> Optionally enter the desired ontology class name (e.g. MyDomainOntology).\n    Leave blank if you want the agent to decide",
                console=CONSOLE,
            ).strip()
            ctx.state.ontology_name = name or None
        if not ctx.state.ontology_domain:
            domain = Prompt.ask(
                "\n>>> Optionally enter the ontology's relevant domain (e.g., chemistry, finance)",
                console=CONSOLE,
            ).strip()
            ctx.state.ontology_domain = domain or None

        # input file paths
        if ctx.state.input_file_paths:
            print(f"\n>>> Current input files/data: {ctx.state.input_file_paths}")
            input_files = Prompt.ask(
                "\n>>> Enter paths to any additional input files/data (comma separated, no enclosing quotation marks), or leave blank if none",
                console=CONSOLE,
            )
        else:
            input_files = Prompt.ask(
                "\n>>> Enter paths to any input files/data (comma separated, no enclosing quotation marks), or leave blank if none",
                console=CONSOLE,
            )

        new_paths = [fp.strip() for fp in input_files.split(",") if fp.strip()]
        ctx.state.input_file_paths = merge_unique_paths(
            ctx.state.input_file_paths, new_paths
        )

        return ValidateUserRequirements()


@dataclass
class ValidateUserRequirements(BaseNode[OntologyGenerationState]):
    """
    Validate file inputs and identifier hygiene before executing the chosen flow.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> (
        CollectGenerationRequirements
        | CollectPatchRequirements
        | GenerateInitialOntologySchema
        | GenerateInitialOntologyPatch
    ):
        # Load prompt from file if provided
        if ctx.state.prompt_file_path:
            try:
                ctx.state.user_prompt = (
                    Path(ctx.state.prompt_file_path).read_text(encoding="utf-8").strip()
                    or None
                )
            except Exception as e:
                print(f"\n>>> Could not read prompt input file. Please retry: {e}")
                ctx.state.user_prompt = None
                return (
                    CollectGenerationRequirements()
                    if ctx.state.mode == "generate"
                    else CollectPatchRequirements()
                )
            if not ctx.state.user_prompt:
                print("\n>>> Prompt input file was empty. Please retry.")
                return (
                    CollectGenerationRequirements()
                    if ctx.state.mode == "generate"
                    else CollectPatchRequirements()
                )

        # Filter missing files from input list; optionally re-enter
        if ctx.state.input_file_paths:
            unlocated_files = [
                fp for fp in ctx.state.input_file_paths if not Path(fp).exists()
            ]
            ctx.state.input_file_paths = [
                fp for fp in ctx.state.input_file_paths if Path(fp).exists()
            ]
            if unlocated_files:
                print(
                    f"\n>>> Could not locate the following input files: {unlocated_files}"
                )
                proceed = Prompt.ask(
                    "\n>>> Proceed without them? (y = drop missing, n = re-enter)",
                    choices=["y", "n"],
                    show_choices=True,
                    console=CONSOLE,
                ).strip()

                if proceed == "n":
                    return (
                        CollectGenerationRequirements()
                        if ctx.state.mode == "generate"
                        else CollectPatchRequirements()
                    )

        # Name hygiene
        if ctx.state.mode == "generate" and ctx.state.ontology_name:
            n = ctx.state.ontology_name
            if not n.isidentifier() or keyword.iskeyword(n):
                print(f"'{n}' is not a valid Python identifier. Please retry.")
                ctx.state.ontology_name = None
                return CollectGenerationRequirements()

        if ctx.state.mode == "patch":
            if not ctx.state.original_ogm_script_path or not ctx.state.ontology_name:
                print(
                    "\n>>> Please try again. Patch mode requires both an OGM script path and ontology name."
                )
                return CollectPatchRequirements()
            try:
                ctx.state.original_metamodel = find_ogm_ontology(
                    ctx.state.original_ogm_script_path,
                    ctx.state.ontology_name,
                    ctx.state.agent_files_directory,
                )
            except Exception as e:
                print(
                    f"\n>>> Please try again. Error exporting metamodel from original OGM script: {e}"
                )
                ctx.state.original_ogm_script_path = None
                ctx.state.ontology_name = None
                return CollectPatchRequirements()

        return (
            GenerateInitialOntologySchema()
            if ctx.state.mode == "generate"
            else GenerateInitialOntologyPatch()
        )


@dataclass
class GenerateInitialOntologySchema(BaseNode[OntologyGenerationState]):
    """
    Call the generation agent and capture the initial OntologySchema.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ReviewOntologySchema:
        if ctx.state.mode != "generate":
            raise ValueError(
                "GenerateInitialOntologySchema called outside 'generate' mode."
            )

        prompt = ctx.state.user_prompt
        input_files = ctx.state.input_file_paths
        name = ctx.state.ontology_name
        domain = ctx.state.ontology_domain

        user_messages = build_generation_messages(prompt, input_files, name, domain)
        print("\n>>> The agent is creating your ontology schema...")
        result = await ontology_generation_agent.run(
            user_messages, model_settings=_effort_settings(ctx.state.reasoning_effort)
        )
        ctx.state.proposed_ontology = result.output
        ctx.state.agent_message_history = result.all_messages()

        print("\n====== Initial schema generated successfully! ======")
        print("\n====== Entering review and refinement phase... ======")
        return ReviewOntologySchema()


@dataclass
class GenerateInitialOntologyPatch(BaseNode[OntologyGenerationState]):
    """
    Call the patch agent and capture the initial OntologyPatchSchema.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ReviewOntologyPatch:
        if ctx.state.mode != "patch":
            raise ValueError(
                "GenerateInitialOntologyPatch called outside 'patch' mode."
            )

        prompt = ctx.state.user_prompt
        input_files = ctx.state.input_file_paths
        name = ctx.state.ontology_name
        metamodel = ctx.state.original_metamodel

        user_messages = build_patch_messages(prompt, input_files, name, metamodel)
        print("\n>>> The agent is creating your ontology patch...")
        result = await ontology_patch_agent.run(
            user_messages,
            model_settings=_effort_settings(ctx.state.reasoning_effort),
            deps=ctx.state,
        )
        ctx.state.proposed_ontology_patch = result.output
        ctx.state.agent_message_history = result.all_messages()

        print("\n====== Initial patch generated successfully! ======")
        print("\n====== Entering review and refinement phase... ======")
        return ReviewOntologyPatch()


@dataclass
class ReviewOntologySchema(BaseNode[OntologyGenerationState]):
    """
    Write schema review artifacts and ask the user to re-prompt, edit JSON, or accept.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ManualRevision | AgentRevision | FinalizeAcceptedOntology:
        ctx.state.current_review_iteration += 1

        if ctx.state.current_review_iteration > ctx.state.max_review_iterations:
            # Max iterations reached
            print(
                f"\n====== Maximum review iterations ({ctx.state.max_review_iterations}) reached ======"
            )
            print("\n>>> Accepting current schema...")
            return FinalizeAcceptedOntology()

        schema = ctx.state.proposed_ontology
        if schema is None:
            print("[error] No schema to review; try refining again.")
            return AgentRevision()

        iteration = ctx.state.current_review_iteration

        # All review files in agent files directory
        review_path = ctx.state.agent_files_directory / "current_ontology_schema"
        pretty_path = ctx.state.agent_files_directory / "pretty_printed_ontology_schema"
        script_path = ctx.state.agent_files_directory / "ogm_script_preview"

        review_file, pretty_file, script_file = output_generation_review(
            schema, iteration, review_path, pretty_path, script_path
        )

        print(
            f"\n>>> The generated ontology schema (JSON) has been written to: {_path_rel_to_akg4pyscf(review_file)}"
        )
        print(
            f">>> The pretty-printed version of the ontology schema has been written to: {_path_rel_to_akg4pyscf(pretty_file)}"
        )
        print(
            f">>> The preview of the OGM Python script has been written to: {_path_rel_to_akg4pyscf(script_file)}"
        )
        print(">>> Please open and inspect any of these files.")

        print(f"\n{'=' * 60}")
        if ctx.state.current_review_iteration == ctx.state.max_review_iterations:
            print(f"REVIEW ITERATION {iteration} (last allowed review session!)")
        else:
            print(f"REVIEW ITERATION {iteration}")
        print(f"{'=' * 60}")

        action = Prompt.ask(
            "\nChoose an action:\n"
            "  (n) Provide natural language instructions to make the agent refine the schema\n"
            "  (e) Edit the JSON file manually and reload\n"
            "  (a) Accept and continue\n",
            choices=["n", "e", "a"],
            show_choices=True,
            console=CONSOLE,
        )

        if action == "e":
            return ManualRevision(Path(review_file))
        elif action == "n":
            return AgentRevision()
        else:
            return FinalizeAcceptedOntology()


@dataclass
class ReviewOntologyPatch(BaseNode[OntologyGenerationState]):
    """
    Write patch review artifacts and ask the user to re-prompt, edit JSON, or accept.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ManualRevision | AgentRevision | FinalizeAcceptedPatch:
        ctx.state.current_review_iteration += 1

        if ctx.state.current_review_iteration > ctx.state.max_review_iterations:
            # Max iterations reached
            print(
                f"\n====== Maximum review iterations ({ctx.state.max_review_iterations}) reached ======"
            )
            print("\n>>> Accepting current patch...")
            return FinalizeAcceptedPatch()

        patch_schema = ctx.state.proposed_ontology_patch
        if patch_schema is None:
            print("[error] No patch to review; try refining again.")
            return AgentRevision()

        iteration = ctx.state.current_review_iteration
        name = ctx.state.ontology_name

        # All review files in tmpdir
        review_path = ctx.state.agent_files_directory / "current_ontology_patch"
        pretty_path = ctx.state.agent_files_directory / "pretty_printed_ontology_patch"
        script_path = ctx.state.agent_files_directory / "patched_ogm_script_preview"

        original_code = Path(ctx.state.original_ogm_script_path).read_text(
            encoding="utf-8"
        )

        review_file, pretty_file, script_file, patch_code = output_patch_review(
            patch_schema,
            iteration,
            name,
            ctx.state.original_metamodel,
            review_path,
            pretty_path,
            script_path,
            original_code,
        )

        if patch_code:
            ctx.state.current_source_code = patch_code

        print(
            f"\n>>> The generated ontology patch (JSON) has been written to: {_path_rel_to_akg4pyscf(review_file)}"
        )
        print(
            f">>> The pretty-printed version of the ontology patch has been written to: {_path_rel_to_akg4pyscf(pretty_file)}"
        )
        if script_file:
            print(
                f">>> The preview of the patched OGM Python script has been written to: {_path_rel_to_akg4pyscf(script_file)}"
            )
        else:
            print(">>> (No script preview available this round — see warnings above)")
        print(">>> Please open and inspect any of these files.")

        print(f"\n{'=' * 60}")
        if ctx.state.current_review_iteration == ctx.state.max_review_iterations:
            print(f"REVIEW ITERATION {iteration} (last allowed review session!)")
        else:
            print(f"REVIEW ITERATION {iteration}")
        print(f"{'=' * 60}")

        action = Prompt.ask(
            "\nChoose an action:\n"
            "  (n) Provide natural language instructions to make the agent refine the patch\n"
            "  (e) Edit the JSON file manually and reload\n"
            "  (a) Accept and continue\n",
            choices=["n", "e", "a"],
            show_choices=True,
            console=CONSOLE,
        )

        if action == "e":
            return ManualRevision(Path(review_file))
        elif action == "n":
            return AgentRevision()
        else:
            return FinalizeAcceptedPatch()


@dataclass
class ManualRevision(BaseNode[OntologyGenerationState]):
    """
    Reload and validate a user-edited JSON (schema or patch).
    """

    json_path: Path

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ReviewOntologyPatch | ReviewOntologySchema:
        Prompt.ask(
            f"\n>>> Edit and save '{_path_rel_to_akg4pyscf(self.json_path)}', then enter DONE to reload and validate",
            choices=["DONE"],
            console=CONSOLE,
        )
        try:
            text = Path(self.json_path).read_text(encoding="utf-8")
        except Exception as e:
            print(f"[error] Could not read edited JSON: {e}")
            return (
                ReviewOntologySchema()
                if ctx.state.mode == "generate"
                else ReviewOntologyPatch()
            )

        try:
            if ctx.state.mode == "generate":
                edited_schema = OntologySchema.model_validate_json(text)
                ctx.state.proposed_ontology = edited_schema
            else:
                edited_schema = OntologyPatchSchema.model_validate_json(text)
                ctx.state.proposed_ontology_patch = edited_schema
        except Exception as e:
            print(f"[error] Edited JSON failed validation: {e}")
            return (
                ReviewOntologySchema()
                if ctx.state.mode == "generate"
                else ReviewOntologyPatch()
            )

        if ctx.state.mode == "patch":
            print(
                "\n====== Successfully reloaded and validated the edited patch! ======"
            )
        else:
            print(
                "\n====== Successfully reloaded and validated the edited schema! ======"
            )

        # Update last agent "final_result" so the agent thinks it returned this version
        updated = False
        history = ctx.state.agent_message_history or []
        for i in range(len(history) - 1, -1, -1):  # Go backwards
            if updated:
                break
            if isinstance(history[i], ModelResponse):
                new_parts = history[i].parts
                for part in new_parts:
                    if (
                        isinstance(part, ToolCallPart)
                        and part.tool_name == "final_result"
                    ):
                        part.args = edited_schema.model_dump_json()
                        if ctx.state.mode == "generate":
                            ctx.state.proposed_ontology = edited_schema
                        else:
                            ctx.state.proposed_ontology_patch = edited_schema
                        updated = True
                        history[i].parts = new_parts
                        break
        ctx.state.agent_message_history = history

        return (
            ReviewOntologySchema()
            if ctx.state.mode == "generate"
            else ReviewOntologyPatch()
        )


@dataclass
class AgentRevision(BaseNode[OntologyGenerationState]):
    """
    Ask for natural-language feedback, call the appropriate agent, and loop back to review.
    """

    async def run(
        self, ctx: GraphRunContext[OntologyGenerationState]
    ) -> ReviewOntologyPatch | ReviewOntologySchema:
        feedback = ""
        while feedback == "":
            feedback = Prompt.ask(
                "\n>>> Describe the changes you want (natural language)",
                console=CONSOLE,
            )
            if feedback == "":
                print("\n====== No feedback provided. Try again. ======")
        if ctx.state.mode == "generate":
            refinement_prompt = ontology_generation_refinement_prompt
        else:
            refinement_prompt = ontology_patch_refinement_prompt
        refinement_prompt += f"FEEDBACK:\n{feedback}"

        if ctx.state.mode == "generate":
            result = await ontology_generation_agent.run(
                refinement_prompt,
                model_settings=_effort_settings(ctx.state.reasoning_effort),
                message_history=ctx.state.agent_message_history,
            )
            ctx.state.proposed_ontology = result.output
            ctx.state.agent_message_history = result.all_messages()
            print("\n====== Schema refinement complete! ======")
            return ReviewOntologySchema()
        else:
            result = await ontology_patch_agent.run(
                refinement_prompt,
                model_settings=_effort_settings(ctx.state.reasoning_effort),
                message_history=ctx.state.agent_message_history,
                deps=ctx.state,
            )
            ctx.state.proposed_ontology_patch = result.output
            ctx.state.agent_message_history = result.all_messages()
            print("\n====== Patch refinement complete! ======")
            return ReviewOntologyPatch()


@dataclass
class FinalizeAcceptedPatch(BaseNode[OntologyGenerationState]):
    """
    Apply the accepted patch to source, bump version, and write output.
    """

    async def run(self, ctx: GraphRunContext[OntologyGenerationState]) -> End:
        print("\n====== Patch accepted ======")

        if ctx.state.original_metamodel is None:
            print("\n[error] No original metamodel loaded. Cannot apply patch.")
            return End(None)
        if ctx.state.proposed_ontology_patch is None:
            print("\n[error] No patch present in state. Cannot apply patch.")
            return End(None)

        if not ctx.state.ontology_name:
            print("\n[warn] Ontology name not set; using 'ontology' as a fallback.")

        ontology_name = ctx.state.ontology_name or "ontology"
        script_path = Path(ctx.state.original_ogm_script_path)

        source_code = ctx.state.current_source_code
        if not source_code:
            try:
                source_code = Path(script_path).read_text(encoding="utf-8")
            except Exception as e:
                print(f"\n[error] Could not read original script: {e}")
                return End(None)

        print("\n====== Applying accepted patch... ======")
        try:
            applier = OGMPatchApplier(
                ctx.state.proposed_ontology_patch,
                ontology_name,
                ctx.state.original_metamodel,
            )
            final_src = applier.apply_to_source(source_code, insert_after=None)
        except Exception as e:
            print(f"\n[error] Failed to apply patch to source: {e}")
            print(
                "Tip: You can still generate a fresh script from the metamodel as a fallback."
            )
            return End(None)

        # Finalize version info (remove -devN) + docstring bump
        try:
            mod = cst.parse_module(final_src)
            cur = get_owl_version_info(mod, ontology_name) or "0.0.1"
            final_ver = finalize_version_info(cur)  # drop -devN
            mod = set_owl_version_info(mod, ontology_name, final_ver)
            mod = upsert_class_docstring_bump(mod, ontology_name, final_ver)
            final_src = mod.code
        except Exception as e:
            # Non-fatal: keep the patched code as-is
            print(f"[warn] Could not finalize version info/docstring: {e}")

        choice = Prompt.ask(
            "\nWhere do you want the final patched script?\n"
            "  (1) Overwrite original script\n"
            "  (2) Write to a new path\n",
            choices=["1", "2"],
            show_choices=True,
            console=CONSOLE,
        )

        if choice == "2":
            out_path = Prompt.ask(
                "Enter output path (e.g. my_ontology_patched.py)", console=CONSOLE
            )
        else:
            out_path = ctx.state.original_ogm_script_path

        Path(out_path).write_text(final_src, encoding="utf-8")
        print(
            f"\n====== Success! Patched script written to: {_path_rel_to_akg4pyscf(out_path)} ======"
        )

        # Ask user about cleanup
        keep_files = Prompt.ask(
            f"\n>>> Keep directory '{ctx.state.agent_files_directory}'?",
            choices=["y", "n"],
            show_choices=True,
            console=CONSOLE,
        ).strip()
        if keep_files != "y":
            shutil.rmtree(ctx.state.agent_files_directory, ignore_errors=True)
            print("\n====== Cleaned up temporary files ======")
        else:
            print(
                f"\n====== Review files kept in: {ctx.state.agent_files_directory} ======"
            )

        return End(None)


@dataclass
class FinalizeAcceptedOntology(BaseNode[OntologyGenerationState]):
    """
    Emit the final OGM script for a generated ontology and finalize version info.
    """

    async def run(self, ctx: GraphRunContext[OntologyGenerationState]) -> End:
        print("\n====== Ontology accepted ======")

        if not ctx.state.proposed_ontology:
            print("\n[error] No schema present in state. Cannot finalize.")
            return End(None)

        print("\n====== Converting schema to metamodel for akg.parser... ======")
        final_metamodel = ontology_schema_to_metamodel(ctx.state.proposed_ontology)

        print("\n====== Post-processing metamodel... ======")
        ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(
            final_metamodel
        )

        output_file = f"{ctx.state.proposed_ontology.name.lower()}.py"

        dump_to_py(
            final_metamodel,
            ordered_ontology_data,
            sorted_instances_and_classes,
            "mock_input.ttl",
            output_file,
            fresh_llm_generation=True,
        )

        # finalize version info (strip -dev)
        try:
            src = Path(output_file).read_text(encoding="utf-8")
            mod = cst.parse_module(src)
            ontology_name = ctx.state.proposed_ontology.name

            cur = get_owl_version_info(mod, ontology_name) or "0.0.1"
            try:
                final_ver = finalize_version_info(cur)  # e.g., "0.0.1-dev3" -> "0.0.1"
            except ValueError:
                final_ver = cur

            mod = set_owl_version_info(mod, ontology_name, final_ver)
            Path(output_file).write_text(mod.code, encoding="utf-8")
        except Exception as e:
            print(f"[warn] Could not finalize version/docstring for {output_file}: {e}")

        print(f"\n====== Success! Generated OGM script: {output_file} ======")

        # Ask user about cleanup
        keep_files = Prompt.ask(
            f"\n>>> Keep directory '{ctx.state.agent_files_directory}'?",
            choices=["y", "n"],
            show_choices=True,
            console=CONSOLE,
        ).strip()
        if keep_files != "y":
            shutil.rmtree(ctx.state.agent_files_directory, ignore_errors=True)
            print("\n====== Cleaned up temporary files ======")
        else:
            print(
                f"\n====== Review files kept in: {ctx.state.agent_files_directory} ======"
            )

        return End(None)


# ==========================================================
# ==================== Graph & Entrypoint ==================
# ==========================================================

ontology_agent_graph = Graph(
    nodes=[
        ChooseGenerationOrPatch,
        CollectGenerationRequirements,
        CollectPatchRequirements,
        ValidateUserRequirements,
        GenerateInitialOntologySchema,
        GenerateInitialOntologyPatch,
        ReviewOntologySchema,
        ReviewOntologyPatch,
        ManualRevision,
        AgentRevision,
        FinalizeAcceptedOntology,
        FinalizeAcceptedPatch,
    ]
)

# ==========================================================
# ================== Main Entry Point ======================
# ==========================================================


async def main() -> None:
    """
    Main entrypoint for CLI execution.
    """

    # Create temp directory in current working directory
    tmpdir = Path.cwd() / f"ontology_agent_files_{uuid4().hex[:6]}"
    tmpdir.mkdir(exist_ok=True)  # Create directory (if it doesn't already exist)

    print("\n==================== Ontology Agent ====================")
    print(f"All review files will be stored in: {_path_rel_to_akg4pyscf(tmpdir)}")

    state = OntologyGenerationState(agent_files_directory=tmpdir)
    await ontology_agent_graph.run(ChooseGenerationOrPatch(), state=state)


if __name__ == "__main__":
    ontology_agent_graph.mermaid_save(
        Path("ontology_agent_graph.svg"),
        title="Execution Graph for Ontology Agent",
        direction="TB",
    )
    asyncio.run(main())
