import importlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart

import akg.automated_ontology_generation.ontology_agent as oa


from pydantic_ai import Agent
from akg.automated_ontology_generation.ontology_schema import (
    OntologySchema,
    OntologyPatchSchema,
)
from akg.automated_ontology_generation.ontology_agent import (
    OntologyGenerationState,
)

from conftest import (
    _reload_with_env,
    _mk_patch_props,
    _mk_prop,
    _mk_patch,
    PromptStub,
    arun,
)

# ==========================================================
# ============== Constants & Agent Wiring ==================
# ==========================================================


def test_constants_and_agent_wiring_smoke():
    # constants
    assert oa.MAX_TOOL_LIST == 10
    assert oa.MODEL_NAME == "gpt-5"
    assert getattr(oa.CONSOLE, "width", None) == 200

    # agents & wiring
    assert isinstance(oa.ontology_generation_agent, Agent)
    assert oa.ontology_generation_agent.output_type is OntologySchema
    assert (
        oa.ontology_generation_agent.model_settings.get("parallel_tool_calls") is True
    )

    assert isinstance(oa.ontology_patch_agent, Agent)
    assert oa.ontology_patch_agent.output_type is OntologyPatchSchema
    assert oa.ontology_patch_agent.deps_type is OntologyGenerationState
    assert oa.ontology_patch_agent.model_settings.get("parallel_tool_calls") is True


def test_environment_logfire_configured_when_token_present(_reload_with_env):
    mod, stub = _reload_with_env(
        token="TEST_TOKEN_123",
        api_key="sk-test-xyz",
        stub_openai_model=True,
        stub_dotenv=True,
    )
    # OPENAI_API_KEY captured at import time
    assert mod.OPENAI_API_KEY == "sk-test-xyz"
    # logfire configured & instrumented
    assert stub is not None and stub._configured is True and stub._instrumented is True
    assert stub._configure_args == {"token": "TEST_TOKEN_123", "console": False}


def test_environment_logfire_skipped_when_token_absent(_reload_with_env):
    mod, stub = _reload_with_env(
        token=None,
        api_key=None,
        stub_logfire=True,
        stub_dotenv=True,
        stub_openai_model=True,
    )
    assert mod.OPENAI_API_KEY is None
    assert (
        stub is not None and stub._configured is False and stub._instrumented is False
    )


def test_effort_settings_behavior():
    # None -> only parallel_tool_calls
    s = oa._effort_settings(None)
    assert s == {"parallel_tool_calls": True}

    # "high" -> includes extra_body payload
    s2 = oa._effort_settings("high")
    assert s2["parallel_tool_calls"] is True
    assert s2["extra_body"] == {"reasoning": {"effort": "high"}}

    # "medium" also supported
    s3 = oa._effort_settings("medium")
    assert s3["extra_body"] == {"reasoning": {"effort": "medium"}}


def test_get_class_details_errors_and_limits():
    from pydantic_ai import ModelRetry

    # empty -> ModelRetry
    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(
            original_metamodel=None, proposed_ontology_patch=None
        )
    )
    with pytest.raises(ModelRetry):
        oa.get_class_details(ctx, [])

    # too many
    too_many = list(map(str, range(oa.MAX_TOOL_LIST + 1)))
    with pytest.raises(ModelRetry) as ei:
        oa.get_class_details(ctx, too_many)
    assert str(oa.MAX_TOOL_LIST) in str(ei.value)


def test_get_class_details_mixed_sources_and_priority():
    class DummyClass:
        def __init__(self, name, payload):
            self.name = name
            self._payload = payload

        def model_dump(self, exclude_none=True, exclude_defaults=True):
            # honor signature but ignore flags in this dummy
            return dict(self._payload)

    # Baseline metamodel has "Person" and "AlsoBoth"
    baseline_classes = {
        "Person": DummyClass("Person", {"kind": "baseline", "id": 1}),
        "AlsoBoth": DummyClass("AlsoBoth", {"where": "baseline"}),
    }
    metamodel = SimpleNamespace(classes=baseline_classes)

    # Patch adds "Car" and also "AlsoBoth" (should still prefer BASELINE branch)
    patch_adds = [
        DummyClass("Car", {"kind": "patch", "id": 2}),
        DummyClass("AlsoBoth", {"where": "patch"}),
    ]
    patch = SimpleNamespace(add_classes=patch_adds)

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(
            original_metamodel=metamodel,
            proposed_ontology_patch=patch,
        )
    )

    # Query a mix
    names = ["Person", "Car", "Missing", "AlsoBoth"]
    out_json = oa.get_class_details(ctx, names)
    data = json.loads(out_json)

    # 1) Baseline
    assert data["Person"]["SOURCE"].startswith("BASELINE")
    assert data["Person"]["ALLOWED_ACTION"].startswith("Use extend_classes")
    assert data["Person"]["DETAILS"] == {"kind": "baseline", "id": 1}

    # 2) Patch addition
    assert data["Car"]["SOURCE"].startswith("PATCH_ADDITION")
    assert data["Car"]["ALLOWED_ACTION"].startswith("You can modify")
    assert data["Car"]["DETAILS"] == {"kind": "patch", "id": 2}

    # 3) Not found
    assert data["Missing"]["SOURCE"] == "NOT_FOUND"
    assert "does not exist" in data["Missing"]["ERROR"]

    # 4) If in both baseline and patch, baseline has priority
    assert data["AlsoBoth"]["SOURCE"].startswith("BASELINE")
    assert data["AlsoBoth"]["DETAILS"] == {"where": "baseline"}


def test_get_property_details_errors_and_limits(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    from pydantic_ai import ModelRetry

    ctx = SimpleNamespace(deps=oa.OntologyGenerationState())
    # empty list -> ModelRetry
    with pytest.raises(ModelRetry):
        oa.get_property_details(ctx, [])

    # over limit -> ModelRetry mentioning limit
    names = [f"p{i}" for i in range(oa.MAX_TOOL_LIST + 1)]
    with pytest.raises(ModelRetry) as ei:
        oa.get_property_details(ctx, names)
    assert str(oa.MAX_TOOL_LIST) in str(ei.value)


def test_get_property_details_all_paths_and_priority(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    # baseline properties
    baseline_props = {
        "hasPart": _mk_prop("hasPart", is_object=True, payload={"baseline": "obj"}),
        "givenName": _mk_prop("givenName", is_object=False, payload={"baseline": "dt"}),
        "alsoBoth": _mk_prop("alsoBoth", is_object=True, payload={"wins": "baseline"}),
    }
    metamodel = SimpleNamespace(properties=baseline_props)

    # patch adds props that overlap + unique ones
    patch = _mk_patch(
        obj_props=(
            "hasPartNew",
            "alsoBoth",
        ),  # alsoBoth conflict with baseline -> baseline must win
        dt_props=("givenNameNew",),
    )

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(
            original_metamodel=metamodel, proposed_ontology_patch=patch
        )
    )

    out = json.loads(
        oa.get_property_details(
            ctx,
            [
                "hasPart",
                "givenName",
                "missing",
                "hasPartNew",
                "givenNameNew",
                "alsoBoth",
            ],
        )
    )

    # Baseline object
    assert out["hasPart"]["SOURCE"].startswith("BASELINE")
    assert out["hasPart"]["PROPERTY_TYPE"] == "object_property"
    assert out["hasPart"]["DETAILS"] == {"baseline": "obj"}

    # Baseline datatype
    assert out["givenName"]["SOURCE"].startswith("BASELINE")
    assert out["givenName"]["PROPERTY_TYPE"] == "datatype_property"
    assert out["givenName"]["DETAILS"] == {"baseline": "dt"}

    # NOT_FOUND
    assert out["missing"]["SOURCE"] == "NOT_FOUND"
    assert "does not exist" in out["missing"]["ERROR"]

    # Patch object property
    assert out["hasPartNew"]["SOURCE"].startswith(
        "PATCH_ADDITION - YOU ARE ADDING THIS OBJECT PROPERTY"
    )
    assert out["hasPartNew"]["PROPERTY_TYPE"] == "object_property"
    assert out["hasPartNew"]["DETAILS"] == {"source": "patch_obj"}

    # Patch datatype property
    assert out["givenNameNew"]["SOURCE"].startswith(
        "PATCH_ADDITION - YOU ARE ADDING THIS DATATYPE PROPERTY"
    )
    assert out["givenNameNew"]["PROPERTY_TYPE"] == "datatype_property"
    assert out["givenNameNew"]["DETAILS"] == {"source": "patch_dt"}

    # Priority: baseline beats patch if the name exists in both
    assert out["alsoBoth"]["SOURCE"].startswith("BASELINE")
    assert out["alsoBoth"]["DETAILS"] == {"wins": "baseline"}


def test_validate_patch_no_patch_or_no_baseline(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )
    from pydantic_ai import ModelRetry

    ctx = SimpleNamespace(deps=oa.OntologyGenerationState(original_metamodel=None))
    with pytest.raises(ModelRetry):
        oa.validate_patch(ctx, None)

    # patch present but missing baseline -> ModelRetry
    ctx = SimpleNamespace(deps=oa.OntologyGenerationState(original_metamodel=None))
    with pytest.raises(ModelRetry):
        oa.validate_patch(ctx, _mk_patch())


def test_validate_patch_namespace_by_python_name_and_valid(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    # baseline ontologies with matching python_name
    ontA = SimpleNamespace(python_name="Chem")
    base = SimpleNamespace(ontologies={"http://ex#chem": ontA})

    # patch content
    patch = _mk_patch(
        add_classes=("A", "B"),
        obj_props=("relatesTo",),
        dt_props=("givenName",),
        extends=(("Person", ["relatesTo"], ["givenName"]),),
    )

    # stub apply_ontology_patch_with_validation -> (patched, [], [])
    calls = {}

    def fake_apply(mm, p, iri):
        calls["apply"] = (mm, p, iri)
        return "patched", [], []

    def fake_post(mm):
        calls["post"] = True
        return ("ordered", "sorted")

    setattr(oa, "apply_ontology_patch_with_validation", fake_apply)
    setattr(oa, "post_process_metamodel", fake_post)

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(original_metamodel=base, ontology_name="Chem")
    )
    rep = json.loads(oa.validate_patch(ctx, patch))

    # Namespace picked by python_name
    assert calls["apply"][2] == "http://ex#chem"
    # VALID: no errors, no warnings, no postproc error
    assert rep["status"] == "VALID"
    assert rep["errors"] == []
    assert rep["post_processing_error"] is None
    assert rep["summary"] == {"error_count": 0, "can_use_patch_as_output": True}
    # preview includes counts & names
    assert set(rep["preview"]["adds"]["classes"]) == {"A", "B"}
    assert rep["preview"]["adds"]["object_properties"] == ["relatesTo"]
    assert rep["preview"]["adds"]["datatype_properties"] == ["givenName"]
    assert rep["preview"]["properties_added_to_existing_classes"] == {"Person": 2}


def test_validate_patch_single_ontology_fallback_and_postproc_raises(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    base = SimpleNamespace(
        ontologies={"http://only#": SimpleNamespace(python_name=None)}
    )

    patch = _mk_patch(add_classes=("C",), obj_props=("p1",), dt_props=())

    def fake_apply(mm, p, iri):
        return "patched", [], []  # no errors/warnings

    def fake_post(mm):
        raise RuntimeError("boom in post")

    setattr(oa, "apply_ontology_patch_with_validation", fake_apply)
    setattr(oa, "post_process_metamodel", fake_post)

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(original_metamodel=base, ontology_name=None)
    )
    rep = json.loads(oa.validate_patch(ctx, patch))

    # Fallback selected the only IRI
    # (we can't see it directly but the branch was executed; we can still assert status & postproc error)
    assert rep["status"] == "INVALID"
    assert rep["post_processing_error"] == "boom in post"
    assert rep["summary"]["can_use_patch_as_output"] is False


def test_validate_patch_ambiguous_namespace_raises(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    base = SimpleNamespace(
        ontologies={
            "iri:one": SimpleNamespace(python_name="X"),
            "iri:two": SimpleNamespace(python_name="Y"),
        }
    )
    patch = _mk_patch()

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(original_metamodel=base, ontology_name=None)
    )
    with pytest.raises(ValueError):
        oa.validate_patch(ctx, patch)


def test_validate_patch_invalid_due_to_errors_skips_postproc(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    base = SimpleNamespace(ontologies={"iri:only": SimpleNamespace(python_name="P")})
    patch = _mk_patch()

    called = {"post": False}

    def fake_apply(mm, p, iri):
        return "patched", ["E1", "E2"], []  # errors present

    def fake_post(mm):
        called["post"] = True

    setattr(oa, "apply_ontology_patch_with_validation", fake_apply)
    setattr(oa, "post_process_metamodel", fake_post)

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(original_metamodel=base, ontology_name="P")
    )
    rep = json.loads(oa.validate_patch(ctx, patch))

    assert rep["status"] == "INVALID"
    assert rep["errors"] == ["E1", "E2"]
    assert rep["summary"]["error_count"] == 2
    assert (
        called["post"] is False
    )  # post-processing should not be called when errors exist


def test_validate_patch_warnings_make_invalid(_reload_with_env):
    oa, _ = _reload_with_env(
        token=None, api_key=None, stub_openai_model=True, stub_dotenv=True
    )

    base = SimpleNamespace(ontologies={"iri:only": SimpleNamespace(python_name="P")})
    patch = _mk_patch()

    def fake_apply(mm, p, iri):
        return "patched", [], ["W1", "W2"]  # warnings only

    def fake_post(mm):
        return ("ordered", "sorted")

    setattr(oa, "apply_ontology_patch_with_validation", fake_apply)
    setattr(oa, "post_process_metamodel", fake_post)

    ctx = SimpleNamespace(
        deps=oa.OntologyGenerationState(original_metamodel=base, ontology_name="P")
    )
    rep = json.loads(oa.validate_patch(ctx, patch))

    # warnings turn status INVALID and appear in errors array
    assert rep["status"] == "INVALID"
    assert rep["errors"] == ["W1", "W2"]
    assert rep["summary"]["error_count"] == 2
    # can_use_patch_as_output is True (no errors and postproc ok), but status is INVALID due to warnings per contract
    assert rep["summary"]["can_use_patch_as_output"] is True


# ==========================================================
# ==================== Graph Nodes =========================
# ==========================================================


def test_choose_generation_or_patch_prompts_generate_then_medium(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    stub = PromptStub(["generate", "medium"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)

    state = oa.OntologyGenerationState(mode=None, reasoning_effort=None)
    ctx = SimpleNamespace(state=state)

    node = oa.ChooseGenerationOrPatch()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.CollectGenerationRequirements)
    assert state.mode == "generate"
    assert state.reasoning_effort == "medium"
    assert len(stub.calls) == 2


def test_choose_generation_or_patch_prompts_patch_then_high(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    stub = PromptStub(["patch", "high"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)

    state = oa.OntologyGenerationState(mode=None, reasoning_effort=None)
    ctx = SimpleNamespace(state=state)

    node = oa.ChooseGenerationOrPatch()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.CollectPatchRequirements)
    assert state.mode == "patch"
    assert state.reasoning_effort == "high"
    assert len(stub.calls) == 2


def test_choose_generation_or_patch_skips_prompts_when_already_set(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Make Prompt.ask crash if called—ensures no prompt calls when already set
    def _no_call(*_a, **_k):
        raise AssertionError("Prompt.ask should not be called")

    monkeypatch.setattr(oa.Prompt, "ask", _no_call)

    state = oa.OntologyGenerationState(mode="generate", reasoning_effort="high")
    ctx = SimpleNamespace(state=state)

    node = oa.ChooseGenerationOrPatch()
    nxt = arun(node.run(ctx))
    assert isinstance(nxt, oa.CollectGenerationRequirements)


# ---------------- CollectPatchRequirements ----------------


def test_collect_patch_requirements_precondition_raises_outside_patch(_reload_with_env):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    node = oa.CollectPatchRequirements()
    ctx = SimpleNamespace(state=oa.OntologyGenerationState(mode="generate"))

    with pytest.raises(ValueError):
        arun(node.run(ctx))


def test_collect_patch_requirements_analysis_failure_reprompts(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    # 1) ask for script path -> "bad.py"
    stub = PromptStub(["bad.py"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)
    monkeypatch.setattr(
        oa,
        "list_ogm_ontologies",
        lambda _p: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    ctx = SimpleNamespace(state=oa.OntologyGenerationState(mode="patch"))
    node = oa.CollectPatchRequirements()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.CollectPatchRequirements)
    # path reset on failure
    assert ctx.state.original_ogm_script_path is None


def test_collect_patch_requirements_no_candidates_reprompts(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    stub = PromptStub(["empty.py"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)
    monkeypatch.setattr(oa, "list_ogm_ontologies", lambda _p: [])

    ctx = SimpleNamespace(state=oa.OntologyGenerationState(mode="patch"))
    node = oa.CollectPatchRequirements()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.CollectPatchRequirements)
    assert ctx.state.original_ogm_script_path is None


def test_collect_patch_requirements_single_candidate_and_prompt_from_file(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    # answers:
    #   ogm path,
    #   (no choice prompt because only 1 candidate),
    #   "y" to load prompt from file,
    #   prompt file path,
    #   input files
    stub = PromptStub(["script.py", "y", "prompt.txt", "a.txt, b.txt"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)
    monkeypatch.setattr(oa, "list_ogm_ontologies", lambda _p: ["ChemOntology"])

    # Merge function should be called with ([], ["a.txt", "b.txt"])
    def merge_unique_paths(existing, new):
        assert existing == []
        assert new == ["a.txt", "b.txt"]
        return new

    monkeypatch.setattr(oa, "merge_unique_paths", merge_unique_paths)

    ctx = SimpleNamespace(state=oa.OntologyGenerationState(mode="patch"))
    node = oa.CollectPatchRequirements()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.ValidateUserRequirements)
    assert ctx.state.original_ogm_script_path == "script.py"
    assert ctx.state.ontology_name == "ChemOntology"
    assert ctx.state.prompt_file_path == "prompt.txt"
    assert ctx.state.user_prompt is None
    assert ctx.state.input_file_paths == ["a.txt", "b.txt"]


def test_collect_patch_requirements_multi_candidate_direct_prompt_and_more_files(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    # answers:
    #   ogm path,
    #   choose ontology "Bio",
    #   "n" (enter prompt inline),
    #   inline prompt,
    #   add'l files
    stub = PromptStub(["script2.py", "Bio", "n", "please patch this", " , c.txt ,, "])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)
    monkeypatch.setattr(oa, "list_ogm_ontologies", lambda _p: ["Chem", "Bio"])

    def merge_unique_paths(existing, new):
        assert existing == ["x.txt"]
        assert new == ["c.txt"]
        return existing + new

    monkeypatch.setattr(oa, "merge_unique_paths", merge_unique_paths)

    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="patch", input_file_paths=["x.txt"])
    )
    node = oa.CollectPatchRequirements()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.ValidateUserRequirements)
    assert ctx.state.ontology_name == "Bio"
    assert ctx.state.user_prompt == "please patch this"
    assert ctx.state.input_file_paths == ["x.txt", "c.txt"]


# ---------------- CollectGenerationRequirements ----------------


def test_collect_generation_requirements_precondition_raises_outside_generate(
    _reload_with_env,
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    node = oa.CollectGenerationRequirements()
    ctx = SimpleNamespace(state=oa.OntologyGenerationState(mode="patch"))
    with pytest.raises(ValueError):
        arun(node.run(ctx))


def test_collect_generation_requirements_prompt_from_file_then_name_domain_files(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # answers:
    #   "y" (load prompt from file) -> "pf.txt"
    #   name, domain
    #   input files
    stub = PromptStub(["y", "pf.txt", "MyOnt", "Chemistry", "d1.csv, d2.csv"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)

    def merge_unique_paths(existing, new):
        assert existing == []
        assert new == ["d1.csv", "d2.csv"]
        return new

    monkeypatch.setattr(oa, "merge_unique_paths", merge_unique_paths)

    ctx = SimpleNamespace(state=oa.OntologyGenerationState(mode="generate"))
    node = oa.CollectGenerationRequirements()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.ValidateUserRequirements)
    assert ctx.state.prompt_file_path == "pf.txt"
    assert ctx.state.ontology_name == "MyOnt"
    assert ctx.state.ontology_domain == "Chemistry"
    assert ctx.state.input_file_paths == ["d1.csv", "d2.csv"]


def test_collect_generation_requirements_inline_prompt_existing_files(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    # If user_prompt already present, skip first block
    # Name & domain will be asked (None), then additional files asked with existing present
    stub = PromptStub(["NewName", "Finance", "extra1.txt"])
    monkeypatch.setattr(oa.Prompt, "ask", stub.ask)

    def merge_unique_paths(existing, new):
        assert existing == ["base.txt"]
        assert new == ["extra1.txt"]
        return existing + new

    monkeypatch.setattr(oa, "merge_unique_paths", merge_unique_paths)

    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="generate", user_prompt="pre", input_file_paths=["base.txt"]
        )
    )
    node = oa.CollectGenerationRequirements()
    nxt = arun(node.run(ctx))

    assert isinstance(nxt, oa.ValidateUserRequirements)
    assert ctx.state.user_prompt == "pre"
    assert ctx.state.ontology_name == "NewName"
    assert ctx.state.ontology_domain == "Finance"
    assert ctx.state.input_file_paths == ["base.txt", "extra1.txt"]


# ---------------- ValidateUserRequirements ----------------


def test_validate_user_requirements_prompt_file_unreadable_returns_to_mode(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Force Path.read_text to raise
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("cant read")),
    )

    # generate mode
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="generate", prompt_file_path="nope.txt")
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectGenerationRequirements)
    assert ctx.state.user_prompt is None

    # patch mode
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="patch", prompt_file_path="nope2.txt")
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectPatchRequirements)
    assert ctx.state.user_prompt is None


def test_validate_user_requirements_prompt_file_empty_returns_to_mode(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: "   ")

    # generate
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="generate", prompt_file_path="empty.txt")
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectGenerationRequirements)

    # patch
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="patch", prompt_file_path="empty2.txt")
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectPatchRequirements)


def test_validate_user_requirements_missing_files_reenter_on_n_and_continue_on_y(
    _reload_with_env, monkeypatch, tmp_path
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Create existing files and some missing
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("x")
    f2.write_text("y")
    missing1 = str(tmp_path / "nope1.txt")
    missing2 = str(tmp_path / "nope2.txt")

    # First: user says 'n' (re-enter) in generate mode
    stub1 = PromptStub(["n"])
    monkeypatch.setattr(oa.Prompt, "ask", stub1.ask)
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="generate", input_file_paths=[str(f1), missing1, str(f2), missing2]
        )
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectGenerationRequirements)
    # list is filtered immediately (existing retained, missing removed later if proceed 'y')
    assert set(ctx.state.input_file_paths) == {str(f1), str(f2)}

    # Second: user says 'y' (drop missing and proceed) in patch mode → continue flow
    stub2 = PromptStub(["y"])
    monkeypatch.setattr(oa.Prompt, "ask", stub2.ask)
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="patch",
            original_ogm_script_path="script.py",
            ontology_name="Ont",
            input_file_paths=[str(f1), missing1, str(f2), missing2],
        )
    )
    # Need find_ogm_ontology to succeed for continuation
    monkeypatch.setattr(oa, "find_ogm_ontology", lambda *_a, **_k: "MM")
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.GenerateInitialOntologyPatch)


def test_validate_user_requirements_generate_name_hygiene_invalid_identifier_and_keyword(
    _reload_with_env,
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # invalid identifier
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="generate", ontology_name="123abc")
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectGenerationRequirements)
    assert ctx.state.ontology_name is None

    # keyword
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(mode="generate", ontology_name="class")
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectGenerationRequirements)
    assert ctx.state.ontology_name is None


def test_validate_user_requirements_patch_requires_path_and_name(_reload_with_env):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # missing path
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="patch", ontology_name="X", original_ogm_script_path=None
        )
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectPatchRequirements)

    # missing name
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="patch", ontology_name=None, original_ogm_script_path="s.py"
        )
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectPatchRequirements)


def test_validate_user_requirements_patch_find_ogm_success_and_failure(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Success path
    monkeypatch.setattr(oa, "find_ogm_ontology", lambda *_a, **_k: "META")
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="patch", original_ogm_script_path="s.py", ontology_name="Ont"
        )
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.GenerateInitialOntologyPatch)
    assert ctx.state.original_metamodel == "META"

    # Failure path -> resets and reprompt
    def _boom(*_a, **_k):
        raise RuntimeError("explode")

    monkeypatch.setattr(oa, "find_ogm_ontology", _boom)
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="patch", original_ogm_script_path="s.py", ontology_name="Ont"
        )
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.CollectPatchRequirements)
    assert (
        ctx.state.original_ogm_script_path is None and ctx.state.ontology_name is None
    )


def test_validate_user_requirements_generate_success_goes_to_generate_node(
    _reload_with_env,
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    # Clean happy path for generation
    ctx = SimpleNamespace(
        state=oa.OntologyGenerationState(
            mode="generate", user_prompt="ok", ontology_name="GoodName"
        )
    )
    nxt = arun(oa.ValidateUserRequirements().run(ctx))
    assert isinstance(nxt, oa.GenerateInitialOntologySchema)


def test_generate_initial_ontology_schema_precondition_raises(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    state = oa.OntologyGenerationState()
    state.mode = "patch"  # wrong mode

    ctx = type("Ctx", (), {"state": state})()
    node = oa.GenerateInitialOntologySchema()

    with pytest.raises(ValueError):
        arun(node.run(ctx))


def test_generate_initial_ontology_schema_calls_agent_and_records_state_with_effort(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # stub builders & agent
    captured = {}

    def fake_build(prompt, files, name, domain):
        captured["build_args"] = (prompt, files, name, domain)
        return [{"role": "user", "content": "hi"}]

    class DummyResult:
        def __init__(self):
            self.output = {"schema": "OK"}

        def all_messages(self):
            return ["m1", "m2"]

    async def fake_run(user_messages, *, model_settings):
        captured["run_args"] = {
            "user_messages": user_messages,
            "model_settings": model_settings,
        }
        return DummyResult()

    monkeypatch.setattr(oa, "build_generation_messages", fake_build, raising=True)
    monkeypatch.setattr(oa.ontology_generation_agent, "run", fake_run, raising=True)

    # set state
    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.reasoning_effort = "high"
    state.user_prompt = "please"
    state.input_file_paths = ["a.txt", "b.csv"]
    state.ontology_name = "MyOnt"
    state.ontology_domain = "chem"

    ctx = type("Ctx", (), {"state": state})()
    node = oa.GenerateInitialOntologySchema()

    nxt = arun(node.run(ctx))

    # next node type
    assert isinstance(nxt, oa.ReviewOntologySchema)

    # builder args
    assert captured["build_args"] == ("please", ["a.txt", "b.csv"], "MyOnt", "chem")

    # model settings include reasoning effort
    assert captured["run_args"]["model_settings"] == {
        "parallel_tool_calls": True,
        "extra_body": {"reasoning": {"effort": "high"}},
    }

    # user messages flowed through
    assert captured["run_args"]["user_messages"] == [{"role": "user", "content": "hi"}]

    # state updated
    assert state.proposed_ontology == {"schema": "OK"}
    assert state.agent_message_history == ["m1", "m2"]


def test_generate_initial_ontology_schema_no_effort_uses_parallel_only(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    monkeypatch.setattr(
        oa, "build_generation_messages", lambda *a, **k: ["msg"], raising=True
    )

    class DummyResult:
        def __init__(self):
            self.output = {"ok": True}

        def all_messages(self):
            return ["x"]

    seen = {}

    async def fake_run(user_messages, *, model_settings):
        seen["model_settings"] = model_settings
        return DummyResult()

    monkeypatch.setattr(oa.ontology_generation_agent, "run", fake_run, raising=True)

    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.reasoning_effort = None
    state.user_prompt = "p"

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.GenerateInitialOntologySchema().run(ctx))

    assert isinstance(nxt, oa.ReviewOntologySchema)
    # only parallel flag
    assert seen["model_settings"] == {"parallel_tool_calls": True}


def test_generate_initial_ontology_patch_precondition_raises(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    state = oa.OntologyGenerationState()
    state.mode = "generate"  # wrong mode
    ctx = type("Ctx", (), {"state": state})()

    with pytest.raises(ValueError):
        arun(oa.GenerateInitialOntologyPatch().run(ctx))


def test_generate_initial_ontology_patch_calls_agent_and_records_state_with_effort_and_deps(
    _reload_with_env, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # stub builder & agent
    captured = {}

    def fake_build(prompt, files, name, metamodel):
        captured["build"] = (prompt, files, name, metamodel)
        return [{"role": "user", "content": "patch pls"}]

    class DummyResult:
        def __init__(self):
            self.output = {"patch": "OK"}

        def all_messages(self):
            return ["pm1", "pm2"]

    async def fake_run(user_messages, *, model_settings, deps):
        captured["run"] = {
            "um": user_messages,
            "settings": model_settings,
            "deps_is": deps,
        }
        return DummyResult()

    monkeypatch.setattr(oa, "build_patch_messages", fake_build, raising=True)
    monkeypatch.setattr(oa.ontology_patch_agent, "run", fake_run, raising=True)

    # state
    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.reasoning_effort = "medium"
    state.user_prompt = "some prompt"
    state.input_file_paths = ["f1"]
    state.ontology_name = "ExistingOnt"
    state.original_metamodel = {"fake": "metamodel"}

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.GenerateInitialOntologyPatch().run(ctx))

    # next node type
    assert isinstance(nxt, oa.ReviewOntologyPatch)

    # build invoked with inputs
    assert captured["build"] == (
        "some prompt",
        ["f1"],
        "ExistingOnt",
        {"fake": "metamodel"},
    )
    # settings include effort
    assert captured["run"]["settings"] == {
        "parallel_tool_calls": True,
        "extra_body": {"reasoning": {"effort": "medium"}},
    }
    # deps is the same state object
    assert captured["run"]["deps_is"] is state

    # state updated
    assert state.proposed_ontology_patch == {"patch": "OK"}
    assert state.agent_message_history == ["pm1", "pm2"]


# ---------------- ReviewOntologySchema ----------------


def test_review_schema_max_iterations_exceeded_returns_finalize(
    _reload_with_env, monkeypatch, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.max_review_iterations = 1
    state.current_review_iteration = 1  # will become 2 (> max)
    state.proposed_ontology = {"irrelevant": True}

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologySchema().run(ctx))

    assert isinstance(nxt, oa.FinalizeAcceptedOntology)
    out = capsys.readouterr().out
    assert "Maximum review iterations" in out
    assert "Accepting current schema" in out


def test_review_schema_no_schema_returns_agent_revision(
    _reload_with_env, monkeypatch, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.current_review_iteration = 0
    state.max_review_iterations = 3
    state.proposed_ontology = None

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologySchema().run(ctx))

    assert isinstance(nxt, oa.AgentRevision)
    out = capsys.readouterr().out
    assert "[error] No schema to review" in out


def test_review_schema_last_iteration_branch_manual_edit(
    _reload_with_env, monkeypatch, tmp_path, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # make it "last allowed review session"
    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.max_review_iterations = 2
    state.current_review_iteration = 1  # increments to 2
    state.proposed_ontology = {"x": 1}

    # stub output_generation_review to avoid filesystem and to control paths
    def fake_output(schema, iteration, rpath, ppath, spath):
        return (
            tmp_path / "review.json",
            tmp_path / "pretty.txt",
            tmp_path / "preview.py",
        )

    monkeypatch.setattr(oa, "output_generation_review", fake_output, raising=True)
    # paths displayed are via helper; just identity-str them
    monkeypatch.setattr(oa, "_path_rel_to_akg4pyscf", lambda p: str(p), raising=True)

    # choose "e" to hit ManualRevision branch
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "e", raising=False)

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologySchema().run(ctx))

    assert isinstance(nxt, oa.ManualRevision)
    out = capsys.readouterr().out
    assert "REVIEW ITERATION 2 (last allowed review session!)" in out
    # ensure file paths were reported in prints
    assert "review.json" in out
    assert "pretty.txt" in out
    assert "preview.py" in out


def test_review_schema_action_n_agent_revision(_reload_with_env, monkeypatch):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.max_review_iterations = 3
    state.current_review_iteration = 0
    state.proposed_ontology = {"ok": 1}

    # stub file writer
    monkeypatch.setattr(
        oa,
        "output_generation_review",
        lambda *a, **k: ("rev.json", "pretty.txt", "prev.py"),
        raising=True,
    )
    monkeypatch.setattr(oa, "_path_rel_to_akg4pyscf", lambda p: p, raising=True)
    # choose "n"
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "n", raising=False)

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologySchema().run(ctx))

    assert isinstance(nxt, oa.AgentRevision)


def test_review_schema_action_a_finalize(_reload_with_env, monkeypatch):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.max_review_iterations = 5
    state.current_review_iteration = 2
    state.proposed_ontology = {"ok": 1}

    monkeypatch.setattr(
        oa,
        "output_generation_review",
        lambda *a, **k: ("rev.json", "pretty.txt", "prev.py"),
        raising=True,
    )
    monkeypatch.setattr(oa, "_path_rel_to_akg4pyscf", lambda p: p, raising=True)
    # choose "a"
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "a", raising=False)

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologySchema().run(ctx))

    assert isinstance(nxt, oa.FinalizeAcceptedOntology)


# ----------------------- ReviewOntologyPatch -----------------------


def test_review_patch_max_iterations_exceeded_returns_finalize(
    _reload_with_env, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.max_review_iterations = 1
    state.current_review_iteration = 1  # will increment to 2 (> max)
    state.proposed_ontology_patch = {"exists": True}

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologyPatch().run(ctx))

    assert isinstance(nxt, oa.FinalizeAcceptedPatch)
    out = capsys.readouterr().out
    assert "Maximum review iterations (1)" in out
    assert "Accepting current patch" in out


def test_review_patch_no_patch_returns_agent_revision(_reload_with_env, capsys):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.current_review_iteration = 0
    state.max_review_iterations = 3
    state.proposed_ontology_patch = None

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologyPatch().run(ctx))

    assert isinstance(nxt, oa.AgentRevision)
    out = capsys.readouterr().out
    assert "[error] No patch to review" in out


def test_review_patch_last_iteration_manual_edit_branch_sets_current_source(
    _reload_with_env, monkeypatch, tmp_path, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Prepare state and original code file
    original = tmp_path / "orig_ogm.py"
    original.write_text("class X:\n    pass\n", encoding="utf-8")

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.max_review_iterations = 2
    state.current_review_iteration = 1  # increments to 2 (last allowed)
    state.proposed_ontology_patch = {"ok": True}
    state.ontology_name = "SomeOnt"
    state.original_metamodel = {"fake": "mm"}
    state.original_ogm_script_path = str(original)

    # Stub review outputs; include script_file and patch_code
    review_file = tmp_path / "review.json"
    pretty_file = tmp_path / "pretty.txt"
    script_file = tmp_path / "preview.py"
    patch_code = "# patched code\n"

    def fake_output_patch_review(
        patch_schema, iteration, name, mm, rpath, ppath, spath, old_code
    ):
        return review_file, pretty_file, script_file, patch_code

    monkeypatch.setattr(
        oa, "output_patch_review", fake_output_patch_review, raising=True
    )
    monkeypatch.setattr(oa, "_path_rel_to_akg4pyscf", lambda p: str(p), raising=True)
    # Choose 'e' to go to ManualRevision
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "e", raising=False)

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologyPatch().run(ctx))

    assert isinstance(nxt, oa.ManualRevision)
    assert Path(nxt.json_path) == review_file
    # patch_code propagated to state
    assert state.current_source_code == patch_code

    out = capsys.readouterr().out
    assert f"REVIEW ITERATION 2 (last allowed review session!)" in out
    assert str(review_file) in out
    assert str(pretty_file) in out
    assert str(script_file) in out


def test_review_patch_action_n_without_script_preview(
    _reload_with_env, monkeypatch, tmp_path, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    original = tmp_path / "orig.py"
    original.write_text("print('hello')\n", encoding="utf-8")

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.max_review_iterations = 5
    state.current_review_iteration = 0
    state.proposed_ontology_patch = {"ok": True}
    state.ontology_name = "Ont"
    state.original_metamodel = {"fake": "mm"}
    state.original_ogm_script_path = str(original)

    # Return script_file=None and patch_code=None
    def fake_output_patch_review(*a, **k):
        return (tmp_path / "rev.json"), (tmp_path / "pretty.txt"), None, None

    monkeypatch.setattr(
        oa, "output_patch_review", fake_output_patch_review, raising=True
    )
    monkeypatch.setattr(oa, "_path_rel_to_akg4pyscf", lambda p: str(p), raising=True)
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "n", raising=False)

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologyPatch().run(ctx))

    assert isinstance(nxt, oa.AgentRevision)
    # current_source_code unchanged
    assert state.current_source_code is None

    out = capsys.readouterr().out
    assert "(No script preview available this round" in out


def test_review_patch_action_a_finalize(_reload_with_env, monkeypatch, tmp_path):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    original = tmp_path / "orig2.py"
    original.write_text("x=1\n", encoding="utf-8")

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.max_review_iterations = 5
    state.current_review_iteration = 1
    state.proposed_ontology_patch = {"ok": True}
    state.ontology_name = "Ont"
    state.original_metamodel = {"fake": "mm"}
    state.original_ogm_script_path = str(original)

    monkeypatch.setattr(
        oa,
        "output_patch_review",
        lambda *a, **k: (
            tmp_path / "r.json",
            tmp_path / "p.txt",
            tmp_path / "s.py",
            "#code",
        ),
        raising=True,
    )
    monkeypatch.setattr(oa, "_path_rel_to_akg4pyscf", lambda p: str(p), raising=True)
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "a", raising=False)

    ctx = type("Ctx", (), {"state": state})()
    nxt = arun(oa.ReviewOntologyPatch().run(ctx))

    assert isinstance(nxt, oa.FinalizeAcceptedPatch)


# ----------------------- ManualRevision -----------------------


def test_manual_revision_read_error_routes_back_to_mode(
    _reload_with_env, monkeypatch, capsys, tmp_path
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # patch mode case
    state = oa.OntologyGenerationState()
    state.mode = "patch"
    ctx = type("Ctx", (), {"state": state})()

    # Non-existent file
    target = tmp_path / "missing.json"

    # Don't block waiting; just return DONE
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "DONE", raising=False)

    nxt = arun(oa.ManualRevision(target).run(ctx))
    assert isinstance(nxt, oa.ReviewOntologyPatch)
    out = capsys.readouterr().out
    assert "Could not read edited JSON" in out

    # generate mode case
    state2 = oa.OntologyGenerationState()
    state2.mode = "generate"
    ctx2 = type("Ctx", (), {"state": state2})()
    nxt2 = arun(oa.ManualRevision(target).run(ctx2))
    assert isinstance(nxt2, oa.ReviewOntologySchema)


def test_manual_revision_validation_error_routes_back_to_mode(
    _reload_with_env, monkeypatch, capsys, tmp_path
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    f = tmp_path / "bad.json"
    f.write_text("not json at all", encoding="utf-8")

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    ctx = type("Ctx", (), {"state": state})()

    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "DONE", raising=False)

    nxt = arun(oa.ManualRevision(f).run(ctx))
    assert isinstance(nxt, oa.ReviewOntologyPatch)
    out = capsys.readouterr().out
    assert "Edited JSON failed validation" in out


def test_manual_revision_success_patch_updates_state_and_history(
    _reload_with_env, monkeypatch, tmp_path, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Build a valid patch JSON by using the model itself
    valid_patch = oa.OntologyPatchSchema()
    text = valid_patch.model_dump_json()

    f = tmp_path / "patch.json"
    f.write_text(text, encoding="utf-8")

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.agent_message_history = [
        ModelResponse(parts=[ToolCallPart(tool_name="final_result", args="old")])
    ]

    ctx = type("Ctx", (), {"state": state})()

    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "DONE", raising=False)

    nxt = arun(oa.ManualRevision(f).run(ctx))

    # returns to ReviewOntologyPatch
    assert isinstance(nxt, oa.ReviewOntologyPatch)
    # state updated
    assert state.proposed_ontology_patch == oa.OntologyPatchSchema.model_validate_json(
        text
    )

    # history's final_result got updated
    mr = state.agent_message_history[0]
    assert isinstance(mr, ModelResponse)
    parts = mr.parts
    assert any(
        isinstance(p, ToolCallPart) and p.tool_name == "final_result" and p.args == text
        for p in parts
    )

    out = capsys.readouterr().out
    assert "Successfully reloaded and validated the edited patch" in out


def test_manual_revision_success_generate_updates_state_and_history(
    _reload_with_env, monkeypatch, tmp_path, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # The text we "edit" into the JSON file
    text = json.dumps({"name": "SchemaForTest"})

    f = tmp_path / "schema.json"
    f.write_text(text, encoding="utf-8")

    # Minimal state for the node
    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.agent_message_history = [
        ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args="old_schema_json")]
        )
    ]
    ctx = SimpleNamespace(state=state)

    # Stub Prompt.ask -> simulate the user typing DONE
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "DONE", raising=False)

    # Stub OntologySchema.model_validate_json to avoid real (strict) validation.
    # Return an object that offers model_dump_json() so history rewriting works.
    class _FakeSchema:
        def __init__(self, s):
            self._s = s

        def model_dump_json(self):
            return self._s

    monkeypatch.setattr(
        oa.OntologySchema, "model_validate_json", staticmethod(lambda s: _FakeSchema(s))
    )

    # Run the node
    nxt = arun(oa.ManualRevision(f).run(ctx))

    # We should return to the ReviewOntologySchema node
    assert isinstance(nxt, oa.ReviewOntologySchema)

    # State was updated with the object returned by our stub
    assert isinstance(state.proposed_ontology, _FakeSchema)
    assert state.proposed_ontology.model_dump_json() == text

    # The last final_result ToolCallPart was rewritten with the edited JSON
    mr = state.agent_message_history[0]
    assert any(
        isinstance(p, ToolCallPart) and p.tool_name == "final_result" and p.args == text
        for p in mr.parts
    )

    # And we printed the success message
    out = capsys.readouterr().out
    assert "Successfully reloaded and validated the edited schema" in out


def test_manual_revision_success_no_final_result_in_history_does_not_crash(
    _reload_with_env, monkeypatch, tmp_path
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Valid patch JSON
    text = oa.OntologyPatchSchema().model_dump_json()
    f = tmp_path / "ok.json"
    f.write_text(text, encoding="utf-8")

    state = oa.OntologyGenerationState()
    state.mode = "patch"
    # history without a final_result tool call
    state.agent_message_history = [
        ModelResponse(parts=[ToolCallPart(tool_name="something_else", args="x")])
    ]

    ctx = type("Ctx", (), {"state": state})()

    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: "DONE", raising=False)

    nxt = arun(oa.ManualRevision(f).run(ctx))

    assert isinstance(nxt, oa.ReviewOntologyPatch)
    # No exception, but args not changed to text for any part named final_result (since none exist)
    mr = state.agent_message_history[0]
    assert all(
        not (
            isinstance(p, ToolCallPart)
            and p.tool_name == "final_result"
            and p.args == text
        )
        for p in mr.parts
    )


def test_agent_revision_generate_loops_and_refines(
    _reload_with_env, monkeypatch, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # -- Arrange state
    state = oa.OntologyGenerationState()
    state.mode = "generate"
    state.reasoning_effort = "high"
    state.agent_message_history = ["h0"]
    ctx = SimpleNamespace(state=state)

    # Prompt: first blank (to trigger loop), then actual feedback
    feedbacks = iter(["", "please improve naming"])
    monkeypatch.setattr(
        oa.Prompt, "ask", lambda *a, **k: next(feedbacks), raising=False
    )

    # Stub the generation agent
    calls = {}

    async def fake_run(prompt, **kwargs):
        calls["prompt"] = prompt
        calls["kwargs"] = kwargs

        class R:
            output = "NEW_SCHEMA_OBJ"

            def all_messages(self):
                return ["h1"]

        return R()

    monkeypatch.setattr(oa.ontology_generation_agent, "run", fake_run)

    # -- Act
    nxt = arun(oa.AgentRevision().run(ctx))

    # -- Assert: loop warning printed, success message printed
    out = capsys.readouterr().out
    assert "No feedback provided" in out
    assert "Schema refinement complete" in out

    # Next node
    assert isinstance(nxt, oa.ReviewOntologySchema)

    # Prompt composed correctly
    expected_prompt = (
        oa.ontology_generation_refinement_prompt + "FEEDBACK:\nplease improve naming"
    )
    assert calls["prompt"] == expected_prompt

    # Model settings and message_history passed through
    assert calls["kwargs"]["model_settings"] == oa._effort_settings("high")
    assert calls["kwargs"]["message_history"] == ["h0"]
    assert "deps" not in calls["kwargs"]  # only for patch

    # State updates
    assert state.proposed_ontology == "NEW_SCHEMA_OBJ"
    assert state.agent_message_history == ["h1"]


def test_agent_revision_patch_loops_and_refines_with_deps(
    _reload_with_env, monkeypatch, capsys
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # -- Arrange state
    state = oa.OntologyGenerationState()
    state.mode = "patch"
    state.reasoning_effort = "medium"
    state.agent_message_history = ["p0"]
    ctx = SimpleNamespace(state=state)

    # Prompt: first blank (loop), then feedback
    feedbacks = iter(["", "add property Foo to Bar"])
    monkeypatch.setattr(
        oa.Prompt, "ask", lambda *a, **k: next(feedbacks), raising=False
    )

    # Stub the patch agent
    calls = {}

    async def fake_run(prompt, **kwargs):
        calls["prompt"] = prompt
        calls["kwargs"] = kwargs

        class R:
            output = "NEW_PATCH_OBJ"

            def all_messages(self):
                return ["p1"]

        return R()

    monkeypatch.setattr(oa.ontology_patch_agent, "run", fake_run)

    # -- Act
    nxt = arun(oa.AgentRevision().run(ctx))

    # -- Assert: loop warning printed, success message printed
    out = capsys.readouterr().out
    assert "No feedback provided" in out
    assert "Patch refinement complete" in out

    # Next node
    assert isinstance(nxt, oa.ReviewOntologyPatch)

    # Prompt composed correctly
    expected_prompt = (
        oa.ontology_patch_refinement_prompt + "FEEDBACK:\nadd property Foo to Bar"
    )
    assert calls["prompt"] == expected_prompt

    # Model settings, message_history, and deps passed
    assert calls["kwargs"]["model_settings"] == oa._effort_settings("medium")
    assert calls["kwargs"]["message_history"] == ["p0"]
    assert calls["kwargs"]["deps"] is state  # deps should be provided in patch mode

    # State updates
    assert state.proposed_ontology_patch == "NEW_PATCH_OBJ"
    assert state.agent_message_history == ["p1"]


def test_finalize_patch_errors_when_missing_basics(
    _reload_with_env, capsys, tmp_path, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # No metamodel
    state = oa.OntologyGenerationState(agent_files_directory=tmp_path)
    state.mode = "patch"
    state.proposed_ontology_patch = None
    state.original_metamodel = None
    state.original_ogm_script_path = str(tmp_path / "orig.py")

    ctx = SimpleNamespace(state=state)
    nxt = arun(oa.FinalizeAcceptedPatch().run(ctx))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Patch accepted" in out
    assert "No original metamodel loaded" in out

    # With metamodel but no patch
    state.original_metamodel = object()
    nxt = arun(oa.FinalizeAcceptedPatch().run(ctx))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "No patch present in state" in out


def test_finalize_patch_read_errors_and_applier_failure(
    _reload_with_env, capsys, tmp_path, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    orig_path = tmp_path / "orig.py"
    # Don't create file -> trigger read error (since current_source_code is None)
    state = oa.OntologyGenerationState(agent_files_directory=tmp_path)
    state.mode = "patch"
    state.ontology_name = "MyOnt"
    state.proposed_ontology_patch = object()
    state.original_metamodel = object()
    state.original_ogm_script_path = str(orig_path)

    # Keep prompt choices deterministic even on early error
    answers = iter(["1", "y"])
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: next(answers))

    # Fails to read
    nxt = arun(oa.FinalizeAcceptedPatch().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Could not read original script" in out

    # Now make it readable but force applier to fail
    orig_path.write_text("# original", encoding="utf-8")

    class BoomApplier:
        def __init__(self, *a, **kw):
            pass

        def apply_to_source(self, *a, **kw):
            raise RuntimeError("boom")

    monkeypatch.setattr(oa, "OGMPatchApplier", BoomApplier)

    answers = iter(["1", "y"])
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: next(answers))
    nxt = arun(oa.FinalizeAcceptedPatch().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Failed to apply patch to source" in out
    assert "Tip: You can still generate a fresh script" in out


def test_finalize_patch_success_overwrite_with_version_finalize_warning(
    _reload_with_env, capsys, tmp_path, monkeypatch
):
    """
    Path 1:
      - reads source from file (no current_source_code)
      - OGMPatchApplier succeeds -> 'PATCHED'
      - version finalize block raises (parse_module boom) -> warn
      - user chooses overwrite original (1)
      - user keeps files (n) -> rmtree called
    """
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Prepare original file
    orig_path = tmp_path / "orig.py"
    orig_path.write_text("# original", encoding="utf-8")

    # State (no ontology_name triggers no warn here; test warn in the next test)
    state = oa.OntologyGenerationState(agent_files_directory=tmp_path)
    state.mode = "patch"
    state.ontology_name = "MyOnt"
    state.proposed_ontology_patch = object()
    state.original_metamodel = object()
    state.original_ogm_script_path = str(orig_path)

    # Successful applier
    class OkApplier:
        def __init__(self, *a, **kw):
            pass

        def apply_to_source(self, src, insert_after=None):  # noqa: D401
            assert "# original" in src
            return "PATCHED"

    monkeypatch.setattr(oa, "OGMPatchApplier", OkApplier)

    # Force version finalize block to WARN and keep 'PATCHED'
    monkeypatch.setattr(
        oa.cst, "parse_module", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    )
    # (other finalize helpers won't be called due to above exception)

    # Choices: overwrite original, then do NOT keep files
    answers = iter(["1", "n"])
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: next(answers))

    # Track rmtree
    deleted = {}

    def fake_rmtree(p, ignore_errors=False):
        deleted["path"] = Path(p)

    monkeypatch.setattr(shutil, "rmtree", fake_rmtree)

    nxt = arun(oa.FinalizeAcceptedPatch().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Applying accepted patch" in out
    assert "[warn] Could not finalize version info/docstring" in out
    # Overwrote original with the un-finalized patched code
    assert orig_path.read_text(encoding="utf-8") == "PATCHED"
    # Cleanup happened
    assert deleted["path"] == tmp_path
    assert "Cleaned up temporary files" in out


def test_finalize_patch_success_new_path_with_full_version_finalize_and_fallback_name(
    _reload_with_env, capsys, tmp_path, monkeypatch
):
    """
    Path 2:
      - no ontology_name -> prints warn and uses 'ontology'
      - uses current_source_code (no file read)
      - OGMPatchApplier returns 'PATCHED'
      - finalize version runs fully to 'FINAL+BUMP'
      - choose new output (2) then give path
      - keep files (y)
    """
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    state = oa.OntologyGenerationState(agent_files_directory=tmp_path)
    state.mode = "patch"
    state.ontology_name = None  # triggers fallback warn
    state.proposed_ontology_patch = object()
    state.original_metamodel = object()
    state.original_ogm_script_path = str(tmp_path / "should_not_be_read.py")
    state.current_source_code = "# buffer code"

    # Applier OK
    class OkApplier:
        def __init__(self, *a, **kw):
            pass

        def apply_to_source(self, src, insert_after=None):
            assert src == "# buffer code"
            return "PATCHED"

    monkeypatch.setattr(oa, "OGMPatchApplier", OkApplier)

    # Version finalize happy path
    class StubMod:
        def __init__(self, code):
            self.code = code

    g_calls = {}
    monkeypatch.setattr(oa.cst, "parse_module", lambda s: StubMod(s))

    def fake_get(mod, name):
        g_calls["name"] = name
        return "0.1.0-dev2"

    monkeypatch.setattr(oa, "get_owl_version_info", fake_get)
    monkeypatch.setattr(oa, "finalize_version_info", lambda s: "0.1.0")
    monkeypatch.setattr(
        oa,
        "set_owl_version_info",
        lambda mod, name, v: StubMod(f"{mod.code}+FINAL({v})"),
    )
    monkeypatch.setattr(
        oa,
        "upsert_class_docstring_bump",
        lambda mod, name, v: StubMod(f"{mod.code}+BUMP"),
    )

    # Prompt: choose '2' then path, then keep files 'y'
    out_path = tmp_path / "patched_out.py"
    answers = iter(["2", str(out_path), "y"])
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: next(answers))

    nxt = arun(oa.FinalizeAcceptedPatch().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Ontology name not set; using 'ontology'" in out
    # Ensure finalize helpers used fallback name "ontology"
    assert g_calls["name"] == "ontology"
    # File written with finalized+bumpped code
    assert out_path.read_text(encoding="utf-8") == "PATCHED+FINAL(0.1.0)+BUMP"
    assert "Review files kept in:" in out


# ---------------- FinalizeAcceptedOntology ----------------


def test_finalize_ontology_no_schema(_reload_with_env, capsys, tmp_path):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)
    state = oa.OntologyGenerationState(agent_files_directory=tmp_path)
    state.mode = "generate"
    state.proposed_ontology = None

    nxt = arun(oa.FinalizeAcceptedOntology().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Ontology accepted" in out
    assert "No schema present in state" in out


def test_finalize_ontology_success_with_version_finalize_and_cleanup_choices(
    _reload_with_env, capsys, tmp_path, monkeypatch
):
    oa, _ = _reload_with_env(stub_openai_model=True, stub_dotenv=True)

    # Work in tmp dir to contain outputs
    monkeypatch.chdir(tmp_path)

    state = oa.OntologyGenerationState(agent_files_directory=tmp_path)
    state.mode = "generate"
    # Minimal object with .name is enough for this flow; heavy validation is stubbed
    state.proposed_ontology = SimpleNamespace(name="MyOntX")

    # Stubs for pipeline
    mm_obj = object()
    monkeypatch.setattr(oa, "ontology_schema_to_metamodel", lambda s: mm_obj)

    ordered = object()
    sorted_ = object()
    monkeypatch.setattr(oa, "post_process_metamodel", lambda mm: (ordered, sorted_))

    # dump_to_py should write a file that we can read back
    def fake_dump(mm, ordered_data, sorted_items, ttl, out, fresh_llm_generation=False):
        assert mm is mm_obj
        assert ordered_data is ordered
        assert sorted_items is sorted_
        assert fresh_llm_generation is True
        Path(out).write_text("# generated", encoding="utf-8")

    monkeypatch.setattr(oa, "dump_to_py", fake_dump)

    # Successful finalize
    class StubMod:
        def __init__(self, code):
            self.code = code

    monkeypatch.setattr(oa.cst, "parse_module", lambda s: StubMod(s))
    monkeypatch.setattr(oa, "get_owl_version_info", lambda mod, name: "0.2.0-dev1")
    monkeypatch.setattr(oa, "finalize_version_info", lambda s: "0.2.0")
    monkeypatch.setattr(
        oa,
        "set_owl_version_info",
        lambda mod, name, v: StubMod(f"{mod.code} // FINAL {v}"),
    )

    # Choices: keep (y) then (we'll run again with n)
    answers = iter(["y"])
    monkeypatch.setattr(oa.Prompt, "ask", lambda *a, **k: next(answers))

    nxt = arun(oa.FinalizeAcceptedOntology().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    out_file = tmp_path / "myontx.py"
    assert out_file.read_text(encoding="utf-8") == "# generated // FINAL 0.2.0"
    assert "Generated OGM script: myontx.py" in out
    assert "Review files kept in:" in out

    # Now re-run to hit cleanup (n) and warn branch in finalize
    # Force warn by raising in parse_module
    monkeypatch.setattr(
        oa.cst,
        "parse_module",
        lambda s: (_ for _ in ()).throw(RuntimeError("parse boom")),
    )
    answers = iter(["n"])
    deleted = {}
    monkeypatch.setattr(
        shutil, "rmtree", lambda p, ignore_errors=False: deleted.setdefault("p", p)
    )
    nxt = arun(oa.FinalizeAcceptedOntology().run(SimpleNamespace(state=state)))
    out = capsys.readouterr().out
    assert isinstance(nxt, oa.End)
    assert "Could not finalize version/docstring" in out  # warn path
    assert deleted["p"] == tmp_path
    assert "Cleaned up temporary files" in out


# ==========================================================
# =================== System Prompts =======================
# ==========================================================


def test_prompts_exist_and_nonempty():
    sp = importlib.import_module("akg.automated_ontology_generation.system_prompts")

    # existence + type + non-empty
    for attr in [
        "ontology_generation_system_prompt",
        "ontology_generation_refinement_prompt",
        "ontology_patch_system_prompt",
        "ontology_patch_refinement_prompt",
    ]:
        val = getattr(sp, attr)
        assert isinstance(val, str) and val.strip(), f"{attr} missing or empty"


def test_generation_prompt_sections_and_style():
    sp = importlib.import_module("akg.automated_ontology_generation.system_prompts")
    g = sp.ontology_generation_system_prompt

    # structural headers
    assert "OntologySchema" in g
    assert "## OUTPUT RULES" in g
    assert "## MODELING STRATEGY" in g

    # critical rules we don't want to lose
    assert (
        "Every property used in any class must also be defined at the top level." in g
    )
    assert (
        "All class superclasses and object property ranges must reference valid defined classes."
        in g
    )

    # naming guidance
    assert "Names must be globally unique; valid identifiers; not Python keywords" in g
    assert "UpperCamelCase" in g and "lowerCamelCase" in g


def test_patch_prompt_sections_tools_and_validation():
    sp = importlib.import_module("akg.automated_ontology_generation.system_prompts")
    p = sp.ontology_patch_system_prompt

    # structural headers
    assert "OntologyPatchSchema" in p
    assert "## OUTPUT RULES" in p
    assert "## MODELING STRATEGY" in p
    assert "# WORKFLOW" in p

    # tool usage present
    assert "get_class_details" in p
    assert "get_property_details" in p

    # validation loop instruction present
    assert "validate_patch()" in p
    assert "If the result is VALID" in p and "If the result is INVALID" in p

    # extension rules & naming
    assert "When extending a class, list only the additions." in p
    assert "UpperCamelCase" in p and "lowerCamelCase" in p


def test_refinement_prompts_format_and_closure_rules():
    sp = importlib.import_module("akg.automated_ontology_generation.system_prompts")

    g_ref = sp.ontology_generation_refinement_prompt
    p_ref = sp.ontology_patch_refinement_prompt

    # correct target schema named
    assert "Modify your most recently returned OntologySchema" in g_ref
    assert "Modify your most recently returned OntologyPatchSchema" in p_ref

    # both should end with a FEEDBACK preface line (keeps UX consistent)
    assert g_ref.endswith("\n## FEEDBACK:\n")
    assert p_ref.endswith("\n## FEEDBACK:\n")

    # closure/consistency rules preserved
    assert "every referenced class or property must exist" in g_ref
    assert "every referenced class or property exists" in p_ref
