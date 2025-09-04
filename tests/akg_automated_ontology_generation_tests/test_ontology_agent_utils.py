import json
import os
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pandas as pd
import pytest
from pydantic_ai.messages import BinaryContent

import libcst as cst

import akg.automated_ontology_generation.ontology_agent_utils as utils
from akg.automated_ontology_generation.ontology_schema import (
    ClassDefinition,
    OntologyPatchSchema,
    PropertyUsageRestriction,
)
from conftest import (
    _DummyBaseOnt,
    _DummyKG,
    _DummyOntologySchema,
    _DummyPatchSchema,
    _FakeMetamodelSummary,
    _class_ext_ns,
    _dt_prop,
    _obj_prop,
    _ontology_schema,
    _schema_ns,
    _write,
    _write_file,
)


# ==========================================================
# ==================== Small Path Helpers ==================
# ==========================================================


def test_path_rel_to_akg4pyscf_returns_relative_when_segment_present(tmp_path: Path):
    # Construct a fake absolute path containing "akg4pyscf"
    p = tmp_path / "some" / "deep" / "akg4pyscf" / "sub" / "file.txt"
    # No need for the file to exist; resolve() still yields absolute
    out = utils._path_rel_to_akg4pyscf(str(p))
    assert out.endswith("akg4pyscf/sub/file.txt")
    # Works with Path input as well
    out2 = utils._path_rel_to_akg4pyscf(p)
    assert out2.endswith("akg4pyscf/sub/file.txt")


def test_path_rel_to_akg4pyscf_returns_absolute_when_segment_absent(tmp_path: Path):
    p = tmp_path / "elsewhere" / "foo.txt"
    out = utils._path_rel_to_akg4pyscf(p)
    # Should be absolute (starts with tmp path)
    assert str(p.resolve()) == out


def test_merge_unique_paths_preserves_order_and_dedupes_and_drops_empty():
    existing = ["a", "", "b", "c"]
    new = ["b", "c", "d", "", "a", "e"]
    out = utils.merge_unique_paths(existing, new)
    # First occurrence order preserved, empties dropped
    assert out == ["a", "b", "c", "d", "e"]


def test_default_agent_dir_creates_unique_dir_in_cwd(tmp_path: Path, monkeypatch):
    # Run in a controlled cwd
    monkeypatch.chdir(tmp_path)
    d1 = utils.default_agent_dir()
    d2 = utils.default_agent_dir()

    assert d1.exists() and d1.is_dir()
    assert d2.exists() and d2.is_dir()
    # Should live under cwd
    assert d1.parent == tmp_path
    assert d2.parent == tmp_path
    # Names should start with the prefix and be unique per call
    assert d1.name.startswith("ontology_agent_files_")
    assert d2.name.startswith("ontology_agent_files_")
    assert d1 != d2


# ==========================================================
# ================ Patch Specific Helpers =================
# ==========================================================


def test_clear_ogm_registries_empties_dicts_and_is_non_fatal(monkeypatch):
    # Patch dummy classes into the utils module
    monkeypatch.setattr(utils, "KnowledgeGraph", _DummyKG, raising=False)
    monkeypatch.setattr(utils, "BaseOntology", _DummyBaseOnt, raising=False)

    # Provide dict registries and pre-fill them
    utils.KnowledgeGraph.class_lookup = {"X": 1}
    utils.KnowledgeGraph.property_lookup = {"p": 1}
    utils.BaseOntology.class_lookup = {"Y": 1}

    utils._clear_ogm_registries()
    assert utils.KnowledgeGraph.class_lookup == {}
    assert utils.KnowledgeGraph.property_lookup == {}
    assert utils.BaseOntology.class_lookup == {}

    # Make attributes missing -> should not raise
    del utils.KnowledgeGraph.class_lookup
    del utils.KnowledgeGraph.property_lookup
    del utils.BaseOntology.class_lookup
    utils._clear_ogm_registries()  # no exception expected


def test_list_ogm_ontologies_spec_is_none_raises_importerror(tmp_path, monkeypatch):
    script = tmp_path / "mod.py"
    script.write_text("x = 1\n")

    # Patch the exact lookup site used by the code:
    monkeypatch.setattr(
        utils.importlib.util,
        "spec_from_file_location",
        lambda *a, **k: None,
        raising=True,
    )

    with pytest.raises(ImportError, match="Failed to create module spec"):
        utils.list_ogm_ontologies(script)


def test_list_ogm_ontologies_cleanup_handles_sys_path_remove_and_chdir(
    tmp_path, monkeypatch
):
    script = tmp_path / "m.py"
    script.write_text("x=1\n")

    # Fake sys.path.remove raising ValueError
    class _FakePathList(list):
        def remove(self, obj):
            raise ValueError("boom remove")

    monkeypatch.setattr(sys, "path", _FakePathList(sys.path.copy()))

    # Allow entering the module dir; raise only on cleanup chdir(old_cwd)
    script_dir = str(script.parent)

    def _chdir_only_fail_on_cleanup(path):
        if str(path) == script_dir:
            return None
        raise RuntimeError("cleanup chdir fail")

    monkeypatch.setattr(os, "chdir", _chdir_only_fail_on_cleanup)

    # With no BaseOntology subclasses, function returns [], and the cleanup branches execute
    out = utils.list_ogm_ontologies(script)
    assert out == []


def test_list_ogm_ontologies_happy_collects_only_defined_subclasses(
    tmp_path: Path, monkeypatch
):
    # Ensure we control BaseOntology and registries
    monkeypatch.setattr(utils, "BaseOntology", _DummyBaseOnt, raising=False)
    monkeypatch.setattr(utils, "KnowledgeGraph", _DummyKG, raising=False)
    utils.KnowledgeGraph.class_lookup = {"stale": 1}
    utils.KnowledgeGraph.property_lookup = {"stale": 1}
    utils.BaseOntology.class_lookup = {"stale": 1}

    # Prepare a helper module that defines a subclass NOT to be counted (imported)
    helper = tmp_path / "helper_mod.py"
    _write_file(
        helper,
        f"""
        from {utils.__name__} import BaseOntology
        class ImportedOnt(BaseOntology):
            pass
        """,
    )

    # Target script that defines two subclasses (should be included) and imports one (excluded)
    script = tmp_path / "my_ogm.py"
    _write_file(
        script,
        f"""
        from {utils.__name__} import BaseOntology
        from helper_mod import ImportedOnt

        class OntB(BaseOntology):
            pass

        class NotAnOntology:
            pass

        class OntA(BaseOntology):
            pass
        """,
    )

    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)
    # Call the function
    out = utils.list_ogm_ontologies(script)

    # Should be sorted unique names defined in this module only
    assert out == ["OntA", "OntB"]

    # Registries must be cleared as a side-effect of the call (both before and after)
    assert utils.KnowledgeGraph.class_lookup == {}
    assert utils.KnowledgeGraph.property_lookup == {}
    assert utils.BaseOntology.class_lookup == {}

    # Environment should be restored
    assert os.getcwd() == orig_cwd
    assert str(tmp_path) not in sys.path
    # No leftover temp loader modules
    assert not any(k.startswith("_temp_ogm_") for k in sys.modules.keys())

    # Restore sys.path in case of assertion failure above
    sys.path[:] = orig_sys_path


def test_list_ogm_ontologies_nonexistent_path_raises(tmp_path: Path):
    bad = tmp_path / "nope.py"
    with pytest.raises(FileNotFoundError):
        utils.list_ogm_ontologies(bad)


def test_list_ogm_ontologies_wraps_exec_errors(tmp_path: Path):
    # Script that crashes on import
    script = tmp_path / "boom.py"
    _write_file(
        script,
        """
        raise RuntimeError("kaboom")
        """,
    )
    with pytest.raises(ImportError) as ei:
        utils.list_ogm_ontologies(script)
    msg = str(ei.value)
    assert "Failed to execute module" in msg
    assert "kaboom" in msg


def test_list_ogm_ontologies_restores_cwd_and_sys_path_on_error(tmp_path: Path):
    # Create a script that will error, to exercise the finally-block restoration
    script = tmp_path / "err.py"
    _write_file(
        script,
        """
        raise Exception("err")
        """,
    )
    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)

    with pytest.raises(ImportError):
        utils.list_ogm_ontologies(script)

    assert os.getcwd() == orig_cwd
    assert str(tmp_path) not in sys.path
    # No leftover temp loader modules
    assert not any(k.startswith("_temp_ogm_") for k in sys.modules.keys())
    # Restore sys.path just in case
    sys.path[:] = orig_sys_path


def _monkey_base(monkeypatch):
    # Ensure BaseOntology inside utils points to our dummy
    monkeypatch.setattr(utils, "BaseOntology", _DummyBaseOnt, raising=False)


def _recording_clear(monkeypatch):
    calls = {"n": 0}

    def rec():
        calls["n"] += 1

    monkeypatch.setattr(utils, "_clear_ogm_registries", rec, raising=True)
    return calls


def test_find_ogm_ontology_nonexistent_script_raises(tmp_path: Path):
    bad = tmp_path / "nope.py"
    with pytest.raises(FileNotFoundError):
        utils.find_ogm_ontology(bad, "Any", tmp_path)


def test_find_ogm_ontology_spec_loader_none_raises_and_restores(
    tmp_path: Path, monkeypatch
):
    _monkey_base(monkeypatch)
    script = tmp_path / "mod.py"
    _write_file(script, "x = 1")

    # Monkeypatch spec_from_file_location to return a spec with loader=None
    class _Spec:
        loader = None

    def fake_spec(*args, **kwargs):
        return _Spec()

    monkeypatch.chdir(Path.cwd())  # capture current working dir
    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)
    clear_calls = _recording_clear(monkeypatch)

    monkeypatch.setattr(
        utils.importlib.util, "spec_from_file_location", fake_spec, raising=True
    )

    with pytest.raises(ImportError) as ei:
        utils.find_ogm_ontology(script, "Whatever", tmp_path)
    assert "Failed to create module spec" in str(ei.value)

    # Env restored
    assert os.getcwd() == orig_cwd
    assert str(script.parent) not in sys.path
    # Registry clear called before and after
    assert clear_calls["n"] == 2


def test_find_ogm_ontology_cleanup_remove_chdir_unlink(tmp_path, monkeypatch):
    # Create a trivial module to import
    script = tmp_path / "m2.py"
    script.write_text("X = 1\n")

    # Deterministic uuid -> predictable ttl filename so we can exercise unlink()
    class _UUIDFixed:
        def __init__(self, hexval):
            self.hex = hexval

    monkeypatch.setattr(utils, "uuid4", lambda: _UUIDFixed("deadbeefcafebab3"))

    # Pre-create the ttl the function will try to delete in finally
    out_ttl = tmp_path / "DoesNotExist_export_deadbeef.ttl"
    out_ttl.write_text("@prefix : <x> .\n")

    # Make sys.path.remove(...) raise ValueError in finally
    class _FakePathList(list):
        def remove(self, obj):
            raise ValueError("boom remove")

    monkeypatch.setattr(sys, "path", _FakePathList(sys.path.copy()))

    # Allow the first chdir(script_dir) but raise on cleanup chdir(old_cwd)
    script_dir = str(script.parent)

    def _chdir_only_fail_on_cleanup(path):
        if str(path) == script_dir:
            return None  # initial chdir: OK
        raise RuntimeError("nope")  # cleanup chdir(old_cwd): raise to hit branch

    monkeypatch.setattr(os, "chdir", _chdir_only_fail_on_cleanup)

    # Make unlink raise to cover the unlink-except path in finally
    real_unlink = Path.unlink

    def _unlink_maybe_raise(self, *a, **k):
        if self == out_ttl:
            raise OSError("unlink boom")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", _unlink_maybe_raise, raising=True)

    # Call with a class name that doesn't exist -> ImportError path,
    # but finally should execute and exercise all cleanup branches.
    with pytest.raises(ImportError, match="not found"):
        utils.find_ogm_ontology(script, "DoesNotExist", tmp_path)


def test_find_ogm_ontology_module_exec_failure_wrapped(tmp_path: Path, monkeypatch):
    _monkey_base(monkeypatch)
    script = tmp_path / "boom.py"
    _write_file(script, "raise RuntimeError('kaboom')")

    clear_calls = _recording_clear(monkeypatch)

    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)

    with pytest.raises(ImportError) as ei:
        utils.find_ogm_ontology(script, "Whatever", tmp_path)
    msg = str(ei.value)
    assert "Failed to execute module" in msg and "kaboom" in msg

    # Cleanup: env restored
    assert os.getcwd() == orig_cwd
    assert str(script.parent) not in sys.path
    # No temp modules left
    assert not any(k.startswith("_temp_ogm_") for k in sys.modules)
    # Clear called twice
    assert clear_calls["n"] == 2
    # Restore sys.path in case
    sys.path[:] = orig_sys_path


def test_find_ogm_ontology_missing_class_raises_with_available_names(
    tmp_path: Path, monkeypatch
):
    _monkey_base(monkeypatch)
    script = tmp_path / "mod.py"
    _write_file(
        script,
        f"""
        from {utils.__name__} import BaseOntology

        class SomeOnt(BaseOntology):
            pass

        class NotOnt:
            pass
        """,
    )
    with pytest.raises(ImportError) as ei:
        utils.find_ogm_ontology(script, "NoSuch", tmp_path)
    msg = str(ei.value)
    assert "Class 'NoSuch' not found" in msg
    # Should list available public names
    assert "SomeOnt" in msg and "NotOnt" in msg


def test_find_ogm_ontology_not_a_baseontology_subclass_reports_candidates(
    tmp_path: Path, monkeypatch
):
    _monkey_base(monkeypatch)
    script = tmp_path / "mod.py"
    _write_file(
        script,
        f"""
        from {utils.__name__} import BaseOntology

        class RealOnt(BaseOntology):
            pass

        class Foo:
            pass
        """,
    )
    with pytest.raises(ImportError) as ei:
        utils.find_ogm_ontology(script, "Foo", tmp_path)
    msg = str(ei.value)
    assert "'Foo' is not a BaseOntology subclass" in msg
    assert "RealOnt" in msg  # candidate reported


def test_find_ogm_ontology_runtime_error_if_export_did_not_write_ttl(
    tmp_path: Path, monkeypatch
):
    _monkey_base(monkeypatch)
    script = tmp_path / "mod.py"
    # export_to_owl intentionally does nothing (no file created)
    _write_file(
        script,
        f"""
        from {utils.__name__} import BaseOntology
        class Ont(BaseOntology):
            @classmethod
            def export_to_owl(cls, path, format="ttl"):
                return  # no write
        """,
    )
    with pytest.raises(RuntimeError) as ei:
        utils.find_ogm_ontology(script, "Ont", tmp_path)
    assert "did not create expected file" in str(ei.value)


def test_find_ogm_ontology_happy_path_calls_pipeline_and_cleans_up(
    tmp_path: Path, monkeypatch
):
    _monkey_base(monkeypatch)
    clear_calls = _recording_clear(monkeypatch)

    # Fake pipeline functions
    called = {"graph": None, "extract": None, "post": False}

    def fake_load(path, rdf_format="turtle"):
        called["graph"] = ("graph", path, rdf_format)
        return "GRAPH"

    def fake_extract(graph):
        called["extract"] = graph
        # Return a sentinel metamodel object
        return {"metamodel": True}

    def fake_post(mm):
        called["post"] = True
        # post-process may mutate; return value ignored in code

    monkeypatch.setattr(utils, "load_ontology_graph", fake_load, raising=True)
    monkeypatch.setattr(utils, "extract_complete_ontology", fake_extract, raising=True)
    monkeypatch.setattr(utils, "post_process_metamodel", fake_post, raising=True)

    # Script that writes the TTL in export_to_owl
    script = tmp_path / "mod.py"
    _write_file(
        script,
        f"""
        from {utils.__name__} import BaseOntology
        from pathlib import Path

        class Ont(BaseOntology):
            @classmethod
            def export_to_owl(cls, path, format="ttl"):
                Path(path).write_text("@prefix : <http://example/> .\\n", encoding="utf-8")
        """,
    )

    # Use a nested tmpdir for TTLs so we can check deletion easily
    ttl_dir = tmp_path / "ttl_out"
    ttl_dir.mkdir()

    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)

    out = utils.find_ogm_ontology(script, "Ont", ttl_dir)
    # Returned object should be whatever fake_extract returned
    assert out == {"metamodel": True}

    # load called with file in ttl_dir and format='turtle'
    assert called["graph"] and called["graph"][0] == "graph"
    ttl_path = Path(called["graph"][1])
    assert ttl_path.parent == ttl_dir and ttl_path.suffix == ".ttl"
    assert called["graph"][2] == "turtle"

    # extract and post were called
    assert called["extract"] == "GRAPH"
    assert called["post"] is True

    # TTL should be deleted by default
    assert not ttl_path.exists()

    # Env restored
    assert os.getcwd() == orig_cwd
    assert str(script.parent) not in sys.path
    assert not any(k.startswith("_temp_ogm_") for k in sys.modules)
    assert clear_calls["n"] == 2
    # Restore sys.path just in case
    sys.path[:] = orig_sys_path


def test_find_ogm_ontology_keep_ttl_true_preserves_ttl(tmp_path: Path, monkeypatch):
    _monkey_base(monkeypatch)

    # Minimal fakes
    monkeypatch.setattr(
        utils, "load_ontology_graph", lambda p, rdf_format="turtle": "G", raising=True
    )
    monkeypatch.setattr(
        utils, "extract_complete_ontology", lambda g: {"m": 1}, raising=True
    )
    monkeypatch.setattr(utils, "post_process_metamodel", lambda m: None, raising=True)

    script = tmp_path / "mod.py"
    _write_file(
        script,
        f"""
        from {utils.__name__} import BaseOntology
        from pathlib import Path
        class Ont(BaseOntology):
            @classmethod
            def export_to_owl(cls, path, format="ttl"):
                Path(path).write_text("# ttl", encoding="utf-8")
        """,
    )

    ttl_dir = tmp_path / "ttl_keep"
    before = set(ttl_dir.glob("*.ttl")) if ttl_dir.exists() else set()

    out = utils.find_ogm_ontology(script, "Ont", ttl_dir, keep_ttl=True)
    assert out == {"m": 1}

    after = set(ttl_dir.glob("*.ttl"))
    # Exactly one new TTL should exist
    assert len(after - before) == 1
    # Clean up
    for f in after - before:
        f.unlink()


# ==========================================================
# ================== User Input File Helpers ===============
# ==========================================================


def test__read_structured_text_xlsx_truncates_rows_and_cols(tmp_path, monkeypatch):
    xlsx = tmp_path / "big.xlsx"
    xlsx.write_bytes(b"fake")  # content not used

    class FakeExcel:
        sheet_names = ["S1"]

    # Force 2x2 DF so both truncation conditions trigger with max_rows=1, max_cols=1
    monkeypatch.setattr(pd, "ExcelFile", lambda *a, **k: FakeExcel())
    monkeypatch.setattr(
        pd, "read_excel", lambda *a, **k: pd.DataFrame({"c1": [1, 2], "c2": [3, 4]})
    )

    out = utils._read_structured_text(xlsx, ".xlsx", max_rows=1, max_cols=1)
    # Expect single sheet header and a 1x1 table in the output
    assert "=== Sheet: S1 ===" in out
    # Only first column and first row should remain visible
    assert "c1" in out and "1" in out
    assert "2" not in out and "c2" not in out


def test_read_structured_text_csv_trims_rows_and_cols(tmp_path: Path):
    # Create a wide CSV (35 cols) and a few rows
    cols = [f"c{i}" for i in range(35)]
    df = pd.DataFrame([[j for j in range(35)] for _ in range(3)], columns=cols)
    p = tmp_path / "wide.csv"
    df.to_csv(p, index=False)

    out = utils._read_structured_text(p, ".csv", max_rows=2, max_cols=30)
    # Only 2 rows worth of data
    assert str(2 - 1) in out or "0" in out  # crude presence check
    # Trimmed columns: last columns should be absent while early ones present
    assert "c29" in out
    assert "c34" not in out


def test_read_structured_text_json_pretty(tmp_path: Path):
    p = tmp_path / "data.json"
    _write(p, json.dumps({"a": 1, "b": {"c": [1, 2]}}))
    out = utils._read_structured_text(p, ".json")
    # Pretty (indented) JSON
    assert out.strip().startswith("{")
    assert "\n  " in out  # indentation


def test_read_structured_text_json_invalid_falls_back_to_raw(tmp_path: Path):
    p = tmp_path / "bad.json"
    _write(p, "{this is not: json\n")
    out = utils._read_structured_text(p, ".json")
    # Falls back to raw text read (contains the broken token)
    assert "this is not" in out


def test_read_structured_text_jsonl_caps_to_max_rows(tmp_path: Path):
    p = tmp_path / "lines.jsonl"
    lines = "\n".join(json.dumps({"i": i}) for i in range(10))
    _write(p, lines)
    out = utils._read_structured_text(p, ".jsonl", max_rows=3)
    parts = [x for x in out.strip().splitlines() if x]
    assert len(parts) == 3
    assert parts[0] == json.dumps({"i": 0})


def test_read_structured_text_yaml_returns_text(tmp_path: Path):
    p = tmp_path / "conf.yaml"
    _write(p, "a: 1\nb: [2, 3]\n")
    out = utils._read_structured_text(p, ".yaml")
    assert "a: 1" in out


def test_read_structured_text_excel_parse_error_falls_back_to_text(tmp_path: Path):
    # Not a real excel file — forces parse error then fallback to text
    p = tmp_path / "fake.xlsx"
    _write(p, "not really an excel file\n")
    out = utils._read_structured_text(p, ".xlsx")
    assert "not really an excel file" in out


def test_read_structured_text_fallback_plain_text(tmp_path: Path):
    p = tmp_path / "readme.txt"
    _write(p, "Hello\nWorld\n")
    out = utils._read_structured_text(p, ".txt")
    assert "Hello" in out and "World" in out


def test__read_structured_text_csv_exception_path(tmp_path, monkeypatch):
    csvp = tmp_path / "data.csv"
    csvp.write_text("a,b\n1,2\n")

    # Make pandas.read_csv blow up to enter except (376-377)
    monkeypatch.setattr(
        pd, "read_csv", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad csv"))
    )

    # Falls back to plain text
    s = utils._read_structured_text(csvp, ".csv")
    assert "a,b" in s and "1,2" in s


def test__read_structured_text_jsonl_exception_path(tmp_path):
    p = tmp_path / "data.jsonl"
    p.write_text("not-json-here\n")  # json.loads will raise -> except (392-393)
    s = utils._read_structured_text(p, ".jsonl")
    assert "not-json-here" in s


def test__read_structured_text_xlsx_happy_path(tmp_path, monkeypatch):
    xlsx = tmp_path / "file.xlsx"
    xlsx.write_bytes(b"fake")  # content won't be used

    class FakeExcel:
        sheet_names = ["S1", "S2"]

    monkeypatch.setattr(pd, "ExcelFile", lambda *a, **k: FakeExcel())

    def _read_excel(_xls, sheet_name):
        if sheet_name == "S1":
            return pd.DataFrame({"a": [1], "b": [2]})
        return pd.DataFrame({"c": [3]})

    monkeypatch.setattr(pd, "read_excel", _read_excel)

    out = utils._read_structured_text(xlsx, ".xlsx")
    assert "=== Sheet: S1 ===" in out
    assert "a  b" in out and "1  2" in out
    assert "=== Sheet: S2 ===" in out
    assert "c" in out and "3" in out


def test_inline_block_uses_language_fence_for_known_suffix(tmp_path: Path):
    p = tmp_path / "script.py"
    _write(p, "print('hi')")
    out = utils._inline_block_for_file(p)
    assert "[INLINE FILE]" in out
    assert out.count("```python") == 1
    assert "print('hi')" in out


def test_inline_block_no_fence_for_csv(tmp_path: Path):
    p = tmp_path / "data.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")

    out = utils._inline_block_for_file(p)

    # No code fence for CSV (empty fence mapping)
    assert "```" not in out

    # Has the inline header tag
    assert out.startswith("[INLINE FILE] This is file data.csv")

    # Body is pretty-printed via pandas.to_string (space-aligned, no commas)
    # Split header from body and examine lines
    assert "\n\n" in out
    body = out.split("\n\n", 1)[1]
    lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]

    # First non-empty body line contains column names separated by spaces
    assert lines[0].split() == ["a", "b"]
    # Next line is the first row, also space-separated
    assert lines[1].split() == ["1", "2"]


def test_inline_block_truncates_and_warns(tmp_path: Path):
    p = tmp_path / "note.md"
    _write(p, "x" * 100)
    with warnings.catch_warnings(record=True) as w:
        out = utils._inline_block_for_file(p, max_chars=10)
    assert "[truncated]" in out.splitlines()[0]
    assert any("truncated" in str(x.message).lower() for x in w)


def test_inline_block_structured_reader_error_falls_back_to_text_then_bytes(
    tmp_path: Path, monkeypatch
):
    # Force _read_structured_text to blow up -> falls back to read_text
    p = tmp_path / "blob.bin"
    _write(p, "binary-ish ¯\\_(ツ)_/¯", binary=True)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(utils, "_read_structured_text", boom, raising=True)

    # First, make Path.read_text also fail; it will then use read_bytes().decode
    class _Bad:
        def __call__(self, *args, **kwargs):
            raise UnicodeDecodeError("utf-8", b"\xff\xff", 0, 1, "boom")

    monkeypatch.setattr(utils.Path, "read_text", _Bad(), raising=False)

    with warnings.catch_warnings(record=True) as w:
        out = utils._inline_block_for_file(p)

    # We should still get a block with decoded content (error replaced)
    assert "[INLINE FILE]" in out
    assert "```" not in out  # unknown extension -> no fence
    # Two warnings: parse fail + truncated? (no truncation here) but at least one from parse fail
    assert any("Could not parse" in str(x.message) for x in w)


def test_build_mixed_user_parts_raises_for_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        utils.build_mixed_user_parts([str(tmp_path / "nope.pdf")])


def test_build_mixed_user_parts_sorts_by_name_case_insensitive(tmp_path: Path):
    # Create several files with mixed case names/extensions
    f_pdf = tmp_path / "B.PDF"
    f_py = tmp_path / "a.py"
    f_md = tmp_path / "c.MD"
    _write(f_pdf, b"%PDF-1.4\n", binary=True)
    _write(f_py, "print('ok')")
    _write(f_md, "# title")

    parts = utils.build_mixed_user_parts([str(f_md), str(f_pdf), str(f_py)])
    # Expect order: a.py, B.PDF, c.MD (alphabetical by lowercased name)
    assert len(parts) == 3
    # 0: a.py (string)
    assert (
        isinstance(parts[0], str)
        and "script a.py" in parts[0]
        or "file a.py" in parts[0]
    )
    # 1: B.PDF (BinaryContent)
    assert isinstance(parts[1], BinaryContent)
    assert parts[1].media_type == "application/pdf"
    assert parts[1].data.startswith(b"%PDF")
    # 2: c.MD (string)
    assert isinstance(parts[2], str)
    assert "```markdown" in parts[2]


def test_build_mixed_user_parts_various_types(tmp_path: Path):
    f_pdf = tmp_path / "report.pdf"
    f_json = tmp_path / "data.json"
    f_unknown = tmp_path / "blob.xyz"
    _write(f_pdf, b"%PDF-1.7\n", binary=True)
    _write(f_json, json.dumps({"k": 1}))
    _write(f_unknown, "hello world")

    parts = utils.build_mixed_user_parts([str(f_unknown), str(f_pdf), str(f_json)])

    # Should contain one BinaryContent and two strings
    kinds = [("bin" if isinstance(p, BinaryContent) else "txt") for p in parts]
    assert kinds.count("bin") == 1 and kinds.count("txt") == 2

    # The json should be fenced
    json_blocks = [p for p in parts if isinstance(p, str) and "```json" in p]
    assert len(json_blocks) == 1

    # Unknown extension gets no fence but raw text present
    unk_blocks = [p for p in parts if isinstance(p, str) and "blob.xyz" in p]
    assert len(unk_blocks) == 1
    assert "hello world" in unk_blocks[0]


def test_build_mixed_user_parts_pdf_content_and_mime_exact(tmp_path: Path):
    f_pdf = tmp_path / "scan.pdf"
    content = b"%PDF-1.4\nrandom bytes"
    _write(f_pdf, content, binary=True)
    parts = utils.build_mixed_user_parts([str(f_pdf)])
    assert isinstance(parts[0], BinaryContent)
    assert parts[0].media_type == "application/pdf"
    assert parts[0].data == content


# ==========================================================
# ==================== Message Construction ================
# ==========================================================


def test_build_generation_messages_preface_only_no_name_no_domain_no_files():
    prompt = "Please model atoms and molecules."
    out = utils.build_generation_messages(
        user_prompt=prompt,
        input_file_paths=[],
        ontology_name=None,
        ontology_domain=None,
    )
    # Only preface message when no files
    assert isinstance(out, list) and len(out) == 1
    pre = out[0]
    assert pre.startswith("The requirements for my ontology are as follows:")
    assert "Ontology name (required):" not in pre
    assert "My ontology belongs to the domain:" not in pre
    assert f"Specifications:\n{prompt}" in pre


def test_build_generation_messages_includes_name_domain_and_attachments(monkeypatch):
    prompt = "Cover reactions and species."
    name = "ChemOntology"
    domain = "Chemistry"

    # Track the call and return deterministic parts
    seen = {"paths": None, "calls": 0}
    fake_parts = [
        "INLINE-1",
        BinaryContent(data=b"%PDF", media_type="application/pdf"),
        "INLINE-2",
    ]

    def fake_build(parts: List[str]):
        seen["paths"] = list(parts)
        seen["calls"] += 1
        return fake_parts

    monkeypatch.setattr(utils, "build_mixed_user_parts", fake_build, raising=True)

    paths = ["b.pdf", "a.py"]
    out = utils.build_generation_messages(
        user_prompt=prompt,
        input_file_paths=paths,
        ontology_name=name,
        ontology_domain=domain,
    )

    # First element is preface
    assert isinstance(out[0], str)
    assert f"Ontology name (required): {name}" in out[0]
    assert f"My ontology belongs to the domain: {domain}" in out[0]
    assert f"Specifications:\n{prompt}" in out[0]

    # Second element is IMPORTANT line
    assert isinstance(out[1], str)
    assert (
        "IMPORTANT: The data/information for your produced ontology should come from the following files!"
        in out[1]
    )

    # Remaining are exactly what build_mixed_user_parts returned (order preserved)
    assert out[2:] == fake_parts

    # Called exactly once with the provided paths (unmodified)
    assert seen["calls"] == 1
    assert seen["paths"] == paths


def test_build_patch_messages_basic_json_block_and_sorted_keys(monkeypatch):
    # Make metamodel_to_summary return a deterministic dict with unsorted keys
    payload = {"z": 1, "a": 2}
    monkeypatch.setattr(
        utils,
        "metamodel_to_summary",
        lambda m: _FakeMetamodelSummary(payload),
        raising=True,
    )

    out = utils.build_patch_messages(
        user_prompt="Please add Reaction class.",
        input_file_paths=[],
        ontology_name="Chem",
        metamodel=object(),
    )
    assert len(out) == 1
    pre = out[0]

    # Contains the intro with ontology name
    assert pre.startswith("You are to propose a patch for the existing ontology: Chem.")

    # JSON fenced block exists and is followed by the "User request" section
    start = pre.find("```json\n")
    assert start != -1
    end = pre.find("\n```", start + 1)
    assert end != -1
    # Extract just the JSON between the fences
    json_block = pre[start + len("```json\n") : end]
    expected_json = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    assert json_block == expected_json

    # Ensure the user request text appears AFTER the closing fence
    tail = pre[end + len("\n```") :]
    assert "User request for changes:\nPlease add Reaction class." in tail

    # No truncation note
    assert "[...summary truncated...]" not in pre
    assert "NOTE: Summary was truncated" not in pre


def test_build_patch_messages_truncates_and_adds_note_and_attachments(monkeypatch):
    # Build a summary dict that exceeds the 125k max after json.dumps
    big = "x" * 130_000
    payload = {"big": big}
    monkeypatch.setattr(
        utils,
        "metamodel_to_summary",
        lambda m: _FakeMetamodelSummary(payload),
        raising=True,
    )

    fake_parts = ["INLINE-A", BinaryContent(data=b"pdf", media_type="application/pdf")]
    seen = {"paths": None}
    monkeypatch.setattr(
        utils,
        "build_mixed_user_parts",
        lambda paths: seen.update({"paths": list(paths)}) or fake_parts,
        raising=True,
    )

    paths = ["doc1.pdf", "evidence.md"]
    out = utils.build_patch_messages(
        user_prompt="Add stoichiometry constraints.",
        input_file_paths=paths,
        ontology_name="Chem",
        metamodel=object(),
    )

    # Preface is first; IMPORTANT line second; parts follow
    assert isinstance(out[0], str)
    assert (
        "IMPORTANT: The data/information for your produced patch should come from the following files!"
        in out[1]
    )
    assert out[2:] == fake_parts
    assert seen["paths"] == paths

    pre = out[0]
    # Truncation marker and note must be present
    assert "[...summary truncated...]" in pre
    assert "NOTE: Summary was truncated for brevity" in pre

    # JSON fenced block exists and is followed by the "User request" section
    start = pre.find("```json\n")
    assert start != -1
    end = pre.find("\n```", start + 1)
    assert end != -1
    json_block = pre[start + len("```json\n") : end]
    # The block should be the beginning of the truncated JSON (not asserting full equality)
    assert json_block.startswith('{"big":"x')

    tail = pre[end + len("\n```") :]
    assert "User request for changes:\nAdd stoichiometry constraints." in tail


def test_build_patch_messages_no_files_keeps_single_message(monkeypatch):
    monkeypatch.setattr(
        utils,
        "metamodel_to_summary",
        lambda m: _FakeMetamodelSummary({"a": 1}),
        raising=True,
    )
    out = utils.build_patch_messages("Change x", [], "Onto", metamodel=object())
    assert isinstance(out, list) and len(out) == 1
    assert out[0].startswith(
        "You are to propose a patch for the existing ontology: Onto."
    )
    assert "IMPORTANT:" not in out[0]


# ==========================================================
# ==================== Review File Generation ==============
# ==========================================================


def test_output_generation_review_happy(tmp_path: Path, monkeypatch):
    # Arrange paths (we pass stems; helper appends suffixes)
    review = tmp_path / "review"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Previous iteration files should be removed without error
    (tmp_path / "review_0.json").write_text("stale", encoding="utf-8")
    (tmp_path / "pretty_0.txt").write_text("stale", encoding="utf-8")
    (tmp_path / "script_0.py").write_text("stale", encoding="utf-8")

    # Track calls
    calls = {"pretty": None, "dump": None, "post": None, "setver": None}

    # pretty print just writes a marker file; assert it was called with exact path string
    def fake_pretty(schema, path_str):
        calls["pretty"] = path_str
        Path(path_str).write_text("PRETTY!", encoding="utf-8")

    # metamodel conversion pipeline is mocked and returns sentinels
    monkeypatch.setattr(
        utils, "ontology_schema_to_metamodel", lambda s: {"MM": True}, raising=True
    )
    monkeypatch.setattr(
        utils, "post_process_metamodel", lambda mm: ("OOD", "SIC"), raising=True
    )

    # dump_to_py should write a starting .py so the version bump can edit it
    def fake_dump(mm, ood, sic, ttl, out_py, fresh_llm_generation=False):
        calls["dump"] = (mm, ood, sic, ttl, out_py, fresh_llm_generation)
        Path(out_py).write_text(
            "# generated\n__OWL_VERSION__='0.0.1'\n", encoding="utf-8"
        )

    monkeypatch.setattr(utils, "dump_to_py", fake_dump, raising=True)
    monkeypatch.setattr(
        utils, "pretty_print_ontology_schema", fake_pretty, raising=True
    )

    # cst.parse_module returns an object with .code
    class _Mod:
        def __init__(self, code):
            self.code = code

    monkeypatch.setattr(utils.cst, "parse_module", lambda txt: _Mod(txt), raising=True)

    # set_owl_version_info returns a new module object with updated code
    def fake_setver(mod, ont_name, ver):
        calls["setver"] = (ont_name, ver)
        return _Mod(mod.code + f"\n# dev-version: {ver}\n")

    monkeypatch.setattr(utils, "set_owl_version_info", fake_setver, raising=True)

    # Act
    schema = _DummyOntologySchema(name="MyOnt")
    out_json, out_txt, out_py = utils.output_generation_review(
        schema, 1, review, pretty, script
    )

    # Assert file names
    assert out_json == str(tmp_path / "review_1.json")
    assert out_txt == str(tmp_path / "pretty_1.txt")
    assert out_py == str(tmp_path / "script_1.py")

    # Old ones removed
    assert not (tmp_path / "review_0.json").exists()
    assert not (tmp_path / "pretty_0.txt").exists()
    assert not (tmp_path / "script_0.py").exists()

    # JSON content is schema dump
    assert json.loads(Path(out_json).read_text(encoding="utf-8")) == {"ok": True}
    # Pretty file was written by our fake
    assert Path(out_txt).read_text(encoding="utf-8") == "PRETTY!"

    # dump_to_py called with expected arguments
    assert calls["dump"][0] == {"MM": True}
    assert calls["dump"][1] == "OOD"
    assert calls["dump"][2] == "SIC"
    assert calls["dump"][3] == "mock_input.ttl"
    assert calls["dump"][4] == out_py
    assert calls["dump"][5] is True

    # Version bump applied to file
    code = Path(out_py).read_text(encoding="utf-8")
    assert "# dev-version: 0.0.1-dev1" in code
    assert calls["setver"] == ("MyOnt", "0.0.1-dev1")


def test_output_generation_review_dev_bump_failure_is_nonfatal(
    tmp_path: Path, monkeypatch
):
    review = tmp_path / "review"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Stubs similar to above
    monkeypatch.setattr(
        utils, "ontology_schema_to_metamodel", lambda s: {"MM": True}, raising=True
    )
    monkeypatch.setattr(
        utils, "post_process_metamodel", lambda mm: ("OOD", "SIC"), raising=True
    )
    monkeypatch.setattr(
        utils,
        "pretty_print_ontology_schema",
        lambda s, p: Path(p).write_text("PRETTY", encoding="utf-8"),
        raising=True,
    )
    monkeypatch.setattr(
        utils,
        "dump_to_py",
        lambda *a, **k: Path(a[4]).write_text("# base\n", encoding="utf-8"),
        raising=True,
    )

    class _Mod:
        def __init__(self, code):
            self.code = code

    monkeypatch.setattr(utils.cst, "parse_module", lambda txt: _Mod(txt), raising=True)
    # Make version bump throw -> function should swallow and proceed
    monkeypatch.setattr(
        utils,
        "set_owl_version_info",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        raising=True,
    )

    out_json, out_txt, out_py = utils.output_generation_review(
        _DummyOntologySchema(), 1, review, pretty, script
    )
    # Still wrote files
    assert Path(out_json).exists() and Path(out_txt).exists() and Path(out_py).exists()
    # Code remains base (no dev comment added)
    assert "# dev-version:" not in Path(out_py).read_text(encoding="utf-8")


def test_output_patch_review_success_with_prev_version_and_bump_and_tuple_return(
    tmp_path: Path, monkeypatch
):
    iteration = 2
    review = tmp_path / "review"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Create previous iteration files to ensure they are removed
    (tmp_path / "review_1.json").write_text("stale", encoding="utf-8")
    (tmp_path / "pretty_1.txt").write_text("stale", encoding="utf-8")
    prev_py = tmp_path / "script_1.py"
    prev_py.write_text("# prev\n", encoding="utf-8")

    # fake CST module and helpers
    class _Mod:
        def __init__(self, code):
            self.code = code

    monkeypatch.setattr(utils.cst, "parse_module", lambda txt: _Mod(txt), raising=True)
    # First call (prev) returns version; later call we won't use because prev_version found
    monkeypatch.setattr(
        utils, "get_owl_version_info", lambda mod, name: "0.0.1", raising=True
    )
    # bump the version
    monkeypatch.setattr(
        utils, "bump_for_preview", lambda cur: "0.0.2-dev2", raising=True
    )
    # set version and then upsert docstring returns a tuple to hit tuple branch
    monkeypatch.setattr(
        utils,
        "set_owl_version_info",
        lambda mod, name, ver: _Mod(mod.code + f"\n# v={ver}"),
        raising=True,
    )
    monkeypatch.setattr(
        utils,
        "upsert_class_docstring_bump",
        lambda mod, name, ver: (_Mod(mod.code + "\n# docset"), "x"),
        raising=True,
    )

    # OGMPatchApplier stub
    class _Applier:
        def __init__(self, patch_schema, ontology_name, metamodel):
            self.patch_schema = patch_schema
            self.ontology_name = ontology_name
            self.metamodel = metamodel

        def apply_to_source(self, source_code, insert_after=None):
            return "# patched code\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", _Applier, raising=True)

    # pretty print function for patch
    pretty_calls = {}

    def fake_pretty(patch_schema, ont_name, path_str):
        pretty_calls["args"] = (ont_name, path_str)
        Path(path_str).write_text("PATCH PRETTY", encoding="utf-8")

    monkeypatch.setattr(
        utils, "pretty_print_ontology_patch_schema", fake_pretty, raising=True
    )

    # Act
    out_json, out_txt, preview_file, preview_code = utils.output_patch_review(
        _DummyPatchSchema(),
        iteration,
        "MyOnt",
        metamodel={"M": 1},
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="# src",
    )

    # Assert cleanup
    assert not (tmp_path / "review_1.json").exists()
    assert not (tmp_path / "pretty_1.txt").exists()
    assert not (tmp_path / "script_1.py").exists()

    # Review + pretty were written
    assert json.loads(Path(out_json).read_text(encoding="utf-8")) == {"patch": True}
    assert Path(out_txt).read_text(encoding="utf-8") == "PATCH PRETTY"

    # Preview file and code returned
    assert preview_file == str(tmp_path / "script_2.py")
    assert "# patched code" in preview_code

    # Written file contains the version bump and docstring update
    written = Path(preview_file).read_text(encoding="utf-8")
    assert "# v=0.0.2-dev2" in written
    assert "# docset" in written

    # Pretty call args sanity
    assert pretty_calls["args"][0] == "MyOnt"
    assert pretty_calls["args"][1] == str(tmp_path / "pretty_2.txt")


def test_pretty_print_ontology_patch_schema_writes_file(tmp_path):
    out = tmp_path / "patch_pretty.txt"
    patch = OntologyPatchSchema(
        patch_description="hello",
        add_classes=[],
        add_object_properties=[],
        add_datatype_properties=[],
        extend_classes=[],
    )

    utils.pretty_print_ontology_patch_schema(patch, "Chem", str(out))

    text = out.read_text(encoding="utf-8")
    assert out.exists()
    assert "ONTOLOGY PATCH FOR: Chem" in text
    assert "======== PATCH DESCRIPTION ========" in text
    assert "hello" in text
    # also exercise the summary section headers even when lists are empty
    assert "======== SUMMARY STATISTICS ========" in text


def test_output_patch_review_prev_version_extraction_success(tmp_path, monkeypatch):
    """
    Covers the 'previous preview' branch in output_patch_review:
      - prev_py exists (iteration = 2 -> looks for script_1.py)
      - cst.parse_module succeeds (we count the call)
      - get_owl_version_info is called and returns a value
    """
    review = tmp_path / "rev"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Previous preview so the branch runs
    prev = Path(f"{script}_1.py")
    prev.write_text("class Foo:\n    pass\n", encoding="utf-8")

    # Minimal patch schema + dummy metamodel
    patch_schema = SimpleNamespace(
        model_dump_json=lambda indent=3: "{}",
        patch_description="desc",
        add_object_properties=[],
        add_datatype_properties=[],
        add_classes=[],
        extend_classes=[],
    )
    dummy_mm = object()

    # Applier returns valid code for the *current* preview
    class DummyApplier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, source_code, insert_after=None):
            return "class Bar:\n    pass\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", DummyApplier, raising=True)

    # Make version-bump helpers no-ops to avoid unrelated branches
    monkeypatch.setattr(utils, "bump_for_preview", lambda v: v, raising=True)
    monkeypatch.setattr(
        utils, "set_owl_version_info", lambda mod, name, v: mod, raising=True
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, name, v: mod, raising=True
    )

    # Count that the previous-preview was parsed
    parse_calls = {"count": 0}
    real_parse = utils.cst.parse_module

    def parse_counter(src: str):
        parse_calls["count"] += 1
        return real_parse(src)

    monkeypatch.setattr(utils.cst, "parse_module", parse_counter, raising=True)

    # Count that get_owl_version_info was called
    info_calls = {"count": 0}

    def fake_get_owl_version_info(mod, name):
        info_calls["count"] += 1
        return "0.0.9"

    monkeypatch.setattr(
        utils, "get_owl_version_info", fake_get_owl_version_info, raising=True
    )

    json_path, pretty_path_out, preview_file, patch_code = utils.output_patch_review(
        patch_schema=patch_schema,
        iteration=2,  # ensures previous-preview branch runs
        ontology_name="Onto",
        metamodel=dummy_mm,
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="class Start:\n    pass\n",
    )

    # Outputs produced
    assert Path(json_path).exists()
    assert Path(pretty_path_out).exists()
    assert Path(preview_file).exists()
    assert isinstance(patch_code, str) and "class Bar" in patch_code

    # Prove the prev-version block executed (no need to inspect mod.code)
    assert parse_calls["count"] == 1
    assert info_calls["count"] == 1


def test_output_patch_review_prev_version_branch_success(tmp_path, monkeypatch):
    """
    Covers the 'if iteration > 1 and prev_py.exists()' branch (success path).
    Ensures cst.parse_module is called and get_owl_version_info runs.
    """
    review = tmp_path / "rev"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Create previous preview so the branch runs (iteration=2 -> looks for script_1.py)
    prev = Path(f"{script}_1.py")
    prev.write_text("class Foo:\n    pass\n", encoding="utf-8")

    # Minimal patch schema + dummy metamodel
    patch_schema = SimpleNamespace(
        model_dump_json=lambda indent=3: "{}",
        patch_description="desc",
        add_object_properties=[],
        add_datatype_properties=[],
        add_classes=[],
        extend_classes=[],
    )
    dummy_mm = object()

    # Make the applier produce a valid current preview body
    class DummyApplier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, source_code, insert_after=None):
            return "class Bar:\n    pass\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", DummyApplier, raising=True)

    # Keep version-bump helpers as identity to avoid unrelated branches
    monkeypatch.setattr(utils, "bump_for_preview", lambda v: v, raising=True)
    monkeypatch.setattr(
        utils, "set_owl_version_info", lambda mod, name, v: mod, raising=True
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, name, v: mod, raising=True
    )

    # Count calls made inside the 'try:' body
    parse_calls = {"count": 0}
    real_parse = utils.cst.parse_module

    def parse_counter(src: str):
        parse_calls["count"] += 1
        return real_parse(src)

    monkeypatch.setattr(utils.cst, "parse_module", parse_counter, raising=True)

    info_calls = {"count": 0}
    monkeypatch.setattr(
        utils,
        "get_owl_version_info",
        lambda mod, name: info_calls.__setitem__("count", info_calls["count"] + 1)
        or "0.0.9",
        raising=True,
    )

    json_path, pretty_path_out, preview_file, patch_code = utils.output_patch_review(
        patch_schema=patch_schema,
        iteration=2,  # ensures previous-preview branch runs
        ontology_name="Onto",
        metamodel=dummy_mm,
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="class Start:\n    pass\n",
    )

    # Outputs exist
    assert Path(json_path).exists()
    assert Path(pretty_path_out).exists()
    assert Path(preview_file).exists()
    assert isinstance(patch_code, str) and "class Bar" in patch_code

    # Prove the 'try:' lines executed
    assert parse_calls["count"] == 1
    assert info_calls["count"] == 1


def test_output_patch_review_prev_version_branch_exception(tmp_path, monkeypatch):
    """
    Covers the prev-version branch but forces ONLY the first parse (previous file)
    to raise, so the 'except: pass' is executed while the preview still succeeds.
    """
    review = tmp_path / "rev"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Ensure previous preview exists so the branch runs (iteration=2 -> script_1.py)
    prev = Path(f"{script}_1.py")
    prev_src = "class Foo:\n    pass\n"
    prev.write_text(prev_src, encoding="utf-8")

    # Minimal patch schema + dummy metamodel
    patch_schema = SimpleNamespace(
        model_dump_json=lambda indent=3: "{}",
        patch_description="desc",
        add_object_properties=[],
        add_datatype_properties=[],
        add_classes=[],
        extend_classes=[],
    )
    dummy_mm = object()

    # Applier returns a valid new script body
    class DummyApplier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, source_code, insert_after=None):
            return "class Baz:\n    pass\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", DummyApplier, raising=True)

    # Make version-bump helpers no-ops (keep focus on the prev-version block)
    monkeypatch.setattr(utils, "bump_for_preview", lambda v: v, raising=True)
    monkeypatch.setattr(
        utils, "set_owl_version_info", lambda mod, name, v: mod, raising=True
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, name, v: mod, raising=True
    )

    # Conditional monkeypatch: raise ONLY when parsing the previous file,
    # not when parsing the new patch code.
    real_parse = utils.cst.parse_module

    def parse_prev_only(src: str):
        if src == prev_src:  # this is the prev file read_text()
            raise ValueError("boom")  # triggers the small 'except: pass' branch
        return real_parse(src)

    monkeypatch.setattr(utils.cst, "parse_module", parse_prev_only, raising=True)

    json_path, pretty_path_out, preview_file, patch_code = utils.output_patch_review(
        patch_schema=patch_schema,
        iteration=2,
        ontology_name="Onto",
        metamodel=dummy_mm,
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="class Start:\n    pass\n",
    )

    # Outputs still produced; preview_file must not be None
    assert Path(json_path).exists()
    assert Path(pretty_path_out).exists()
    assert preview_file and Path(preview_file).exists()
    assert isinstance(patch_code, str) and "class Baz" in patch_code


def test_output_patch_review_prev_version_extraction_failure_is_ignored(
    tmp_path, monkeypatch
):
    review = tmp_path / "rev"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Create a previous preview file (iteration-1) whose parse will fail
    prev = Path(f"{script}_1.py")
    prev.write_text("class Foo:\n    pass  # PREV_ONLY", encoding="utf-8")

    # Minimal patch schema + dummy metamodel
    patch_schema = SimpleNamespace(
        model_dump_json=lambda indent=3: "{}",
        patch_description="desc",
        add_object_properties=[],
        add_datatype_properties=[],
        add_classes=[],
        extend_classes=[],
    )
    dummy_mm = object()

    # Applier returns valid code for the *current* preview (iteration=2)
    class DummyApplier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, source_code, insert_after=None):
            return "class Bar:\n    pass\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", DummyApplier, raising=True)

    # Make version bump helpers no-ops
    monkeypatch.setattr(utils, "bump_for_preview", lambda v: v, raising=True)
    monkeypatch.setattr(
        utils, "set_owl_version_info", lambda mod, name, v: mod, raising=True
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, name, v: mod, raising=True
    )

    # Raise only when parsing the *previous* preview (contains PREV_ONLY)
    real_parse = cst.parse_module

    def fake_parse(code: str):
        if "PREV_ONLY" in code:
            raise ValueError("boom")  # hits lines 608–612
        return real_parse(code)

    monkeypatch.setattr(utils.cst, "parse_module", fake_parse, raising=True)

    json_path, pretty_path_out, preview_file, patch_code = utils.output_patch_review(
        patch_schema=patch_schema,
        iteration=2,  # ensures previous-preview branch runs
        ontology_name="Onto",
        metamodel=dummy_mm,
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="class Start:\n    pass\n",
    )

    # Outputs still produced despite the exception on previous preview parse
    assert Path(json_path).exists()
    assert Path(pretty_path_out).exists()
    assert Path(preview_file).exists()
    assert isinstance(patch_code, str) and "class Bar" in patch_code


def test_output_patch_review_prev_preview_parse_failure_is_ignored(
    tmp_path, monkeypatch
):
    review = tmp_path / "rev"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Create a previous preview file (iteration-1) with content that will fail CST parse
    prev = Path(f"{script}_1.py")
    prev.write_text("THIS WILL BREAK CST PARSE", encoding="utf-8")

    # Minimal patch schema (we're not exercising validation here)
    patch_schema = SimpleNamespace(
        model_dump_json=lambda indent=3: "{}",
        patch_description="desc",
        add_object_properties=[],
        add_datatype_properties=[],
        add_classes=[],
        extend_classes=[],
    )
    dummy_mm = object()

    # Applier that returns valid code so the *current* parse succeeds
    class DummyApplier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, source_code, insert_after=None):
            return "class Foo:\n    pass\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", DummyApplier, raising=True)
    monkeypatch.setattr(utils, "bump_for_preview", lambda v: v, raising=True)
    monkeypatch.setattr(
        utils, "set_owl_version_info", lambda mod, name, v: mod, raising=True
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, name, v: mod, raising=True
    )

    real_parse = cst.parse_module

    # Make CST parsing fail ONLY for the previous preview content, succeed otherwise
    def _parse(code):
        if "THIS WILL BREAK" in code:
            raise ValueError("boom")  # triggers lines 608-612 (except: pass)
        return real_parse(code)

    # Patch the cst imported inside ontology_agent_utils
    monkeypatch.setattr(utils.cst, "parse_module", _parse, raising=True)

    json_path, pretty_path_out, preview_file, patch_code = utils.output_patch_review(
        patch_schema=patch_schema,
        iteration=2,
        ontology_name="Onto",
        metamodel=dummy_mm,
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="class Foo:\n    pass\n",
    )

    assert Path(json_path).exists()
    assert Path(pretty_path_out).exists()
    assert Path(preview_file).exists()
    assert isinstance(patch_code, str) and "class Foo" in patch_code


def test_output_patch_review_failure_path_keeps_json_and_pretty(
    tmp_path: Path, monkeypatch, capsys
):
    review = tmp_path / "review"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Patch applier that raises
    class _Applier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, *a, **k):
            raise RuntimeError("boom")

    monkeypatch.setattr(utils, "OGMPatchApplier", _Applier, raising=True)

    # Minimal stubs
    monkeypatch.setattr(
        utils.cst,
        "parse_module",
        lambda txt: types.SimpleNamespace(code=txt),
        raising=True,
    )
    monkeypatch.setattr(
        utils, "get_owl_version_info", lambda *a, **k: None, raising=True
    )
    monkeypatch.setattr(utils, "bump_for_preview", lambda cur: "X", raising=True)
    monkeypatch.setattr(
        utils,
        "set_owl_version_info",
        lambda mod, *a, **k: types.SimpleNamespace(code=mod.code),
        raising=True,
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, *a, **k: mod, raising=True
    )
    monkeypatch.setattr(
        utils,
        "pretty_print_ontology_patch_schema",
        lambda ps, name, p: Path(p).write_text("PP", encoding="utf-8"),
        raising=True,
    )

    out_json, out_txt, preview_file, preview_code = utils.output_patch_review(
        _DummyPatchSchema(),
        1,
        "Ont",
        metamodel={},
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="#src",
    )

    # Preview failed -> None values, but JSON and pretty exist
    assert preview_file is None and preview_code is None
    assert Path(out_json).exists() and Path(out_txt).exists()
    # A warning should have been printed
    captured = capsys.readouterr()
    assert "Could not render script preview" in captured.out


def test_output_patch_review_no_prev_version_and_bump_valueerror(
    tmp_path: Path, monkeypatch
):
    review = tmp_path / "review"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # No prev file; get_owl_version_info will be called on current mod and return None
    monkeypatch.setattr(
        utils.cst,
        "parse_module",
        lambda txt: types.SimpleNamespace(code=txt),
        raising=True,
    )
    monkeypatch.setattr(
        utils, "get_owl_version_info", lambda mod, name: None, raising=True
    )

    # bump_for_preview raises ValueError -> should be swallowed (no bump)
    monkeypatch.setattr(
        utils,
        "bump_for_preview",
        lambda cur: (_ for _ in ()).throw(ValueError("no bump")),
        raising=True,
    )
    monkeypatch.setattr(
        utils,
        "set_owl_version_info",
        lambda mod, *a, **k: types.SimpleNamespace(code=mod.code + "\n# set"),
        raising=True,
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, *a, **k: mod, raising=True
    )

    class _Applier:
        def apply_to_source(self, source_code, insert_after=None):
            return "# patched\n"

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(utils, "OGMPatchApplier", _Applier, raising=True)
    monkeypatch.setattr(
        utils,
        "pretty_print_ontology_patch_schema",
        lambda ps, name, p: Path(p).write_text("PP", encoding="utf-8"),
        raising=True,
    )

    out_json, out_txt, preview_file, preview_code = utils.output_patch_review(
        _DummyPatchSchema(),
        1,
        "Ont",
        metamodel={},
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="#src",
    )

    # Preview still produced; code is from applier (no enforced bump string required)
    assert preview_file == str(tmp_path / "script_1.py")
    assert "# patched" in preview_code
    assert Path(preview_file).exists()


def test_output_patch_review_prev_parse_failure_is_ignored(tmp_path, monkeypatch):
    review = tmp_path / "rev"
    pretty = tmp_path / "pretty"
    script = tmp_path / "script"

    # Create "previous preview" file for iteration=2 so the prev-parse branch runs
    prev = Path(f"{script}_1.py")
    prev.write_text("THIS WILL BREAK CST PARSE", encoding="utf-8")

    # Prepare a tiny OntologyPatchSchema without touching real types by monkeypatching OGMPatchApplier
    class DummyApplier:
        def __init__(self, *a, **k):
            pass

        def apply_to_source(self, source_code, insert_after=None):
            return "class Foo:\n    pass\n"

    monkeypatch.setattr(utils, "OGMPatchApplier", DummyApplier, raising=True)

    # Let bump/version helpers pass through (no change)
    monkeypatch.setattr(utils, "bump_for_preview", lambda v: v, raising=True)
    monkeypatch.setattr(
        utils, "set_owl_version_info", lambda mod, name, v: mod, raising=True
    )
    monkeypatch.setattr(
        utils, "upsert_class_docstring_bump", lambda mod, name, v: mod, raising=True
    )

    # Patch CST parse to fail ONLY for the previous file content, succeed otherwise
    real_parse = cst.parse_module

    def _parse(code):
        if "THIS WILL BREAK" in code:
            raise ValueError("boom")
        return real_parse(code)

    monkeypatch.setattr(cst, "parse_module", _parse, raising=True)

    # Minimal dummy schema and metamodel surrogates via SimpleNamespace to avoid importing full stack
    patch_schema = SimpleNamespace(
        model_dump_json=lambda indent=3: "{}",
        patch_description="desc",
        add_object_properties=[],
        add_datatype_properties=[],
        add_classes=[],
        extend_classes=[],
    )
    # The function only passes metamodel into the applier; our DummyApplier ignores it.
    dummy_mm = object()

    out = utils.output_patch_review(
        patch_schema=patch_schema,
        iteration=2,
        ontology_name="Onto",
        metamodel=dummy_mm,
        review_path=review,
        pretty_path=pretty,
        script_path=script,
        source_code="class Foo:\n    pass\n",
    )
    # Still returns paths/preview even though prev parse exploded
    json_path, pretty_path_out, preview_file, patch_code = out
    assert Path(json_path).exists()
    assert Path(pretty_path_out).exists()
    assert Path(preview_file).exists()
    assert isinstance(patch_code, str)


# ==========================================================
# ==================== Pretty Printing =====================
# ==========================================================


def test_inheritance_tree_single_chain_depth_and_connectors():
    # A <- B <- C (A is root)
    A = ClassDefinition(
        name="A",
        superclasses=[],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    B = ClassDefinition(
        name="B",
        superclasses=["A"],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    C = ClassDefinition(
        name="C",
        superclasses=["B"],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )

    sch = _ontology_schema([C, A, B])  # order should not matter
    lines = utils._format_inheritance_tree(sch)
    # Expect a single tree with proper connectors and spacing
    assert lines == [
        "  └── A",
        "      └── B",
        "          └── C",
    ]


def test_inheritance_tree_multiple_roots_and_sorted_children():
    # Roots: A and E. Under A: B and C (sorted), under B: D.
    A = ClassDefinition(
        name="A",
        superclasses=[],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    B = ClassDefinition(
        name="B",
        superclasses=["A"],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    C = ClassDefinition(
        name="C",
        superclasses=["A"],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    D = ClassDefinition(
        name="D",
        superclasses=["B"],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    E = ClassDefinition(
        name="E",
        superclasses=[],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )

    sch = _ontology_schema([E, D, C, B, A])
    lines = utils._format_inheritance_tree(sch)
    # Two roots -> first root uses "├──", last root uses "└──"
    assert lines == [
        "  ├── A",
        "  │   ├── B",
        "  │   │   └── D",
        "  │   └── C",
        "  └── E",
    ]


def test_inheritance_tree_roots_sorted_lexicographically():
    # Three disconnected roots: A, M, Z (unsorted input)
    A = ClassDefinition(
        name="A",
        superclasses=[],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    M = ClassDefinition(
        name="M",
        superclasses=[],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    Z = ClassDefinition(
        name="Z",
        superclasses=[],
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )

    sch = _ontology_schema([Z, A, M])  # intentionally shuffled
    lines = utils._format_inheritance_tree(sch)

    # Roots must be sorted lexicographically; first two roots use '├──', last uses '└──'
    assert lines == [
        "  ├── A",
        "  ├── M",
        "  └── Z",
    ]


def test_format_class_minimal_fields():
    cls = ClassDefinition(
        name="Thing",
        superclasses=[],
        label=None,
        comment=None,
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    out = utils._format_class(cls)
    assert out == ["• Thing"]


def test_format_class_with_inheritance_label_comment_and_props():
    cls = ClassDefinition(
        name="Child",
        superclasses=["Parent1", "Parent2"],
        label="A child class",
        comment="Detailed description.",
        object_properties=["relA", "relB"],
        datatype_properties=["age", "symbol"],
        property_usage_restrictions=[],
    )
    out = utils._format_class(cls)

    # First line shows inheritance in declared order
    assert out[0] == "• Child ⊆ Parent1, Parent2"

    # Next lines show label / comment
    assert "    - Label: A child class" in out
    assert "    - Comment: Detailed description." in out

    # Properties combined in-order
    assert "    - Object Properties: relA, relB" in out
    assert "    - Datatype Properties: age, symbol" in out


def test_format_class_constraints_exact_min_max_and_range_variants():
    # Three constraints:
    # 1) exact only + scalar range
    r1 = PropertyUsageRestriction(
        property_name="p1",
        exact_cardinality=1,
        min_cardinality=None,
        max_cardinality=None,
        range_override="TypeA",
    )
    # 2) min/max + list range
    r2 = PropertyUsageRestriction(
        property_name="p2",
        exact_cardinality=None,
        min_cardinality=1,
        max_cardinality=2,
        range_override=["X", "Y"],
    )
    # 3) nothing set -> "none"
    r3 = PropertyUsageRestriction(
        property_name="p3",
        exact_cardinality=None,
        min_cardinality=None,
        max_cardinality=None,
        range_override=None,
    )

    cls = ClassDefinition(
        name="WithConstraints",
        superclasses=[],
        object_properties=["p1", "p2"],
        datatype_properties=["p3"],
        property_usage_restrictions=[r1, r2, r3],
        label=None,
        comment=None,
    )
    out = utils._format_class(cls)

    # Header
    assert out[0] == "• WithConstraints"
    # "Constraints:" section present
    assert any(line.strip() == "- Constraints:" for line in out)

    # Find constraint bullet lines (those starting with the bullet after stripping)
    lines = [line for line in out if line.strip().startswith("• ")]

    # p1: exactly + scalar range
    assert any(
        ("p1:" in line and "exactly 1" in line and "range: TypeA" in line)
        for line in lines
    )

    # p2: min + max + list range (accept any minor spacing/order differences)
    p2_lines = [line for line in lines if "p2:" in line]
    assert p2_lines, "p2 constraint line missing"
    pl = p2_lines[0]
    assert "min 1" in pl and "max 2" in pl and "[X, Y]" in pl

    # p3: none
    assert any(("p3:" in line and "none" in line) for line in lines)


def test_format_object_property_scalar_no_label_comment_non_transitive():
    p = _obj_prop(name="hasPart", range="Component", is_transitive=False)
    out = utils._format_object_property(p)

    # Leading empty line + formatted header
    assert out[0] == ""
    assert out[1] == "• hasPart -> Component"
    # No label/comment lines
    assert len(out) == 2


def test_format_object_property_list_transitive_with_label_and_comment():
    p = _obj_prop(
        name="relatedTo",
        range=["A", "B", "C"],
        is_transitive=True,
        label="relation",
        comment="spans A/B/C",
    )
    out = utils._format_object_property(p)

    assert out[0] == ""
    assert out[1] == "• relatedTo (transitive) -> [A, B, C]"
    assert "    - Label: relation" in out
    assert "    - Comment: spans A/B/C" in out


def test_format_datatype_property_scalar_no_facets_no_label_comment():
    p = _dt_prop(name="title", datatype_range="xsd:string")
    out = utils._format_datatype_property(p)

    assert out[0] == ""
    assert out[1] == "• title -> xsd:string"
    # No extra lines
    assert len(out) == 2


def test_format_datatype_property_list_range_with_label_comment():
    p = _dt_prop(
        name="valueType",
        datatype_range=["xsd:int", "xsd:float"],
        label="var type",
        comment="numeric range",
    )
    out = utils._format_datatype_property(p)

    assert out[0] == ""
    assert out[1] == "• valueType -> [xsd:int, xsd:float]"
    assert "    - Label: var type" in out
    assert "    - Comment: numeric range" in out


def test_format_datatype_property_string_facets_all_present():
    sf = SimpleNamespace(pattern="^A.*", length=5, minLength=2, maxLength=10)
    p = _dt_prop(name="code", datatype_range="xsd:string", string_facets=sf)
    out = utils._format_datatype_property(p)

    assert out[1] == "• code -> xsd:string"
    # Single combined line in stable order used by the code
    line = next(line for line in out if line.startswith("    - String constraints: "))
    # Order enforced by the implementation (pattern, length, minLength, maxLength)
    assert "pattern: ^A.*" in line
    assert "length: 5" in line
    assert "minLength: 2" in line
    assert "maxLength: 10" in line


def test_format_datatype_property_string_facets_partial_and_empty_object_no_line():
    # Partial facets
    sf = SimpleNamespace(pattern=None, length=None, minLength=1, maxLength=None)
    p = _dt_prop(name="shortName", string_facets=sf)
    out = utils._format_datatype_property(p)
    line = [line for line in out if line.startswith("    - String constraints: ")]
    assert len(line) == 1
    assert "minLength: 1" in line[0]
    assert (
        "pattern:" not in line[0]
        and "length:" not in line[0]
        and "maxLength:" not in line[0]
    )

    # Empty facets object (all fields falsy) -> no constraints line at all
    empty_sf = SimpleNamespace(
        pattern=None, length=None, minLength=None, maxLength=None
    )
    p2 = _dt_prop(name="alias", string_facets=empty_sf)
    out2 = utils._format_datatype_property(p2)
    assert not any(line.startswith("    - String constraints: ") for line in out2)


def test_format_datatype_property_numeric_facets_mixed():
    nf = SimpleNamespace(
        minInclusive=0, maxInclusive=None, minExclusive=None, maxExclusive=10
    )
    p = _dt_prop(name="score", datatype_range="xsd:int", numeric_facets=nf)
    out = utils._format_datatype_property(p)

    assert out[1] == "• score -> xsd:int"
    line = next(line for line in out if line.startswith("    - Numeric constraints: "))
    # Only the set fields appear
    assert "min value (inclusive): 0" in line
    assert "max value (exclusive): 10" in line
    assert "max value (inclusive):" not in line
    assert "min value (exclusive):" not in line


def test_format_datatype_property_numeric_facets_all_and_empty_object_no_line():
    # All present
    nf_all = SimpleNamespace(
        minInclusive=1, maxInclusive=5, minExclusive=2, maxExclusive=4
    )
    p = _dt_prop(name="range", datatype_range="xsd:int", numeric_facets=nf_all)
    out = utils._format_datatype_property(p)
    line = next(line for line in out if line.startswith("    - Numeric constraints: "))
    assert "min value (inclusive): 1" in line
    assert "max value (inclusive): 5" in line
    assert "min value (exclusive): 2" in line
    assert "max value (exclusive): 4" in line

    # Empty numeric facets -> no line
    nf_empty = SimpleNamespace(
        minInclusive=None, maxInclusive=None, minExclusive=None, maxExclusive=None
    )
    p2 = _dt_prop(name="none", datatype_range="xsd:int", numeric_facets=nf_empty)
    out2 = utils._format_datatype_property(p2)
    assert not any(line.startswith("    - Numeric constraints: ") for line in out2)


def test_format_schema_minimal_no_optional_sections():
    # No comment, no classes, no props -> only header + summary
    sch = _schema_ns(
        name="MyOnt",
        comment=None,
        classes=[],
        obj_props=[],
        dt_props=[],
    )
    lines = utils._format_ontology_schema_for_print(sch)

    # Header
    assert lines[0] == "=" * 80
    assert lines[1] == "ONTOLOGY SCHEMA: MyOnt"
    assert lines[2] == "=" * 80

    # No description section
    assert not any("DESCRIPTION/COMMENT" in ln for ln in lines)

    # Summary section exists and counts are zero
    i = lines.index("======== SUMMARY STATISTICS ========")
    assert lines[i + 1] == "• Classes: 0"
    assert lines[i + 2] == "• Object Properties: 0"
    assert lines[i + 3] == "• Datatype Properties: 0"
    assert lines[i + 4] == "• Total Properties: 0"

    # No other sections
    assert not any("CLASS INHERITANCE TREE" in ln for ln in lines)
    assert not any("======== CLASSES" in ln for ln in lines)
    assert not any("======== OBJECT PROPERTIES" in ln for ln in lines)
    assert not any("======== DATATYPE PROPERTIES" in ln for ln in lines)


def test_format_schema_with_comment_inheritance_classes_and_props(monkeypatch):
    # Build a schema with everything present
    sch = _schema_ns(
        name="Chem",
        comment="Domain: chemistry.",
        classes=[
            SimpleNamespace(name="A", superclasses=[]),
            SimpleNamespace(name="B", superclasses=["A"]),
        ],
        obj_props=[
            SimpleNamespace(
                name="hasPart", range="A", is_transitive=False, label=None, comment=None
            )
        ],
        dt_props=[
            SimpleNamespace(
                name="symbol",
                datatype_range="xsd:string",
                label=None,
                comment=None,
                string_facets=None,
                numeric_facets=None,
            )
        ],
    )

    # Monkeypatch subordinate formatters to return stable markers
    monkeypatch.setattr(
        utils,
        "_format_inheritance_tree",
        lambda s: ["  └── A", "      └── B"],
        raising=True,
    )
    monkeypatch.setattr(
        utils, "_format_class", lambda c: [f"• CLASS {c.name}"], raising=True
    )
    monkeypatch.setattr(
        utils,
        "_format_object_property",
        lambda p: ["", f"• OBJ {p.name}"],
        raising=True,
    )
    monkeypatch.setattr(
        utils,
        "_format_datatype_property",
        lambda p: ["", f"• DT {p.name}"],
        raising=True,
    )

    lines = utils._format_ontology_schema_for_print(sch)

    # Description block included
    k = lines.index("======== DESCRIPTION/COMMENT ========")
    assert lines[k + 1] == "• Domain: chemistry."

    # Summary counts
    s = lines.index("======== SUMMARY STATISTICS ========")
    assert lines[s + 1] == "• Classes: 2"
    assert lines[s + 2] == "• Object Properties: 1"
    assert lines[s + 3] == "• Datatype Properties: 1"
    assert lines[s + 4] == "• Total Properties: 2"

    # Inheritance header has trailing newline per implementation, and tree inserted
    h = lines.index("======== CLASS INHERITANCE TREE ========\n")
    assert lines[h + 1 : h + 3] == ["  └── A", "      └── B"]

    # Classes section with spacing between classes (blank line between items)
    cidx = lines.index("======== CLASSES (2) ========")
    # Next lines should include two class blocks separated by a blank line
    # e.g., "... '• CLASS A', '', '• CLASS B' ..."
    assert "• CLASS A" in lines[cidx + 1 : cidx + 6]
    # ensure a blank line exists between class A and class B outputs
    a_pos = lines.index("• CLASS A")
    b_pos = lines.index("• CLASS B")
    assert "" in lines[a_pos + 1 : b_pos]

    # Object + datatype property sections with markers
    oidx = lines.index("======== OBJECT PROPERTIES (1) ========")
    assert lines[oidx + 1 : oidx + 3] == ["", "• OBJ hasPart"]

    didx = lines.index("======== DATATYPE PROPERTIES (1) ========")
    assert lines[didx + 1 : didx + 3] == ["", "• DT symbol"]


def test_pretty_print_ontology_schema_writes_file(tmp_path, monkeypatch):
    # Force the formatter to return a known body
    body = ["H1", "H2", "H3"]
    monkeypatch.setattr(
        utils, "_format_ontology_schema_for_print", lambda s: body, raising=True
    )

    out = tmp_path / "schema.txt"
    utils.pretty_print_ontology_schema(_schema_ns(name="X"), str(out))

    assert out.exists()
    assert out.read_text(encoding="utf-8") == "H1\nH2\nH3"


def test_format_patch_minimal_sections_absent():
    patch = SimpleNamespace(
        patch_description=None,
        add_classes=[],
        add_object_properties=[],
        add_datatype_properties=[],
        extend_classes=[],
    )
    lines = utils._format_ontology_patch_schema_for_print(patch, "Chem")

    # Header only + summary with zeros
    assert lines[0] == "=" * 80
    assert lines[1] == "ONTOLOGY PATCH FOR: Chem"
    assert lines[2] == "=" * 80

    # Summary statistics
    s = lines.index("======== SUMMARY STATISTICS ========")
    assert lines[s + 1] == "• Existing Classes Modified: 0"
    assert lines[s + 2] == "• New Classes: 0"
    assert lines[s + 3] == "• New Object Properties: 0"
    assert lines[s + 4] == "• New Datatype Properties: 0"
    assert lines[s + 5] == "• Total Number of New Properties: 0"

    # No other sections
    assert not any("PATCH DESCRIPTION" in ln for ln in lines)
    assert not any("======== NEW CLASSES" in ln for ln in lines)
    assert not any("======== NEW OBJECT PROPERTIES" in ln for ln in lines)
    assert not any("======== DATATYPE PROPERTIES (" in ln for ln in lines)
    assert not any("======== CHANGES TO EXISTING CLASSES" in ln for ln in lines)


def test_format_patch_full_with_all_sections(monkeypatch):
    patch = SimpleNamespace(
        patch_description="Add thermo bits",
        add_classes=[
            SimpleNamespace(
                name="New1",
                superclasses=[],
                object_properties=[],
                datatype_properties=[],
                property_usage_restrictions=[],
            ),
            SimpleNamespace(
                name="New2",
                superclasses=["New1"],
                object_properties=[],
                datatype_properties=[],
                property_usage_restrictions=[],
            ),
        ],
        add_object_properties=[
            SimpleNamespace(
                name="relatedTo",
                range=["A", "B"],
                is_transitive=True,
                label=None,
                comment=None,
            )
        ],
        add_datatype_properties=[
            SimpleNamespace(
                name="temperature",
                datatype_range="xsd:float",
                label=None,
                comment=None,
                string_facets=None,
                numeric_facets=None,
            )
        ],
        extend_classes=[
            _class_ext_ns(
                class_name="Existing",
                add_object_properties=["relatedTo"],
                add_datatype_properties=["temperature"],
            )
        ],
    )

    # Monkeypatch subordinate formatters to stable markers
    monkeypatch.setattr(
        utils, "_format_class", lambda c: [f"• NEWCLASS {c.name}"], raising=True
    )
    monkeypatch.setattr(
        utils,
        "_format_object_property",
        lambda p: ["", f"• NEWOBJ {p.name}"],
        raising=True,
    )
    monkeypatch.setattr(
        utils,
        "_format_datatype_property",
        lambda p: ["", f"• NEWDT {p.name}"],
        raising=True,
    )
    monkeypatch.setattr(
        utils,
        "_format_class_extension",
        lambda cx: [f"• EXT {cx.class_name}:"],
        raising=True,
    )

    lines = utils._format_ontology_patch_schema_for_print(patch, "Chem")

    # Header + description block
    assert "======== PATCH DESCRIPTION ========" in lines
    d = lines.index("======== PATCH DESCRIPTION ========")
    assert lines[d + 1] == "Add thermo bits"

    # Summary statistics
    s = lines.index("======== SUMMARY STATISTICS ========")
    assert lines[s + 1] == "• Existing Classes Modified: 1"
    assert lines[s + 2] == "• New Classes: 2"
    assert lines[s + 3] == "• New Object Properties: 1"
    assert lines[s + 4] == "• New Datatype Properties: 1"
    assert lines[s + 5] == "• Total Number of New Properties: 2"

    # New classes section with markers and spacing
    c = lines.index("======== NEW CLASSES (2) ========")
    assert "• NEWCLASS New1" in lines[c + 1 : c + 6]
    assert "• NEWCLASS New2" in lines[c + 1 : c + 8]
    # blank line between class blocks
    n1 = lines.index("• NEWCLASS New1")
    n2 = lines.index("• NEWCLASS New2")
    assert "" in lines[n1 + 1 : n2]

    # New object properties
    o = lines.index("======== NEW OBJECT PROPERTIES (1) ========")
    assert lines[o + 1 : o + 3] == ["", "• NEWOBJ relatedTo"]

    # New datatype properties
    d2 = lines.index("======== DATATYPE PROPERTIES (1) ========")
    assert lines[d2 + 1 : d2 + 3] == ["", "• NEWDT temperature"]

    # Extensions section
    e = lines.index("======== CHANGES TO EXISTING CLASSES (1) ========")
    assert lines[e + 1] == "• EXT Existing:"


def test_pretty_print_ontology_patch_schema_writes_file_with_monkeypatch(
    tmp_path, monkeypatch
):
    body = ["A", "B", "C"]
    monkeypatch.setattr(
        utils,
        "_format_ontology_patch_schema_for_print",
        lambda s, n: body,
        raising=True,
    )

    out = tmp_path / "patch.txt"
    utils.pretty_print_ontology_patch_schema(SimpleNamespace(), "Ont", str(out))

    assert out.exists()
    assert out.read_text(encoding="utf-8") == "A\nB\nC"


def test_format_class_extension_minimal_only_header():
    cx = _class_ext_ns(class_name="Thing")
    out = utils._format_class_extension(cx)
    assert out == ["• Thing:"]


def test_format_class_extension_full_with_constraints():
    # Three restrictions mirroring class-format tests
    r1 = SimpleNamespace(
        property_name="p1",
        exact_cardinality=1,
        min_cardinality=None,
        max_cardinality=None,
        range_override="TypeA",
    )
    r2 = SimpleNamespace(
        property_name="p2",
        exact_cardinality=None,
        min_cardinality=1,
        max_cardinality=2,
        range_override=["X", "Y"],
    )
    r3 = SimpleNamespace(
        property_name="p3",
        exact_cardinality=None,
        min_cardinality=None,
        max_cardinality=None,
        range_override=None,
    )

    cx = _class_ext_ns(
        class_name="Ext",
        add_labels=["L1", "L2"],
        add_comments=["C1"],
        add_object_properties=["relA", "relB"],
        add_datatype_properties=["age", "mass"],
        property_usage_restrictions=[r1, r2, r3],
    )
    out = utils._format_class_extension(cx)

    # Header
    assert out[0] == "• Ext:"
    # Labels/comments
    assert "    - New Labels: ['L1', 'L2']" in out
    assert "    - New Comments: ['C1']" in out
    # Props
    assert "    - Added Object Properties: relA, relB" in out
    assert "    - Added Datatype Properties: age, mass" in out
    # Constraint header and bullets
    assert any(line.strip() == "- Constraints:" for line in out)
    bullets = [line for line in out if line.strip().startswith("• ")]
    assert any("p1: exactly 1, range: TypeA" in line for line in bullets)
    assert any("p2: min 1, max 2, range: [X, Y]" in line for line in bullets)
    assert any("p3: none" in line for line in bullets)
