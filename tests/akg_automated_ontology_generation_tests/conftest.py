import sys
import types


class MockMetamodel:
    def __init__(self, ontologies, classes, properties):
        self.ontologies = list(ontologies)
        self.classes = list(classes)
        self.properties = list(properties)


def make_mock_ontology_schema(has_props: bool) -> dict:
    """
    Build a dict suitable for OntologySchema.model_validate that passes
    all earlier validators (inheritance, ranges, refs, etc.).
    """
    data = {
        "name": "PipeTest",
        "classes": [
            {"name": "X"},
        ],
        "object_properties": [],
        "datatype_properties": [],
        "comment": None,
    }
    if has_props:
        # Declare a global object prop and a datatype prop; the class uses them
        data["object_properties"] = [{"name": "hasX", "range": "X"}]
        data["datatype_properties"] = [{"name": "value", "datatype_range": "int"}]
        # Add usage to the class
        data["classes"][0]["object_properties"] = ["hasX"]
        data["classes"][0]["datatype_properties"] = ["value"]
    return data


def install_metamodel_pipeline(
    monkeypatch,
    *,
    metamodel: MockMetamodel,
    ordered_data: list | tuple,
    raise_in: str | None = None
):
    """
    Install fake pipeline modules so the OntologySchema validator imports them.
    - metamodel: object returned by ontology_schema_to_metamodel
    - ordered_data: first element of the tuple returned by post_process_metamodel
    - raise_in: "convert" | "post" | None
    """
    # Fake converter module
    mod_convert = types.ModuleType(
        "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels"
    )

    def _conv(_schema):
        if raise_in == "convert":
            raise RuntimeError("converter failed!")
        return metamodel

    mod_convert.ontology_schema_to_metamodel = _conv

    # Fake post-processor module
    mod_post = types.ModuleType("akg.parser.metamodel_post_processor")

    def _post(mm):
        if raise_in == "post":
            raise ValueError("post process failed!")
        # The real returns: (ordered_ontology_data, sorted_instances_and_classes)
        return ordered_data, ("instances", "classes")

    mod_post.post_process_metamodel = _post

    # Publish into sys.modules at the exact import paths the validator uses
    monkeypatch.setitem(
        sys.modules,
        "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels",
        mod_convert,
    )
    monkeypatch.setitem(
        sys.modules,
        "akg.parser.metamodel_post_processor",
        mod_post,
    )
