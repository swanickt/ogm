from __future__ import annotations

import json
import threading
import time
import uuid
import warnings
from typing import Annotated, ClassVar, ForwardRef, List, Optional, Set
from typing import get_origin, get_args, Union
from typing import Literal as TypingLiteral

import pytest
from pydantic import Field, create_model
from pydantic_core._pydantic_core import ValidationError
from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, URIRef

from grafico.akg.ogm.exceptions import ShallowObjectError
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
    ObjectProperty,
    ObjectState,
    TransitiveProperty,
)
from grafico.akg.query import RdflibClient

# =====================================================================================================================================================================
# The content of this file is modified from the following repository (twa - The World Avatar, see https://github.com/TheWorldAvatar/baselib):
# https://github.com/TheWorldAvatar/baselib/blob/cfcc8cce114fff05dcec5845678d450cd272ac36/python_wrapper/tests/test_base_ontology.py
# The purpose of modification is to:
# - Improve Pythonic design
# - Remove dependencies on Java libraries
# - Ensure compatibility with the latest version of Pydantic AI
# - Make it more lightweight
# The implemented modifications introduce breaking changes to the original code, so the development is done separately here
# In the future, this file could be opened as a pull request to the original repository
# Or as a pull request to the pydantic-ai repository
# =====================================================================================================================================================================
# The original license is reproduced below (https://github.com/TheWorldAvatar/baselib/blob/5427154546c08a3c6e5219f8c84016ae8ccc9db6/LICENSE.txt):
#   Copyright (C) Prof. Markus Kraft (mk306@cam.ac.uk), Cambridge CARES (https://www.cares.cam.ac.uk/), the Computational Modelling Group (https://como.ceb.cam.ac.uk/),
#   and Computational Modelling Cambridge Ltd. (https://cmcl.io).
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"),
#   to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
#   and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
#   WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =====================================================================================================================================================================


EXAMPLE_BASE_URL = "https://example.org/"
EXAMPLE_NAMESPACE = "example"


class ExampleOntology(BaseOntology):
    base_url: ClassVar[str] = EXAMPLE_BASE_URL
    namespace: ClassVar[str] = EXAMPLE_NAMESPACE
    owl_versionInfo: ClassVar[str] = "0.0.1a"
    rdfs_comment: ClassVar[str] = "An example ontology"


class DataProperty_A(DatatypeProperty):
    rdfs_isDefinedBy = ExampleOntology


DataProperty_B = DatatypeProperty.create_from_base("DataProperty_B", ExampleOntology)
Data_Property_C = DatatypeProperty.create_from_base("Data_Property_C", ExampleOntology)


@ExampleOntology.irirefs(data_property_a=DataProperty_A)
class A(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    data_property_a: Optional[str] = None


ObjectProperty_B_A = ObjectProperty.create_from_base(
    "ObjectProperty_B_A", ExampleOntology
)
ObjectProperty_C_A = ObjectProperty.create_from_base(
    "ObjectProperty_C_A", ExampleOntology
)


@ExampleOntology.irirefs(
    object_property_b_a=ObjectProperty_B_A, data_property_b=DataProperty_B
)
class B(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    object_property_b_a: Optional[List[A]] = []
    data_property_b: List[int]


ObjectProperty_C_B = ObjectProperty.create_from_base(
    "ObjectProperty_C_B", ExampleOntology
)


@ExampleOntology.irirefs(
    object_property_c_a=ObjectProperty_C_A,
    object_property_c_b=ObjectProperty_C_B,
    data_property_c=Data_Property_C,
)
class C(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    object_property_c_a: List[A] = Field(max_length=3)
    object_property_c_b: Optional[B]
    data_property_c: List[str] = Field(max_length=5)


ObjectProperty_D_C = ObjectProperty.create_from_base(
    "ObjectProperty_D_C", ExampleOntology
)
ObjectProperty_D_B = ObjectProperty.create_from_base(
    "ObjectProperty_D_B", ExampleOntology
)
ObjectProperty_D_A = ObjectProperty.create_from_base(
    "ObjectProperty_D_A", ExampleOntology
)
Data_Property_D = DatatypeProperty.create_from_base("Data_Property_D", ExampleOntology)


@ExampleOntology.irirefs(
    object_property_d_c=ObjectProperty_D_C,
    object_property_d_b=ObjectProperty_D_B,
    object_property_d_a=ObjectProperty_D_A,
    data_property_d=Data_Property_D,
)
class D(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    object_property_d_c: List[C]
    object_property_d_b: Optional[List[B]] = []
    object_property_d_a: List[A]
    data_property_d: Optional[list[str]] = None


class E(D):
    pass


@ExampleOntology.irirefs()
class For_Dev_Mode_Test(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    pass


HasPart = TransitiveProperty.create_from_base("HasPart", ExampleOntology)


@ExampleOntology.irirefs(hasPart=HasPart)
class Component(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    hasPart: Optional[list[Component]] = None


# --------------------------------------------------------------------------------------
# Literal-typed fields (str, int, bool) with push/pull round-trip

# Define data properties for the Literal-bearing class
LitStr = DatatypeProperty.create_from_base("LitStr", ExampleOntology)
LitInt = DatatypeProperty.create_from_base("LitInt", ExampleOntology)
LitBool = DatatypeProperty.create_from_base("LitBool", ExampleOntology)


@ExampleOntology.irirefs(
    lit_str=LitStr,
    lit_int=LitInt,
    lit_bool=LitBool,
)
class LiteralCarrier(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    lit_str: Optional[TypingLiteral["alpha", "beta"]] = None
    lit_int: Optional[TypingLiteral[1, 2, 3]] = None
    lit_bool: Optional[TypingLiteral[True, False]] = None


def test_literal_fields_push_pull(initialise_sparql_client):
    # Arrange
    sparql_client = initialise_sparql_client
    KnowledgeGraph.clear_object_lookup()

    inst = LiteralCarrier(
        lit_str="alpha",
        lit_int=2,
        lit_bool=True,
        rdfs_label={"literal carrier"},
    )

    # Act: push to KG
    inst.push_to_kg(sparql_client)

    # Assert: triples exist with expected typing policy
    # Strings are emitted untyped; others have explicit XSD datatypes
    assert sparql_client.query(
        f"ASK {{<{inst.instance_iri}> <{LitStr.predicate_iri}> 'alpha'}}",
        ask=True,
    )
    assert sparql_client.check_if_triple_exist(
        inst.instance_iri, LitInt.predicate_iri, 2, XSD.integer.toPython()
    )
    assert sparql_client.check_if_triple_exist(
        inst.instance_iri, LitBool.predicate_iri, True, XSD.boolean.toPython()
    )

    # Act: clear local registry and pull back from KG
    KnowledgeGraph.clear_object_lookup()
    pulled = LiteralCarrier.pull_from_kg(inst.instance_iri, sparql_client)[0]

    # Assert: reconstructed values match and types preserved
    assert pulled.lit_str == "alpha"
    assert pulled.lit_int == 2
    assert pulled.lit_bool is True


# --------------------------------------------------------------------------------------
# Generic coverage for: repeated pull with missing optional fields
# Ensures Optional scalar data properties remain None when absent in KG,
# and that an existing local non-None value is not clobbered by pulls

OptMaybeInt = DatatypeProperty.create_from_base("OptMaybeInt", ExampleOntology)


@ExampleOntology.irirefs(maybe_int=OptMaybeInt)
class OptFields(GraphBaseModel):
    maybe_int: Optional[int] = None


def test_pull_missing_optional_field_is_none_and_preserves_local_on_repeated_pull():
    # Arrange: KG with an instance that has no value for the optional data property
    KnowledgeGraph.clear_object_lookup()
    inst_iri = EXAMPLE_BASE_URL + "OptFields_inst1"

    g = Graph()
    g.add((URIRef(inst_iri), RDF.type, URIRef(OptFields.rdf_type)))
    client = RdflibClient(g)

    # Act & Assert: repeated pulls yield maybe_int == None (not an empty container), stable across pulls
    for _ in range(5):
        pulled = OptFields.pull_from_kg(inst_iri, client, recursive_depth=0)
        assert isinstance(pulled, list) and len(pulled) == 1
        obj = pulled[0]
        assert obj.instance_iri == inst_iri
        assert obj.maybe_int is None

    # Set a local value on the already loaded object and ensure it is preserved on pull
    pulled2 = OptFields.pull_from_kg(inst_iri, client, recursive_depth=0)
    assert len(pulled2) == 1
    obj2 = pulled2[0]
    obj2.maybe_int = 42

    # Pull again from a KG that still lacks the property; local value should be preserved (not overwritten to None)
    pulled2 = OptFields.pull_from_kg(inst_iri, client, recursive_depth=0)
    assert len(pulled2) == 1
    obj2 = pulled2[0]
    assert obj2.instance_iri == inst_iri
    assert obj2.maybe_int == 42

    # Subsequent repeated pulls remain stable
    for _ in range(5):
        pulledn = OptFields.pull_from_kg(inst_iri, client, recursive_depth=0)
        assert len(pulledn) == 1
        assert pulledn[0].maybe_int == 42


def init():
    KnowledgeGraph.clear_object_lookup()
    # 3 triple: a1 --> 'a1', 'a1 comment', 'a1 label'
    a1 = A(data_property_a="a1", rdfs_comment="a1 comment", rdfs_label="a1 label")
    # 1 triple: a2 --> 'a2'
    a2 = A(data_property_a="a2")
    # 1 triple: a3 --> 'a3'
    a3 = A(data_property_a="a3")
    # 3 triples: b --> a1, a2, 3
    b = B(object_property_b_a=[a1, a2], data_property_b=[3])
    # 4 triples: c --> a2, a3, b, 'c'
    c = C(
        object_property_c_a=[a2, a3],
        object_property_c_b=b,
        data_property_c=["c"],
    )
    # 2 triples: d --> a1, c
    d = D(object_property_d_a=[a1], object_property_d_c=[c])
    # and 6 rdf:type triples
    # in total 20 triples
    return a1, a2, a3, b, c, d


# TODO add a test for blank nodes in the collected ABox graph - there should be no blank nodes
# (so that it will fail if we added support for blank nodes in the future)


def test_dev_mode():
    assert not ExampleOntology._dev_mode
    assert not ExampleOntology.is_dev_mode()
    ExampleOntology.set_dev_mode()
    assert ExampleOntology._dev_mode
    assert ExampleOntology.is_dev_mode()
    ExampleOntology.set_prod_mode()
    assert not ExampleOntology._dev_mode
    assert not ExampleOntology.is_dev_mode()
    with pytest.raises(ValueError) as e_info:

        @ExampleOntology.irirefs()
        class For_Dev_Mode_Test(GraphBaseModel):
            pass

    assert e_info.match("https://example.org/example/For_Dev_Mode_Test")
    assert e_info.match("already exists in")
    """
    E           ValueError: Class with rdf_type https://example.org/example/For_Dev_Mode_Test already exists in
            <class 'tests.test_base_ontology.ExampleOntology'>: <class 'tests.test_base_ontology.For_Dev_Mode_Test'>.
    """
    ExampleOntology.set_dev_mode()

    @ExampleOntology.irirefs()
    class For_Dev_Mode_Test(GraphBaseModel):
        pass


def test_register_and_clear():
    KnowledgeGraph.clear_object_lookup()
    # class registration
    for cls in [A, B, C, D]:
        assert cls == KnowledgeGraph.class_lookup[cls.rdf_type]

    # property registration
    for prop in [
        DataProperty_A,
        DataProperty_B,
        Data_Property_C,
        Data_Property_D,
        ObjectProperty_B_A,
        ObjectProperty_C_A,
        ObjectProperty_C_B,
        ObjectProperty_D_A,
        ObjectProperty_D_B,
        ObjectProperty_D_C,
    ]:
        assert prop == KnowledgeGraph.property_lookup[prop.predicate_iri]

    # object registration
    assert not bool(KnowledgeGraph.construct_object_lookup())
    init()
    for cls in [A, B, C, D]:
        for obj_iri, obj in cls.object_lookup.items():
            assert obj_iri in KnowledgeGraph.construct_object_lookup()
            assert obj == KnowledgeGraph.construct_object_lookup()[obj_iri]
    assert len(A.object_lookup) == 3
    assert len(B.object_lookup) == 1
    assert len(C.object_lookup) == 1
    assert len(D.object_lookup) == 1

    # clear object lookup
    KnowledgeGraph.clear_object_lookup()
    assert not bool(KnowledgeGraph.construct_object_lookup())
    for cls in [A, B, C, D]:
        assert not bool(cls.object_lookup)


def test_construct_object_lookup_tolerates_concurrent_registration(monkeypatch):
    class CoordinatedLookup(dict):
        def __init__(
            self,
            *args,
            first_item_seen: threading.Event,
            mutation_done: threading.Event,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self._first_item_seen = first_item_seen
            self._mutation_done = mutation_done

        def copy(self):
            snapshot = dict(super().items())
            self._first_item_seen.set()
            return snapshot

        def items(self):
            iterator = iter(super().items())
            parent = self
            first_item = True

            class _ItemsIterator:
                def __iter__(self):
                    return self

                def __next__(self):
                    nonlocal first_item
                    if not first_item:
                        parent._mutation_done.wait(timeout=0.2)
                    item = next(iterator)
                    if first_item:
                        first_item = False
                        parent._first_item_seen.set()
                    return item

            return _ItemsIterator()

    first_item_seen = threading.Event()
    mutation_done = threading.Event()
    thread_errors = []
    initial_obj_1 = object()
    initial_obj_2 = object()
    lookup = CoordinatedLookup(
        {
            "http://example.org/existing-1": initial_obj_1,
            "http://example.org/existing-2": initial_obj_2,
        },
        first_item_seen=first_item_seen,
        mutation_done=mutation_done,
    )

    monkeypatch.setattr(TestModel, "object_lookup", lookup)
    monkeypatch.setattr(KnowledgeGraph, "class_lookup", {TestModel.rdf_type: TestModel})
    monkeypatch.setattr(KnowledgeGraph, "get_object_from_lookup", lambda iri: None)

    def register_late_object():
        try:
            first_item_seen.wait(timeout=0.2)
            TestModel(instance_iri="http://example.org/late", name="Late")
        except Exception as exc:  # pragma: no cover - surfaced by assertion below
            thread_errors.append(exc)
        finally:
            mutation_done.set()

    writer = threading.Thread(target=register_late_object, daemon=True)
    writer.start()

    try:
        aggregated = KnowledgeGraph.construct_object_lookup()
    finally:
        writer.join(timeout=1)

    assert not writer.is_alive()
    assert not thread_errors
    assert aggregated["http://example.org/existing-1"] is initial_obj_1
    assert aggregated["http://example.org/existing-2"] is initial_obj_2
    assert "http://example.org/late" in lookup


def test_irirefs():
    # test 1: basic irirefs functionality for simple classes
    assert A.__irirefs__ == {"data_property_a": DataProperty_A.predicate_iri}
    assert B.__irirefs__ == {
        "object_property_b_a": ObjectProperty_B_A.predicate_iri,
        "data_property_b": DataProperty_B.predicate_iri,
    }
    assert C.__irirefs__ == {
        "object_property_c_a": ObjectProperty_C_A.predicate_iri,
        "object_property_c_b": ObjectProperty_C_B.predicate_iri,
        "data_property_c": Data_Property_C.predicate_iri,
    }
    assert D.__irirefs__ == {
        "object_property_d_c": ObjectProperty_D_C.predicate_iri,
        "object_property_d_b": ObjectProperty_D_B.predicate_iri,
        "object_property_d_a": ObjectProperty_D_A.predicate_iri,
        "data_property_d": Data_Property_D.predicate_iri,
    }

    # test 2: single inheritance - child class inherits parent's irirefs
    assert E.__irirefs__ == {
        "object_property_d_c": ObjectProperty_D_C.predicate_iri,
        "object_property_d_b": ObjectProperty_D_B.predicate_iri,
        "object_property_d_a": ObjectProperty_D_A.predicate_iri,
        "data_property_d": Data_Property_D.predicate_iri,
    }
    # E inherits all properties from D since it has no irirefs decorator of its own

    # test 3: inheritance with additional irirefs
    assert OwlTestClassA.__irirefs__ == {
        "references_later": OwlTestProp1.predicate_iri,
        "data_field": OwlTestDataProp.predicate_iri,
    }
    assert OwlTestClassB.__irirefs__ == {"references_back": OwlTestProp2.predicate_iri}
    # OwlTestClassASub should inherit parent's irirefs since it has empty irirefs decorator
    assert OwlTestClassASub.__irirefs__ == {
        "references_later": OwlTestProp1.predicate_iri,
        "data_field": OwlTestDataProp.predicate_iri,
    }

    # test 4: classes with dynamically created irirefs (F1, F2, F3 inherit from F)
    expected_f_irirefs = {"fg": Fg.predicate_iri}
    assert F.__irirefs__ == expected_f_irirefs

    # F1, F2, F3 should have both parent (fg) and their own properties
    assert F1.__irirefs__ == {
        **expected_f_irirefs,
        "fProp": F1Prop.predicate_iri,
    }
    assert F2.__irirefs__ == {
        **expected_f_irirefs,
        "fProp": F2Prop.predicate_iri,
    }
    assert F3.__irirefs__ == {
        **expected_f_irirefs,
        "fProp": F3Prop.predicate_iri,
    }

    # test 5: component class with self-referencing property
    assert Component.__irirefs__ == {"hasPart": HasPart.predicate_iri}

    # test 6: classes with no explicit irirefs but empty decorator
    assert For_Dev_Mode_Test.__irirefs__ == {}
    assert G.__irirefs__ == {}

    # test 7: Test that irirefs property is present on all decorated classes
    for cls in [
        A,
        B,
        C,
        D,
        E,
        F,
        F1,
        F2,
        F3,
        G,
        Component,
        OwlTestClassA,
        OwlTestClassB,
        OwlTestClassASub,
    ]:
        assert hasattr(cls, "__irirefs__"), (
            f"Class {cls.__name__} should have __irirefs__ attribute"
        )
        assert isinstance(cls.__irirefs__, dict), (
            f"Class {cls.__name__}.__irirefs__ should be a dictionary"
        )


def test_irirefs_multi_inheritance():
    # create some test properties for multi-inheritance testing
    MixinProp1 = ObjectProperty.create_from_base("MixinProp1", ExampleOntology)
    MixinProp2 = DatatypeProperty.create_from_base("MixinProp2", ExampleOntology)
    MixinProp3 = ObjectProperty.create_from_base("MixinProp3", ExampleOntology)
    CombinedProp = DatatypeProperty.create_from_base("CombinedProp", ExampleOntology)

    # define mixin classes with irirefs
    @ExampleOntology.irirefs(mixin_prop1=MixinProp1)
    class MixinA(GraphBaseModel):
        mixin_prop1: Optional[List[A]] = []

    @ExampleOntology.irirefs(mixin_prop2=MixinProp2)
    class MixinB(GraphBaseModel):
        mixin_prop2: Optional[str] = None

    @ExampleOntology.irirefs(mixin_prop3=MixinProp3)
    class MixinC(GraphBaseModel):
        mixin_prop3: Optional[B] = None

    # test single mixin inheritance
    @ExampleOntology.irirefs(combined_prop=CombinedProp)
    class SingleMixinClass(MixinA):
        combined_prop: Optional[str] = None

    # should have both parent and own properties
    expected_single = {
        "mixin_prop1": MixinProp1.predicate_iri,
        "combined_prop": CombinedProp.predicate_iri,
    }
    assert SingleMixinClass.__irirefs__ == expected_single

    # test multiple inheritance
    @ExampleOntology.irirefs(combined_prop=CombinedProp)
    class MultiMixinClass(MixinA, MixinB, MixinC):
        combined_prop: Optional[int] = None

    # should combine all parent irirefs plus own
    expected_multi = {
        "mixin_prop1": MixinProp1.predicate_iri,
        "mixin_prop2": MixinProp2.predicate_iri,
        "mixin_prop3": MixinProp3.predicate_iri,
        "combined_prop": CombinedProp.predicate_iri,
    }
    assert MultiMixinClass.__irirefs__ == expected_multi

    # test inheritance without additional irirefs
    @ExampleOntology.irirefs()
    class EmptyMultiMixinClass(MixinA, MixinB):
        pass

    # should inherit all parent irirefs
    expected_empty_multi = {
        "mixin_prop1": MixinProp1.predicate_iri,
        "mixin_prop2": MixinProp2.predicate_iri,
    }
    assert EmptyMultiMixinClass.__irirefs__ == expected_empty_multi

    # test diamond inheritance pattern
    BaseProp = DatatypeProperty.create_from_base("BaseProp", ExampleOntology)
    DiamondProp = ObjectProperty.create_from_base("DiamondProp", ExampleOntology)

    @ExampleOntology.irirefs(base_prop=BaseProp)
    class DiamondBase(GraphBaseModel):
        base_prop: Optional[str] = None

    @ExampleOntology.irirefs()
    class DiamondLeft(DiamondBase):
        pass

    @ExampleOntology.irirefs()
    class DiamondRight(DiamondBase):
        pass

    @ExampleOntology.irirefs(diamond_prop=DiamondProp)
    class DiamondTop(DiamondLeft, DiamondRight):
        diamond_prop: Optional[A] = None

    # diamond inheritance should resolve correctly
    expected_diamond = {
        "base_prop": BaseProp.predicate_iri,
        "diamond_prop": DiamondProp.predicate_iri,
    }
    assert DiamondTop.__irirefs__ == expected_diamond

    # test that objects can be created and properties work correctly
    single_obj = SingleMixinClass(combined_prop="test")
    multi_obj = MultiMixinClass(combined_prop=42)
    empty_multi_obj = EmptyMultiMixinClass()
    diamond_obj = DiamondTop(base_prop="base", diamond_prop=None)

    # basic functionality checks
    assert single_obj.combined_prop == "test"
    assert multi_obj.combined_prop == 42
    assert hasattr(empty_multi_obj, "mixin_prop1")
    assert hasattr(empty_multi_obj, "mixin_prop2")
    assert diamond_obj.base_prop == "base"


def test_irirefs_edge_cases():
    # test class with fields and matching irirefs
    TestProp = DatatypeProperty.create_from_base("TestProp", ExampleOntology)

    @ExampleOntology.irirefs(test_field=TestProp)
    class SimpleClass(GraphBaseModel):
        test_field: Optional[str] = None

    # should have irirefs for the existing field
    assert SimpleClass.__irirefs__ == {"test_field": TestProp.predicate_iri}

    # test that validation occurs - non-existent field should raise error
    with pytest.raises(
        ValueError,
        match="Field 'non_existent_field' not found in model_fields or model_computed_fields",
    ):

        @ExampleOntology.irirefs(non_existent_field=TestProp)
        class BadClass(GraphBaseModel):
            pass

    # test multiple decorators on same class (should work with multiple calls)
    ExtraProp = ObjectProperty.create_from_base("ExtraProp", ExampleOntology)

    @ExampleOntology.irirefs(test_prop=TestProp)
    class BaseForMultiDecorator(GraphBaseModel):
        test_prop: Optional[str] = None

    # test that __irirefs__ is properly set
    assert BaseForMultiDecorator.__irirefs__ == {"test_prop": TestProp.predicate_iri}

    # test deep inheritance chain
    @ExampleOntology.irirefs()
    class Level1(BaseForMultiDecorator):
        pass

    @ExampleOntology.irirefs(extra_prop=ExtraProp)
    class Level2(Level1):
        extra_prop: Optional[A] = None

    @ExampleOntology.irirefs()
    class Level3(Level2):
        pass

    # each level should properly inherit and extend irirefs
    assert Level1.__irirefs__ == {"test_prop": TestProp.predicate_iri}
    assert Level2.__irirefs__ == {
        "test_prop": TestProp.predicate_iri,
        "extra_prop": ExtraProp.predicate_iri,
    }
    assert Level3.__irirefs__ == {
        "test_prop": TestProp.predicate_iri,
        "extra_prop": ExtraProp.predicate_iri,
    }


def test_basics():
    # able to generate the json schema without exception
    assert bool(D.model_json_schema())

    # test create object
    a = A(data_property_a="a", rdfs_comment="my comment", rdfs_label="my label")
    assert a.data_property_a == "a"
    assert a.rdfs_isDefinedBy.base_url in a.instance_iri
    assert a.rdfs_comment == {"my comment"}
    assert a.rdfs_label == {"my label"}
    # test one can instantiate with a custom instance_iri
    my_random_iri = f"https://{str(uuid.uuid4())}"
    a_with_random_iri = A(data_property_a="a", instance_iri=my_random_iri)
    assert a_with_random_iri.instance_iri == my_random_iri

    # test create nested object
    b = B(object_property_b_a=[a], data_property_b=[1])
    assert b.object_property_b_a == [a]
    assert b.data_property_b == [1]
    aa = A(data_property_a="aa")

    # test create nested object - missing optional/required field
    # object_property_b_a is optional with default None
    bb = B(data_property_b=[1])
    assert bb.object_property_b_a == []
    # data_property_b is required but not provided
    with pytest.raises(ValidationError) as e_info:
        bb = B(object_property_b_a=[a])
    assert e_info.match("1 validation error for B")
    assert e_info.match("data_property_b")
    assert e_info.match("Field required")
    """
    an example:
    E           pydantic_core._pydantic_core.ValidationError: 1 validation error for B
    E           data_property_b
    E             Field required [type=missing, input_value={'object_property_b_a': [...data_property_a={'a'})]}, input_type=dict]
    E               For further information visit https://errors.pydantic.dev/2.8/v/missing
    """

    # test add to set
    b.object_property_b_a.append(aa)
    assert set(b.object_property_b_a) == {a, aa}
    b.data_property_b.append(2)
    assert set(b.data_property_b) == {1, 2}

    # test remove from set
    b.object_property_b_a.remove(a)
    assert set(b.object_property_b_a) == {aa}
    b.data_property_b.remove(1)
    assert set(b.data_property_b) == {2}

    # test set to new value
    b.object_property_b_a = [a]
    assert set(b.object_property_b_a) == {a}
    b.data_property_b = [1]
    assert set(b.data_property_b) == {1}

    # test clear set
    b.object_property_b_a.clear()
    assert b.object_property_b_a == []
    b.data_property_b.clear()
    assert b.data_property_b == []

    # test set to None
    # object_property_b_a can be set to None as it's optional
    b.object_property_b_a = None
    assert b.object_property_b_a == None
    # data_property_b cannot be set to None as it's not optional and it should be an int
    with pytest.raises(ValidationError) as e_info:
        b.data_property_b = None
    assert e_info.match("1 validation error for B")
    assert e_info.match("data_property_b")
    assert e_info.match("Input should be a valid list")
    """
    an example:
    E           pydantic_core._pydantic_core.ValidationError: 1 validation error for B
    E           data_property_b
    E             Input should be a valid list [type=list_type, input_value=None, input_type=NoneType]
    E               For further information visit https://errors.pydantic.dev/2.11/v/list_type
    """


def test_rdf_type():
    a_exp = A()
    assert a_exp.rdf_type is not None
    assert A.rdf_type == a_exp.rdf_type
    assert GraphBaseModel.rdf_type == "http://www.w3.org/2002/07/owl#Class"
    assert (
        E.rdf_type != D.rdf_type
    )  # test subclassing is handled correctly for rdf_type


def test_predicate_iri():
    assert (
        ObjectProperty.predicate_iri == "http://www.w3.org/2002/07/owl#ObjectProperty"
    )
    assert (
        DatatypeProperty.predicate_iri
        == "http://www.w3.org/2002/07/owl#DatatypeProperty"
    )
    assert (
        TransitiveProperty.predicate_iri
        == "http://www.w3.org/2002/07/owl#TransitiveProperty"
    )


def test_collect_diff_to_graph_fresh():
    # test if the freshly initialised instances are correctly added to the graph
    a1, a2, a3, b, c, d = init()
    g_to_remove = Graph()
    g_to_add = Graph()
    g_to_remove, g_to_add = b._collect_diff_to_graph(g_to_remove, g_to_add, -1)
    print(g_to_add.serialize(format="ttl"))
    # b instance rdf:type
    assert g_to_add.query(
        f"ASK {{<{b.instance_iri}> <{RDF.type.toPython()}> <{b.rdf_type}>}}"
    ).askAnswer
    # data property
    assert g_to_add.query(
        f"ASK {{<{b.instance_iri}> <{DataProperty_B.predicate_iri}> {3}}}"
    ).askAnswer
    # b-a1/a2 object property
    assert g_to_add.query(
        f"ASK {{<{b.instance_iri}> <{ObjectProperty_B_A.predicate_iri}> <{a1.instance_iri}>}}"
    ).askAnswer
    assert g_to_add.query(
        f"ASK {{<{b.instance_iri}> <{ObjectProperty_B_A.predicate_iri}> <{a2.instance_iri}>}}"
    ).askAnswer
    # a1/a2 instance rdf:type
    assert g_to_add.query(
        f"ASK {{<{a1.instance_iri}> <{RDF.type.toPython()}> <{a1.rdf_type}>}}"
    ).askAnswer
    assert g_to_add.query(
        f"ASK {{<{a2.instance_iri}> <{RDF.type.toPython()}> <{a2.rdf_type}>}}"
    ).askAnswer
    # a1/a2 data property
    assert g_to_add.query(
        f'ASK {{<{a1.instance_iri}> <{DataProperty_A.predicate_iri}> "a1"}}'
    ).askAnswer
    assert g_to_add.query(
        f'ASK {{<{a2.instance_iri}> <{DataProperty_A.predicate_iri}> "a2"}}'
    ).askAnswer
    # a1 rdfs_comment and rdfs_label
    assert g_to_add.query(
        f'ASK {{<{a1.instance_iri}> <{RDFS.comment.toPython()}> "a1 comment"}}'
    ).askAnswer
    assert g_to_add.query(
        f'ASK {{<{a1.instance_iri}> <{RDFS.label.toPython()}> "a1 label"}}'
    ).askAnswer
    # total number of triples
    res = g_to_add.query("SELECT (COUNT(*) AS ?con) WHERE {?s ?p ?o}")
    for row in res:
        assert row.con == Literal(10)
    res = g_to_remove.query("SELECT (COUNT(*) AS ?con) WHERE {?s ?p ?o}")
    for row in res:
        assert row.con == Literal(0)


def test_push_to_kg_fresh(initialise_sparql_client):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    assert sparql_client.get_amount_of_triples() == 0
    b.push_to_kg(sparql_client, -1)
    assert sparql_client.get_amount_of_triples() == 10
    # instance rdf:type
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, RDF.type.toPython(), b.rdf_type
    )
    # data property
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, DataProperty_B.predicate_iri, 3, XSD.integer.toPython()
    )
    # b-a1/a2 object property
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a1.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a2.instance_iri
    )
    # a1/a2 instance rdf:type
    assert sparql_client.check_if_triple_exist(
        a1.instance_iri, RDF.type.toPython(), a1.rdf_type
    )
    assert sparql_client.check_if_triple_exist(
        a2.instance_iri, RDF.type.toPython(), a2.rdf_type
    )
    # a1/a2 data property
    # NOTE there seems a bug related to how rdflib handles the data type of string literals when adding them to the graph
    # NOTE one has to specify the string data type explicitly when adding the triple to the graph to allow the below check to pass
    # NOTE otherwise, rdflib treats the string literal as a plain string without a data type
    # assert sparql_client.check_if_triple_exist(a1.instance_iri, DataProperty_A.predicate_iri, 'a1', XSD.string.toPython())
    # assert sparql_client.check_if_triple_exist(a2.instance_iri, DataProperty_A.predicate_iri, 'a2', XSD.string.toPython())
    assert sparql_client.query(
        f"ASK {{<{a1.instance_iri}> <{DataProperty_A.predicate_iri}> 'a1'}}",
        ask=True,
    )
    assert sparql_client.query(
        f"ASK {{<{a2.instance_iri}> <{DataProperty_A.predicate_iri}> 'a2'}}",
        ask=True,
    )


def test_push_pull_empty_object_property(initialise_sparql_client):
    # initialise with empty object property and push
    bb = B(data_property_b={1})
    sparql_client = initialise_sparql_client
    bb.push_to_kg(initialise_sparql_client, -1)
    KnowledgeGraph.clear_object_lookup()
    # pull the object from the KG that has empty object property
    bb_pulled = B.pull_from_kg(bb.instance_iri, sparql_client, -1)[0]
    # the content should be the same but not the memory address
    assert id(bb) != id(bb_pulled)
    assert bb == bb_pulled


def test_pull_from_kg(initialise_sparql_client):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    c.push_to_kg(sparql_client, -1)
    # id of the object pulled should be the same as the one that was pushed to the KG
    # because the object was already registered in the ontology object lookup when initialised
    assert id(C.pull_from_kg(c.instance_iri, sparql_client, -1)[0]) == id(c)
    # after clearing the ontology object lookup, the object should be pulled from the KG again
    # therefore the id of the object should be different
    KnowledgeGraph.clear_object_lookup()
    assert A.pull_from_kg(a1.instance_iri, sparql_client)[0] == a1
    assert A.pull_from_kg(a2.instance_iri, sparql_client)[0] == a2
    assert A.pull_from_kg(a3.instance_iri, sparql_client)[0] == a3
    assert B.pull_from_kg(b.instance_iri, sparql_client, -1)[0] == b
    assert C.pull_from_kg(c.instance_iri, sparql_client, -1)[0] == c
    assert id(C.pull_from_kg(c.instance_iri, sparql_client, -1)[0]) != id(c)
    # test exception when pulling an object that does not match the type of the class
    with pytest.raises(ValueError) as e_info:
        A.pull_from_kg(c.instance_iri, sparql_client)
    assert e_info.match(
        f"""The instance {c.instance_iri} is of type {set([C.rdf_type])}"""
    )
    assert e_info.match(
        f"""it doesn't match the rdf:type of class {A.__name__} <{A.rdf_type}>"""
    )


def test_pull_from_kg_force_overwrite_local(initialise_sparql_client, recwarn):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    # clear the data property of c (this will make it easier later to detect the error message)
    c.data_property_c.clear()
    c.push_to_kg(sparql_client, -1)

    # firstly, modify the remote triple by adding a new data property to c
    c_remote = "c_remote " + str(uuid.uuid4())
    sparql_client.update(
        f"""INSERT DATA {{<{c.instance_iri}> <{Data_Property_C.predicate_iri}> '{c_remote}'.}}"""
    )

    # secondly, modify the local object by adding a new data property to c
    c_local = "c_local " + str(uuid.uuid4())
    c.data_property_c.append(c_local)

    # thirdly, pull the object from the KG which should be fine as the modifications are not conflicting
    # i.e. both are adding new data properties
    new_c = C.pull_from_kg(c.instance_iri, sparql_client, -1)[0]
    assert set(new_c.data_property_c) == {c_remote, c_local}
    # now push the object to the KG
    new_c.push_to_kg(sparql_client, -1)

    # fourthly, modify the remote triple by deleting the data property from c
    # and add a new data property to c locally so that there will be an intention conflict
    # i.e. the remote is removing a data property and the local wants to keep it
    result = sparql_client.query(
        f"""SELECT ?o WHERE {{<{c.instance_iri}> <{Data_Property_C.predicate_iri}> ?o.}}"""
    )
    assert len(result) == 2
    assert {"o": c_remote} in result
    assert {"o": c_local} in result
    sparql_client.update(
        f"""DELETE DATA {{<{c.instance_iri}> <{Data_Property_C.predicate_iri}> '{c_remote}'.}}"""
    )
    assert [{"o": c_local}] == sparql_client.query(
        f"""SELECT ?o WHERE {{<{c.instance_iri}> <{Data_Property_C.predicate_iri}> ?o.}}"""
    )
    c.data_property_c.remove(c_local)
    # this will raise exception when pull
    with pytest.raises(Exception) as e_info:
        new_c = C.pull_from_kg(c.instance_iri, sparql_client, -1)[0]
    assert KnowledgeGraph.iri_loading_in_progress == dict()
    assert e_info.match(
        """The remote changes in knowledge graph conflicts with local changes"""
    )
    assert e_info.match(f"""for {c.instance_iri} {Data_Property_C.predicate_iri}""")
    assert e_info.match(f"""Objects appear in the remote: {set([c_local])}""")
    assert e_info.match(f"""Objects appear in the local: {set([c_remote])}""")
    assert e_info.match(f"""Objects removed in the remote: {set([c_remote])}""")
    assert e_info.match(f"""Objects removed in the local: {set([c_local])}""")
    assert e_info.match(
        f"""Objects intended to be kept in the remote: {set([c_local])}"""
    )
    assert e_info.match(
        f"""Objects intended to be kept in the local: {set([c_remote])}"""
    )
    # Accept either ordering of set string representation; use substring checks to avoid regex pitfalls
    exc_msg = str(e_info.value)
    assert (
        f"Objects cached in the local: {set([c_local, c_remote])}" in exc_msg
        or f"Objects cached in the local: {set([c_remote, c_local])}" in exc_msg
    )

    # fifthly, pull the object from the KG with force_overwrite_local set to True
    # this should be executed without issue
    new_c = C.pull_from_kg(c.instance_iri, sparql_client, -1, True)[0]
    # warning messages should also be raised
    # TODO NOTE On Python 3.13, unrelated ResourceWarnings
    # (e.g. "unclosed transport") may be emitted by the runtime/async transports.
    # Filter to the specific conflict warning we're testing, instead of asserting the total count.
    for w in recwarn:
        print(w.message)
    conflict_warnings = [
        str(w.message)
        for w in recwarn
        if "The remote changes in knowledge graph conflicts with local changes"
        in str(w.message)
    ]
    assert len(conflict_warnings) == 1
    warning_message = conflict_warnings[0]
    assert (
        """The remote changes in knowledge graph conflicts with local changes"""
        in warning_message
    )
    assert (
        f"""for {c.instance_iri} {Data_Property_C.predicate_iri} but is now overwritten by the remote changes:"""
        in warning_message
    )
    assert f"""Objects appear in the remote: {set([c_local])}""" in warning_message
    assert (
        f"""Objects appeared in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {set([c_remote])}"""
        in warning_message
    )
    # Accept either ordering; avoid trailing punctuation sensitivity
    assert (
        f"Objects cached in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {set([c_local, c_remote])}"
        in warning_message
        or f"Objects cached in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {set([c_remote, c_local])}"
        in warning_message
    )
    # also the local values should be overwritten
    assert new_c.data_property_c == [c_local]


def test_pull_all_instance_from_kg(initialise_sparql_client):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    c.push_to_kg(sparql_client, -1)
    a_list = A.pull_all_instances_from_kg(sparql_client)
    assert len(a_list) == 3
    for a_pulled in a_list:
        assert a_pulled in [a1, a2, a3]
    assert B.pull_all_instances_from_kg(sparql_client) == [b]
    c_pulled_list = C.pull_all_instances_from_kg(sparql_client, -1)
    assert c_pulled_list == [c]


def test_push_to_kg_update(initialise_sparql_client):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    assert sparql_client.get_amount_of_triples() == 0
    # Before first push, there should be no subject triples cached
    assert len(d._latest_cache_graph) == 0
    d.push_to_kg(sparql_client, -1)
    # After push, a depth-0 cache graph is stored; check it contains subject type
    assert (
        URIRef(d.instance_iri),
        RDF.type,
        URIRef(d.rdf_type),
    ) in d._latest_cache_graph
    assert sparql_client.get_amount_of_triples() == 20
    # cache no longer stores dict of ranges; ensure c has subject triple cached
    assert (
        URIRef(c.instance_iri),
        RDF.type,
        URIRef(c.rdf_type),
    ) in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_B.predicate_iri),
        URIRef(b.instance_iri),
    ) in c._latest_cache_graph
    d_pulled = D.pull_from_kg(d.instance_iri, sparql_client, -1)[0]
    # the d_pulled should be pointing to the same memory location as d
    # but its _latest_cache should be updated - previously it was empty
    assert id(d_pulled) == id(d)
    # pulled instance shares the same object; ensure cache graph is present
    assert isinstance(d_pulled._latest_cache_graph, Graph)
    assert len(d_pulled._latest_cache_graph) > 0
    # print all id of b, c, d
    print(f"d id: {id(d)}")
    print(f"d_pulled id: {id(d_pulled)}")
    print(f"b id: {id(b)}")
    print(f"c id: {id(c)}")
    assert (
        URIRef(c.instance_iri),
        RDF.type,
        URIRef(c.rdf_type),
    ) in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_B.predicate_iri),
        URIRef(b.instance_iri),
    ) in c._latest_cache_graph

    # change the python objects to:
    # d --> a1, b, 'd changed'
    d.object_property_d_b.append(b)  # +1
    d.object_property_d_c.remove(c)  # -1
    d_new_str = "d changed " + str(uuid.uuid4())
    d.data_property_d = [d_new_str]  # +1
    # c --> a2
    c.object_property_c_b = None  # -1
    c.object_property_c_a.remove(a3)  # -1
    # b --> a3
    b.object_property_b_a.remove(a1)  # -1
    b.object_property_b_a.remove(a2)  # -1
    b.object_property_b_a.append(a3)  # +1
    # in total: 20 + 1 - 1 + 1 - 1 - 1 - 1 - 1 + 1 = 18
    # the cache should look the same as the original
    # NOTE the set operation taking the hash of the object, so only IRI is checked (not the object/data properties)
    # No dict cache; validate graph-level relationships for d's subject triples exist in graph export
    dg = d._materialize_graph(0)
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in dg  # allow initial state prior to modifications
    # as the cache only contains the connection between the objects, the range should be strings
    # Validate c and b have subject graph caches
    assert (
        URIRef(c.instance_iri),
        RDF.type,
        URIRef(c.rdf_type),
    ) in c._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        RDF.type,
        URIRef(b.rdf_type),
    ) in b._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_B.predicate_iri),
        URIRef(b.instance_iri),
    ) in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) not in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a2.instance_iri),
    ) in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a3.instance_iri),
    ) in c._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in b._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a2.instance_iri),
    ) in b._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a3.instance_iri),
    ) not in b._latest_cache_graph
    # pull
    # print
    g_to_remove = Graph()
    g_to_add = Graph()
    # print all id of b, c, d
    print("after changes:")
    print(f"d id: {id(d)}")
    print(f"d_pulled id: {id(d_pulled)}")
    print(f"b id: {id(b)}")
    print(f"c id: {id(c)}")

    g_to_remove, g_to_add = d._collect_diff_to_graph(
        g_to_remove, g_to_add, -1
    )  # recursive push -1
    print("g_to_remove:")
    print(g_to_remove.serialize(format="turtle"))
    print("g_to_add:")
    print(g_to_add.serialize(format="turtle"))
    d.push_to_kg(sparql_client, -1)  # recursive push -1
    # check that all cache has also been updated
    # After push, validate triples exist in the KG to reflect updates; dict cache removed
    dg = d._materialize_graph(0)
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_B.predicate_iri),
        URIRef(b.instance_iri),
    ) in dg
    # validate the cache graphs of d, c, b are updated
    assert (
        URIRef(d.instance_iri),
        RDF.type,
        URIRef(d.rdf_type),
    ) in d._latest_cache_graph
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in d._latest_cache_graph
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_B.predicate_iri),
        URIRef(b.instance_iri),
    ) in d._latest_cache_graph
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_C.predicate_iri),
        URIRef(c.instance_iri),
    ) not in d._latest_cache_graph
    assert (
        URIRef(d.instance_iri),
        URIRef(Data_Property_D.predicate_iri),
        Literal(d_new_str),
    ) in d._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        RDF.type,
        URIRef(c.rdf_type),
    ) in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_B.predicate_iri),
        URIRef(b.instance_iri),
    ) not in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a3.instance_iri),
    ) not in c._latest_cache_graph
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a2.instance_iri),
    ) in c._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        RDF.type,
        URIRef(b.rdf_type),
    ) in b._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a3.instance_iri),
    ) in b._latest_cache_graph
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) not in b._latest_cache_graph
    # check that the triples in the KG are correct
    assert not sparql_client.check_if_triple_exist(
        d.instance_iri, ObjectProperty_D_C.predicate_iri, c.instance_iri
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{d.instance_iri}> <{Data_Property_D.predicate_iri}> "{d_new_str}". }}""",
        ask=True,
    )
    # assert sparql_client.check_if_triple_exist(d.instance_iri, Data_Property_D.predicate_iri, d_new_str, XSD.string.toPython())
    assert sparql_client.check_if_triple_exist(
        d.instance_iri, ObjectProperty_D_B.predicate_iri, b.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_B.predicate_iri, b.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a3.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a1.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a2.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a3.instance_iri
    )
    assert sparql_client.get_amount_of_triples() == 18

    # now change the python objects back:
    # c --> a2, a3, b
    c.object_property_c_a.append(a3)  # +1
    c.object_property_c_b = b  # +1
    # b --> a1, a2
    b.object_property_b_a.append(a1)  # +1
    b.object_property_b_a.append(a2)  # +1
    b.object_property_b_a.remove(a3)  # -1
    # d --> a1, c, 'd changed', 'd changed again'
    new_str = "d changed again " + str(uuid.uuid4())
    d.object_property_d_b.remove(b)  # -1
    d.object_property_d_c.append(c)  # +1
    d.data_property_d.append(new_str)  # +1
    d.data_property_d.remove(d_new_str)  # -1
    # update the cache
    D.pull_from_kg(d.instance_iri, sparql_client, -1)
    # print the diff
    g_to_remove = Graph()
    g_to_add = Graph()
    g_to_remove, g_to_add = d._collect_diff_to_graph(
        g_to_remove, g_to_add, -1
    )  # recursive push -1
    print("g_to_remove:")
    print(g_to_remove.serialize(format="turtle"))
    print("g_to_add:")
    print(g_to_add.serialize(format="turtle"))
    # push the changes to the KG
    d.push_to_kg(sparql_client, -1)

    # check that all cache has also been updated (graph-only cache assertions)
    def _objects(g, s, p):
        return {
            str(o)
            for _, _, o in g.triples((URIRef(s), URIRef(p), None))
            if isinstance(o, URIRef)
        }

    def _literals(g, s, p):
        res = set()
        for _, _, o in g.triples((URIRef(s), URIRef(p), None)):
            if not isinstance(o, URIRef):
                try:
                    res.add(o.toPython())
                except Exception:
                    res.add(str(o))
        return res

    assert _objects(
        d._latest_cache_graph, d.instance_iri, ObjectProperty_D_A.predicate_iri
    ) == {a1.instance_iri}
    assert (
        _objects(
            d._latest_cache_graph, d.instance_iri, ObjectProperty_D_B.predicate_iri
        )
        == set()
    )
    assert _objects(
        d._latest_cache_graph, d.instance_iri, ObjectProperty_D_C.predicate_iri
    ) == {c.instance_iri}
    assert _literals(
        d._latest_cache_graph, d.instance_iri, Data_Property_D.predicate_iri
    ) == {new_str}
    assert _objects(
        c._latest_cache_graph, c.instance_iri, ObjectProperty_C_B.predicate_iri
    ) == {b.instance_iri}
    assert _objects(
        c._latest_cache_graph, c.instance_iri, ObjectProperty_C_A.predicate_iri
    ) == {a2.instance_iri, a3.instance_iri}
    assert _objects(
        b._latest_cache_graph, b.instance_iri, ObjectProperty_B_A.predicate_iri
    ) == {a1.instance_iri, a2.instance_iri}
    # check that the triples in the KG are correct
    assert sparql_client.get_amount_of_triples() == 21
    assert not sparql_client.check_if_triple_exist(
        d.instance_iri, ObjectProperty_D_B.predicate_iri, b.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        d.instance_iri, ObjectProperty_D_C.predicate_iri, c.instance_iri
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{d.instance_iri}> <{Data_Property_D.predicate_iri}> "{new_str}". }}""",
        ask=True,
    )
    assert not sparql_client.query(
        f"""ASK WHERE {{ <{d.instance_iri}> <{Data_Property_D.predicate_iri}> "{d_new_str}". }}""",
        ask=True,
    )
    # assert sparql_client.check_if_triple_exist(d.instance_iri, Data_Property_D.predicate_iri, new_str, XSD.string.toPython())
    # assert not sparql_client.check_if_triple_exist(d.instance_iri, Data_Property_D.predicate_iri, d_new_str, XSD.string.toPython())
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a2.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a3.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_B.predicate_iri, b.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a1.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a2.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a3.instance_iri
    )

    # now if we keep the connection between d and c unchanged
    # but change the connection between c and b, and b and a, and c and a
    b.object_property_b_a.remove(a1)  # -1
    b.object_property_b_a.remove(a2)  # -1
    c.object_property_c_a.remove(a2)  # -1
    c.object_property_c_a.remove(a3)  # -1
    c.object_property_c_b = None  # -1
    second_d_new_str = "d has more than one data property " + str(uuid.uuid4())
    d.data_property_d.append(second_d_new_str)  # +1
    # also remove the rdfs_comment and rdfs_label from a1
    a1.rdfs_comment = None  # -1
    a1.rdfs_label = None  # -1
    # update the cache
    D.pull_from_kg(d.instance_iri, sparql_client, -1)
    # print the diff
    g_to_remove = Graph()
    g_to_add = Graph()
    g_to_remove, g_to_add = d._collect_diff_to_graph(
        g_to_remove, g_to_add, -1
    )  # recursive push -1
    print("g_to_remove:")
    print(g_to_remove.serialize(format="turtle"))
    print("g_to_add:")
    print(g_to_add.serialize(format="turtle"))
    # push the changes to the KG
    d.push_to_kg(sparql_client, -1)
    # check that all cache has also been updated (graph-only cache assertions)
    assert _objects(
        d._latest_cache_graph, d.instance_iri, ObjectProperty_D_A.predicate_iri
    ) == {a1.instance_iri}
    assert (
        _objects(
            d._latest_cache_graph, d.instance_iri, ObjectProperty_D_B.predicate_iri
        )
        == set()
    )
    assert _objects(
        d._latest_cache_graph, d.instance_iri, ObjectProperty_D_C.predicate_iri
    ) == {c.instance_iri}
    assert _literals(
        d._latest_cache_graph, d.instance_iri, Data_Property_D.predicate_iri
    ) == {new_str, second_d_new_str}
    assert (
        _objects(
            c._latest_cache_graph, c.instance_iri, ObjectProperty_C_B.predicate_iri
        )
        == set()
    )
    assert (
        _objects(
            c._latest_cache_graph, c.instance_iri, ObjectProperty_C_A.predicate_iri
        )
        == set()
    )
    assert (
        _objects(
            b._latest_cache_graph, b.instance_iri, ObjectProperty_B_A.predicate_iri
        )
        == set()
    )
    # check that the triples in the KG are correct
    assert sparql_client.get_amount_of_triples() == 15
    assert not sparql_client.check_if_triple_exist(
        d.instance_iri, ObjectProperty_D_B.predicate_iri, b.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        d.instance_iri, ObjectProperty_D_C.predicate_iri, c.instance_iri
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{d.instance_iri}> <{Data_Property_D.predicate_iri}> "{new_str}". }}""",
        ask=True,
    )
    # assert sparql_client.check_if_triple_exist(d.instance_iri, Data_Property_D.predicate_iri, new_str, XSD.string.toPython())
    assert not sparql_client.query(
        f"""ASK WHERE {{ <{d.instance_iri}> <{Data_Property_D.predicate_iri}> "{d_new_str}". }}""",
        ask=True,
    )
    # assert not sparql_client.check_if_triple_exist(d.instance_iri, Data_Property_D.predicate_iri, d_new_str, XSD.string.toPython())
    assert sparql_client.query(
        f"""ASK WHERE {{ <{d.instance_iri}> <{Data_Property_D.predicate_iri}> "{second_d_new_str}". }}""",
        ask=True,
    )
    # assert sparql_client.check_if_triple_exist(d.instance_iri, Data_Property_D.predicate_iri, second_d_new_str, XSD.string.toPython())
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a2.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a3.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_B.predicate_iri, b.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a1.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        b.instance_iri, ObjectProperty_B_A.predicate_iri, a2.instance_iri
    )


def test_push_when_remote_changed(initialise_sparql_client):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    c.push_to_kg(sparql_client, -1)
    a1.push_to_kg(sparql_client, -1)
    # now the remote should have connection c --> a2, a3, b, 'c'
    # manually remove remote connection between c and a2, also add remote connection between c and a1
    # this mimics the operation done by other agents
    sparql_client.update(
        f"""
        delete {{<{c.instance_iri}> <{ObjectProperty_C_A.predicate_iri}> <{a2.instance_iri}>}}
        insert {{<{c.instance_iri}> <{ObjectProperty_C_A.predicate_iri}> <{a1.instance_iri}>}}
        where {{}}
        """
    )
    # assert that the previous operation was successful
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a1.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a2.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a3.instance_iri
    )

    # now remove the connection between c and b locally
    c.object_property_c_b = None
    # push to kg again (pull first so that the cache are updated)
    c.push_to_kg(sparql_client, -1, True)
    # check that the triples in the KG are correct
    # i.e. it reflects both manual changes to the remote, as well as the local changes from the python obje
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a1.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a2.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_A.predicate_iri, a3.instance_iri
    )
    assert not sparql_client.check_if_triple_exist(
        c.instance_iri, ObjectProperty_C_B.predicate_iri, b.instance_iri
    )


def test_transitive_property():
    engine_piston = Component(rdfs_label="engine piston")
    engine_valves = Component(rdfs_label="engine valves")
    engine = Component(hasPart=[engine_piston, engine_valves], rdfs_label="engine")
    headlight_part = Component(rdfs_label="headlight part")
    headlight = Component(hasPart=[headlight_part], rdfs_label="headlight")
    wheels = Component(rdfs_label="wheels")
    car = Component(hasPart=[engine, headlight, wheels], rdfs_label="car")
    assert len(HasPart.obtain_transitive_objects(car)) == 6
    assert HasPart.obtain_transitive_objects(car) == set(
        [
            engine,
            headlight,
            wheels,
            headlight_part,
            engine_piston,
            engine_valves,
        ]
    )


@pytest.mark.xfail(
    reason="reverting the local changes for pydantic fields needs more work"
)
def test_revert_local_changes(initialise_sparql_client):
    a1, a2, a3, b, c, d = init()
    sparql_client = initialise_sparql_client
    d.push_to_kg(sparql_client, -1)
    assert bool(d._latest_cache)  # cache should not be empty
    assert sparql_client.get_amount_of_triples() == 20
    # there shouldn't be any connection between d and b
    assert not bool(d.object_property_d_b)
    # add connection between d and b, then revert the changes
    d.object_property_d_b.append(b)
    assert bool(d.object_property_d_b)
    d.revert_local_changes()
    assert not bool(d.object_property_d_b)


# NOTE below we create classes for test_forward_refs_object_property and test_forward_refs_data_property
# NOTE classes are defined before the object/data properties to test the ForwardRef
# NOTE we are no longer testing ForwardRef for properties as there's no need for it with the new implementation of OGM
# NOTE test ForwardRef on classes see test_forward_references_comprehensive
Fg = ObjectProperty.create_from_base("Fg", ExampleOntology)


@ExampleOntology.irirefs()
class G(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    pass


@ExampleOntology.irirefs(fg=Fg)
class F(GraphBaseModel):
    # rdfs_isDefinedBy = ExampleOntology
    fg: Optional[G] = set()


FProp = DatatypeProperty.create_from_base("FProp", ExampleOntology)


F1 = create_model("F1", fProp=(ForwardRef("Optional[str]"), set()), __base__=F)
F2 = create_model("F2", fProp=(ForwardRef("str"), ...), __base__=F)
F3 = create_model("F3", fProp=(ForwardRef("str"), ...), __base__=F)


F1Prop = FProp.create_from_base("F1Prop", ExampleOntology)
F2Prop = FProp.create_from_base("F2Prop", ExampleOntology)
F3Prop = FProp.create_from_base("F3Prop", ExampleOntology)

# NOTE test if irirefs are properly handled when called as a function
F1 = ExampleOntology.irirefs(fProp=F1Prop)(F1)
F2 = ExampleOntology.irirefs(fProp=F2Prop)(F2)
F3 = ExampleOntology.irirefs(fProp=F3Prop)(F3)

# global forward reference test classes - defined at module level to ensure proper scope
# for forward reference resolution during model_rebuild()
# if defined inside a function, it would not be accessible for the model_rebuild
# as the class will be noted as function_name.<locals>.ClassName
OwlTestProp1 = ObjectProperty.create_from_base("OwlTestProp1", ExampleOntology)
OwlTestProp2 = ObjectProperty.create_from_base("OwlTestProp2", ExampleOntology)
OwlTestDataProp = DatatypeProperty.create_from_base("OwlTestDataProp", ExampleOntology)


@ExampleOntology.irirefs(references_later=OwlTestProp1, data_field=OwlTestDataProp)
class OwlTestClassA(GraphBaseModel):
    # Forward reference to a class defined later
    references_later: "Optional[list[OwlTestClassB]]" = None
    data_field: Optional[str] = None


@ExampleOntology.irirefs(references_back=OwlTestProp2)
class OwlTestClassB(GraphBaseModel):
    # Reference back to the first class
    references_back: Optional[OwlTestClassA] = None
    name: Optional[str] = None


@ExampleOntology.irirefs()
class OwlTestClassASub(OwlTestClassA):
    # Subclass of OwlTestClassA to test inheritance with forward references
    pass


def test_forward_references_comprehensive():
    def assert_forward_ref_or_resolved_optional_list(annotation, target_cls):
        if isinstance(annotation, ForwardRef):
            return

        assert get_origin(annotation) is Union
        args = get_args(annotation)
        non_none = [a for a in args if a is not type(None)]
        assert len(non_none) == 1
        inner = non_none[0]
        assert get_origin(inner) in (list, List)
        assert get_args(inner)[0] is target_cls

    # test 1: self-referencing class (already exists as Component)
    # component class has: hasPart: Optional[list[Component]] = None
    # this should work without issues
    comp1 = Component(rdfs_label=["Main Component"])
    comp2 = Component(rdfs_label=["Sub Component 1"])
    comp3 = Component(rdfs_label=["Sub Component 2"])

    # test self-reference works
    comp1.hasPart = [comp2, comp3]
    comp2.hasPart = [comp3]

    assert len(comp1.hasPart) == 2
    assert comp2 in comp1.hasPart
    assert comp3 in comp1.hasPart
    assert len(comp2.hasPart) == 1
    assert comp3 in comp2.hasPart
    assert comp3.hasPart is None or len(comp3.hasPart) == 0

    # test 2: mutual references (Circ1 and Circ2)
    # these should work after model rebuilding
    circ1 = Circ1()
    circ2 = Circ2(c2c1={circ1})
    circ1.c1c2 = {circ2}

    assert circ2 in circ1.c1c2
    assert circ1 in circ2.c2c1

    # test 3: string-based forward references
    # create new test classes with string annotations
    ForwardRefProp1 = ObjectProperty.create_from_base(
        "ForwardRefProp1", ExampleOntology
    )
    ForwardRefProp2 = ObjectProperty.create_from_base(
        "ForwardRefProp2", ExampleOntology
    )
    ForwardRefDataProp = DatatypeProperty.create_from_base(
        "ForwardRefDataProp", ExampleOntology
    )

    @ExampleOntology.irirefs(
        ref_to_later=ForwardRefProp1,
        ref_to_self=ForwardRefProp2,
        data_prop=ForwardRefDataProp,
    )
    class ForwardRefTestA(GraphBaseModel):
        # string-based forward reference to a class defined later
        ref_to_later: "Optional[ForwardRefTestB]" = None
        # self-reference using string annotation
        ref_to_self: "Optional[list[ForwardRefTestA]]" = None
        # data property for completeness
        data_prop: Optional[str] = None

    @ExampleOntology.irirefs()
    class ForwardRefTestB(GraphBaseModel):
        name: Optional[str] = None

    # before model rebuild, annotations should be ForwardRef objects
    original_annotation = ForwardRefTestA.model_fields["ref_to_later"].annotation
    assert isinstance(original_annotation, ForwardRef) and str(
        original_annotation
    ).startswith("ForwardRef(")

    # test model rebuilding
    # the forward references should be resolved so that it returns true
    # if the model didn't needed rebuilding, it would return None
    assert ForwardRefTestA.model_rebuild()

    # test 4: instantiation and usage after rebuilding
    test_b1 = ForwardRefTestB(name="Test B Instance 1")
    test_b2 = ForwardRefTestB(name="Test B Instance 2")
    test_a1 = ForwardRefTestA(ref_to_later=test_b1, data_prop="Test A Instance 1")
    test_a2 = ForwardRefTestA(
        ref_to_later=test_b2,
        ref_to_self=[test_a1],
        data_prop="Test A Instance 2",
    )

    # test relationships work correctly
    assert test_a1.ref_to_later == test_b1
    assert test_a1.ref_to_later.name == "Test B Instance 1"
    assert test_a2.ref_to_later == test_b2
    assert test_a2.ref_to_self == [test_a1]
    assert test_a1.ref_to_self is None or len(test_a1.ref_to_self) == 0

    # test 5: complex forward reference scenario
    # circular dependency with multiple levels
    ComplexProp1 = ObjectProperty.create_from_base("ComplexProp1", ExampleOntology)
    ComplexProp2 = ObjectProperty.create_from_base("ComplexProp2", ExampleOntology)
    ComplexProp3 = ObjectProperty.create_from_base("ComplexProp3", ExampleOntology)

    @ExampleOntology.irirefs(parent=ComplexProp1, children=ComplexProp2)
    class TreeNode(GraphBaseModel):
        parent: "Optional[TreeNode]" = None
        children: "Optional[list[TreeNode]]" = None
        value: Optional[str] = None

    @ExampleOntology.irirefs(root=ComplexProp3)
    class Tree(GraphBaseModel):
        root: Optional[TreeNode] = None
        name: Optional[str] = None

    # rebuild models
    TreeNode.model_rebuild()
    Tree.model_rebuild()

    # create a tree structure
    root = TreeNode(value="root")
    child1 = TreeNode(value="child1", parent=root)
    child2 = TreeNode(value="child2", parent=root)
    grandchild = TreeNode(value="grandchild", parent=child1)

    root.children = [child1, child2]
    child1.children = [grandchild]

    tree = Tree(name="Test Tree", root=root)

    # test the structure
    assert tree.root == root
    assert root.parent is None
    assert len(root.children) == 2
    assert child1 in root.children
    assert child2 in root.children
    assert child1.parent == root
    assert child2.parent == root
    assert grandchild.parent == child1
    assert len(child1.children) == 1
    assert grandchild in child1.children

    # test 6: export to owl for classes with forward references
    # uses the globally defined OwlTestClass* classes to test owl export
    # with true forward reference scenarios

    # test owl export with unresolved forward refs
    # the export function should trigger model rebuilding
    # and the forward references should be resolved
    g_triple = Graph()
    # Earlier readiness/export paths can resolve the module-level forward ref
    # before this test runs, so both shapes are valid here.
    assert_forward_ref_or_resolved_optional_list(
        OwlTestClassA.model_fields["references_later"].annotation,
        OwlTestClassB,
    )
    ann_sub = OwlTestClassASub.model_fields["references_later"].annotation
    assert_forward_ref_or_resolved_optional_list(ann_sub, OwlTestClassB)
    g_triple = OwlTestClassA._export_to_owl(g_triple)
    g_triple = OwlTestClassB._export_to_owl(g_triple)
    g_triple = OwlTestClassASub._export_to_owl(g_triple)

    # now rebuild the models should take no effect
    # as the forward references should be resolved already
    assert OwlTestClassA.model_rebuild() is None
    assert OwlTestClassB.model_rebuild() is None
    assert OwlTestClassASub.model_rebuild() is None

    # verify class declarations and properties exist in the export
    assert (URIRef(OwlTestClassA.rdf_type), RDF.type, OWL.Class) in g_triple
    assert (URIRef(OwlTestClassB.rdf_type), RDF.type, OWL.Class) in g_triple
    assert (URIRef(OwlTestClassASub.rdf_type), RDF.type, OWL.Class) in g_triple

    # test that the classes can be instantiated and used
    test_b = OwlTestClassB(name="Test B for OWL")
    test_a = OwlTestClassA(references_later=[test_b], data_field="Test A for OWL")
    test_b.references_back = test_a

    # verify relationships work
    assert len(test_a.references_later) == 1
    assert test_b in test_a.references_later
    assert test_b.references_back == test_a

    # test instance owl export (this tests that instances can be serialized)
    g_instances = Graph()
    g_instances = test_a.graph(g_instances)
    g_instances = test_b.graph(g_instances)

    # verify instance triples exist
    assert (
        URIRef(test_a.instance_iri),
        RDF.type,
        URIRef(OwlTestClassA.rdf_type),
    ) in g_instances
    assert (
        URIRef(test_b.instance_iri),
        RDF.type,
        URIRef(OwlTestClassB.rdf_type),
    ) in g_instances


Fg1 = Fg.create_from_base("Fg1", ExampleOntology)
Fg2 = Fg.create_from_base("Fg2", ExampleOntology)
Fg3 = Fg.create_from_base("Fg3", ExampleOntology)


def test_subclassing_object_property():
    # base property should be in the mro
    assert Fg in Fg1.__mro__
    assert Fg in Fg2.__mro__
    assert Fg in Fg3.__mro__
    # predicate_iri should be set different from its base
    assert Fg1.predicate_iri != Fg.predicate_iri
    assert Fg2.predicate_iri != Fg.predicate_iri
    assert Fg3.predicate_iri != Fg.predicate_iri


def test_subclassing_data_property():
    # base property should be in the mro
    assert FProp in F1Prop.__mro__
    assert FProp in F2Prop.__mro__
    assert FProp in F3Prop.__mro__
    # predicate_iri should be set different from its base
    assert F1Prop.predicate_iri != FProp.predicate_iri
    assert F2Prop.predicate_iri != FProp.predicate_iri
    assert F3Prop.predicate_iri != FProp.predicate_iri


def test_subclassing_transitive_property():
    # base property should be in the mro
    assert TransitiveProperty in HasPart.__mro__
    # predicate_iri should be set different from its base
    assert HasPart.predicate_iri != TransitiveProperty.predicate_iri


# NOTE below we define classes for testing circular graph pattern
C1C2 = ObjectProperty.create_from_base("C1C2", ExampleOntology)


@ExampleOntology.irirefs(c1c2=C1C2)
class Circ1(GraphBaseModel):
    c1c2: Set[Circ2] = Field(default_factory=set)


C2C1 = ObjectProperty.create_from_base("C2C1", ExampleOntology)


@ExampleOntology.irirefs(c2c1=C2C1)
class Circ2(GraphBaseModel):
    c2c1: Set[Circ1] = Field(default_factory=set, min_length=1, max_length=1)


def test_pull_circular_graph_pattern(initialise_sparql_client):
    # prepare data
    g = Graph()
    iri_circ_1 = f"https://{str(uuid.uuid4())}"
    iri_circ_2 = f"https://{str(uuid.uuid4())}"
    g.add((URIRef(iri_circ_1), RDF.type, URIRef(Circ1.rdf_type)))
    g.add((URIRef(iri_circ_1), URIRef(C1C2.predicate_iri), URIRef(iri_circ_2)))
    g.add((URIRef(iri_circ_2), RDF.type, URIRef(Circ2.rdf_type)))
    g.add((URIRef(iri_circ_2), URIRef(C2C1.predicate_iri), URIRef(iri_circ_1)))
    sparql_client = initialise_sparql_client
    sparql_client.upload(g)
    # assert that circ1/circ2 doesn't exist in python
    assert KnowledgeGraph.get_object_from_lookup(iri_circ_1) is None
    assert KnowledgeGraph.get_object_from_lookup(iri_circ_2) is None
    # pull circ2 from knowledge graph
    circ2 = Circ2.pull_from_kg([iri_circ_2], sparql_client, -1)[0]
    # check that circ1 should be pulled as an object
    # and both directions of the circular reference should contain object references
    assert len(circ2.c2c1) == 1
    circ1 = next(iter(circ2.c2c1))
    assert circ1.instance_iri == iri_circ_1
    assert len(circ1.c1c2) == 1
    circ2_ref = next(iter(circ1.c1c2))
    assert circ2_ref.instance_iri == circ2.instance_iri
    assert isinstance(circ2_ref, Circ2)  # should be an object, not a string
    assert repr(circ2_ref) == repr(circ2)  # should be the same object


def test_pull_same_iri_concurrent_calls_share_loaded_object(
    initialise_sparql_client, monkeypatch
):
    KnowledgeGraph.clear_object_lookup()
    if KnowledgeGraph.iri_pull_reservations is not None:
        KnowledgeGraph.iri_pull_reservations.clear()
    if KnowledgeGraph.iri_loading_in_progress is not None:
        KnowledgeGraph.iri_loading_in_progress.clear()

    g = Graph()
    iri_circ_1 = f"https://{str(uuid.uuid4())}"
    iri_circ_2 = f"https://{str(uuid.uuid4())}"
    g.add((URIRef(iri_circ_1), RDF.type, URIRef(Circ1.rdf_type)))
    g.add((URIRef(iri_circ_1), URIRef(C1C2.predicate_iri), URIRef(iri_circ_2)))
    g.add((URIRef(iri_circ_2), RDF.type, URIRef(Circ2.rdf_type)))
    g.add((URIRef(iri_circ_2), URIRef(C2C1.predicate_iri), URIRef(iri_circ_1)))

    base_client = initialise_sparql_client
    base_client.upload(g)

    root_query_started = threading.Event()
    second_pull_started = threading.Event()
    root_placeholder_registered = threading.Event()

    class CoordinatedClient:
        def __init__(self, inner):
            self.inner = inner
            self._root_query_calls = 0
            self._lock = threading.Lock()

        def get_outgoing_and_attributes(self, iris):
            iris = set(iris)
            if iris == {iri_circ_2}:
                with self._lock:
                    self._root_query_calls += 1
                    call_index = self._root_query_calls
                if call_index == 1:
                    root_query_started.set()
                    time.sleep(0.05)
            return self.inner.get_outgoing_and_attributes(iris)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    coordinated_client = CoordinatedClient(base_client)
    original_add = KnowledgeGraph._add_iri_to_loading.__func__

    def pause_owner_after_publishing_placeholder(cls, iri_placeholder):
        original_add(cls, iri_placeholder)
        if iri_placeholder.instance_iri != iri_circ_2:
            return
        if root_placeholder_registered.is_set():
            return
        root_placeholder_registered.set()
        assert second_pull_started.wait(timeout=1)
        # Keep the owner inside pull_from_kg() after publishing the shallow
        # placeholder so the concurrent caller has to coordinate through the
        # reservation path instead of issuing a second fetch.
        time.sleep(0.2)

    monkeypatch.setattr(
        KnowledgeGraph,
        "_add_iri_to_loading",
        classmethod(pause_owner_after_publishing_placeholder),
    )

    results = []
    errors = []

    def worker(label):
        try:
            if label == "B":
                second_pull_started.set()
            obj = Circ2.pull_from_kg([iri_circ_2], coordinated_client, -1)[0]
            results.append((label, id(obj), obj.is_loaded(), len(obj.c2c1)))
        except Exception as exc:
            errors.append((label, type(exc).__name__, str(exc)))

    thread_a = threading.Thread(target=worker, args=("A",))
    thread_b = threading.Thread(target=worker, args=("B",))
    thread_a.start()
    assert root_query_started.wait(timeout=1)
    thread_b.start()
    thread_a.join()
    thread_b.join()

    assert errors == []
    assert len(results) == 2
    assert results[0][1] == results[1][1]
    assert all(is_loaded for _, _, is_loaded, _ in results)
    assert coordinated_client._root_query_calls == 1
    assert KnowledgeGraph.iri_pull_reservations == {}
    assert KnowledgeGraph.iri_loading_in_progress == {}
    root = KnowledgeGraph.get_object_from_lookup(iri_circ_2)
    assert root is not None
    assert root.is_loaded()


def test_push_circular_graph_pattern(initialise_sparql_client):
    KnowledgeGraph.clear_object_lookup()
    sparql_client = initialise_sparql_client
    # create objects in python
    circ1 = Circ1()
    circ2 = Circ2(c2c1={circ1})  # pass as set, not list
    circ1.c1c2.add(circ2)  # add object reference (not IRI string)
    # push to triple store
    circ2.push_to_kg(sparql_client, -1)
    # check that the triples are instantiated correctly
    assert sparql_client.get_amount_of_triples() == 4
    assert sparql_client.check_if_triple_exist(
        circ1.instance_iri, RDF.type.toPython(), Circ1.rdf_type
    )
    assert sparql_client.check_if_triple_exist(
        circ1.instance_iri, C1C2.predicate_iri, circ2.instance_iri
    )
    assert sparql_client.check_if_triple_exist(
        circ2.instance_iri, RDF.type.toPython(), Circ2.rdf_type
    )
    assert sparql_client.check_if_triple_exist(
        circ2.instance_iri, C2C1.predicate_iri, circ1.instance_iri
    )


# NOTE this test is put at the end of this test script
# NOTE so that the ForwardRef are not evaluated
# NOTE and therefore can be tested by the tests at the beginning of this file
def test_export_to_graph(recwarn):
    g = ExampleOntology.export_to_graph()
    print([str(w.message) for w in recwarn])
    print(len(recwarn))
    assert len(recwarn) == 8
    warning_messages = [str(w.message) for w in recwarn]
    for c in [Fg1, Fg2, Fg3, FProp]:
        assert (
            f"Warning: property {c} has no domain to be added, i.e. it is not used by any classes!"
            in warning_messages
        )
        assert (
            f"Warning: property {c} has no range to be added, i.e. it is not used by any classes!"
            in warning_messages
        )

    print(g.serialize(format="ttl"))

    # object property C1C2, testing for triples:
    # <https://example.org/example/c1C2> a owl:ObjectProperty ;
    #     rdfs:domain <https://example.org/example/Circ1> ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:range <https://example.org/example/Circ2> .
    assert (URIRef(C1C2.predicate_iri), RDF.type, OWL.ObjectProperty) in g
    assert (
        URIRef(C1C2.predicate_iri),
        RDFS.domain,
        URIRef(Circ1.rdf_type),
    ) in g
    assert (
        URIRef(C1C2.predicate_iri),
        RDFS.range,
        URIRef(Circ2.rdf_type),
    ) in g
    assert (
        URIRef(C1C2.predicate_iri),
        RDFS.isDefinedBy,
        URIRef(ExampleOntology.namespace_iri),
    ) in g

    # data property Data_Property_D, testing for triples:
    # <https://example.org/example/data_Property_D> a owl:DatatypeProperty ;
    #     rdfs:domain [ a owl:Class ;
    #             owl:unionOf ( <https://example.org/example/D> <https://example.org/example/E> ) ] ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:range xsd:string .
    assert (
        URIRef(Data_Property_D.predicate_iri),
        RDF.type,
        OWL.DatatypeProperty,
    ) in g
    assert (URIRef(Data_Property_D.predicate_iri), RDFS.range, XSD.string) in g
    assert (
        URIRef(Data_Property_D.predicate_iri),
        RDFS.isDefinedBy,
        URIRef(ExampleOntology.namespace_iri),
    ) in g
    assert (
        sum(
            1
            for _ in g.triples(
                (URIRef(Data_Property_D.predicate_iri), RDFS.domain, None)
            )
        )
        == 1
    )
    domain_bnode = g.value(URIRef(Data_Property_D.predicate_iri), RDFS.domain)
    assert isinstance(domain_bnode, BNode)
    assert (domain_bnode, RDF.type, OWL.Class) in g
    class_union_bnode = g.value(domain_bnode, OWL.unionOf)
    assert isinstance(class_union_bnode, BNode)
    clz_bnode = g.value(class_union_bnode, RDF.rest)
    assert isinstance(clz_bnode, BNode)
    assert RDF.nil == g.value(clz_bnode, RDF.rest)
    assert set(
        [
            g.value(class_union_bnode, RDF.first).toPython(),
            g.value(clz_bnode, RDF.first).toPython(),
        ]
    ) == set([D.rdf_type, E.rdf_type])

    # transitive property HasPart, testing for triples:
    # <https://example.org/example/HasPart> a owl:ObjectProperty ;
    #     rdfs:domain <https://example.org/example/Component> ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:range <https://example.org/example/Component> ;
    #     rdfs:subPropertyOf owl:TransitiveProperty .
    assert (URIRef(HasPart.predicate_iri), RDF.type, OWL.ObjectProperty) in g
    assert (
        URIRef(HasPart.predicate_iri),
        RDFS.domain,
        URIRef(Component.rdf_type),
    ) in g
    assert (
        URIRef(HasPart.predicate_iri),
        RDFS.range,
        URIRef(Component.rdf_type),
    ) in g
    assert (
        URIRef(HasPart.predicate_iri),
        RDFS.isDefinedBy,
        URIRef(ExampleOntology.namespace_iri),
    ) in g
    assert (
        URIRef(HasPart.predicate_iri),
        RDFS.subPropertyOf,
        OWL.TransitiveProperty,
    ) in g

    # cardinality constraints, testing for triples:
    # <https://example.org/example/C> a owl:Class ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:subClassOf [ a owl:Restriction ;
    #             owl:maxQualifiedCardinality "1"^^xsd:nonNegativeInteger ;
    #             owl:onClass <https://example.org/example/B> ;
    #             owl:onProperty <https://example.org/example/objectProperty_C_B> ],
    #         [ a owl:Restriction ;
    #             owl:maxQualifiedCardinality "3"^^xsd:nonNegativeInteger ;
    #             owl:onClass <https://example.org/example/A> ;
    #             owl:onProperty <https://example.org/example/objectProperty_C_A> ],
    #         [ a owl:Restriction ;
    #             owl:maxQualifiedCardinality "5"^^xsd:nonNegativeInteger ;
    #             owl:onClass xsd:string ;
    #             owl:onProperty <https://example.org/example/data_Property_C> ] .
    # test for C being a class and its properties
    assert (URIRef(C.rdf_type), RDF.type, OWL.Class) in g
    assert (
        URIRef(C.rdf_type),
        RDFS.isDefinedBy,
        URIRef(ExampleOntology.namespace_iri),
    ) in g
    assert sum(1 for _ in g.triples((URIRef(C.rdf_type), RDFS.subClassOf, None))) == 3
    # check each subclass restriction
    for restriction in g.objects(URIRef(C.rdf_type), RDFS.subClassOf):
        assert isinstance(restriction, BNode)
        assert (restriction, RDF.type, OWL.Restriction) in g

        max_cardinality = g.value(restriction, OWL.maxQualifiedCardinality)
        on_class = g.value(restriction, OWL.onClass).toPython()
        on_property = g.value(restriction, OWL.onProperty).toPython()

        assert max_cardinality is not None
        assert on_class is not None
        assert on_property is not None

        if max_cardinality == Literal("1", datatype=XSD.nonNegativeInteger):
            assert on_class == B.rdf_type
            assert on_property == ObjectProperty_C_B.predicate_iri
        elif max_cardinality == Literal("3", datatype=XSD.nonNegativeInteger):
            assert on_class == A.rdf_type
            assert on_property == ObjectProperty_C_A.predicate_iri
        elif max_cardinality == Literal("5", datatype=XSD.nonNegativeInteger):
            assert on_class == XSD.string.toPython()
            assert on_property == Data_Property_C.predicate_iri
        else:
            assert False, "Unexpected cardinality or restriction"

    # test that D (which has properties without explicit maximum cardinality)
    # does NOT have any cardinality restrictions in the exported OWL
    # Class D has these properties:
    # - object_property_d_c: List[C]  (no explicit max, should default to inf but not be serialized)
    # - object_property_d_b: Optional[List[B]] = []  (no explicit max)
    # - object_property_d_a: List[A]  (no explicit max, should default to inf but not be serialized)
    # - data_property_d: Optional[list[str]] = None  (no explicit max)
    # None of these should generate cardinality restrictions
    assert (URIRef(D.rdf_type), RDF.type, OWL.Class) in g
    assert (
        URIRef(D.rdf_type),
        RDFS.isDefinedBy,
        URIRef(ExampleOntology.namespace_iri),
    ) in g

    # D should have NO cardinality restrictions (no rdfs:subClassOf with owl:Restriction)
    # because none of its list properties have explicit min/max cardinality constraints
    d_restrictions = list(g.objects(URIRef(D.rdf_type), RDFS.subClassOf))
    # Filter out only the restrictions (BNodes that are owl:Restriction)
    cardinality_restrictions = [
        r
        for r in d_restrictions
        if isinstance(r, BNode) and (r, RDF.type, OWL.Restriction) in g
    ]
    assert len(cardinality_restrictions) == 0, (
        f"Class D should not have any cardinality restrictions, but found {len(cardinality_restrictions)}"
    )

    # no cardinality-related triples exist for class D
    for restriction in d_restrictions:
        if isinstance(restriction, BNode):
            # If there is any BNode subclass relation, make sure it's not a cardinality restriction
            max_cardinality = g.value(restriction, OWL.maxQualifiedCardinality)
            min_cardinality = g.value(restriction, OWL.minQualifiedCardinality)
            qualified_cardinality = g.value(restriction, OWL.qualifiedCardinality)
            assert max_cardinality is None, (
                "Class D should not have maxQualifiedCardinality restrictions"
            )
            assert min_cardinality is None, (
                "Class D should not have minQualifiedCardinality restrictions"
            )
            assert qualified_cardinality is None, (
                "Class D should not have qualifiedCardinality restrictions"
            )

    # cardinality constraints for Circ1 and Circ2, testing for triples:
    # <https://example.org/example/Circ2> a owl:Class ;
    # rdfs:isDefinedBy <https://example.org/example> ;
    # rdfs:subClassOf [ a owl:Restriction ;
    #         owl:onClass <https://example.org/example/Circ1> ;
    #         owl:onProperty <https://example.org/example/c2C1> ;
    #         owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ] .
    # test for Circ2 should have qualified cardinality but not max nor min
    assert (URIRef(Circ2.rdf_type), RDF.type, OWL.Class) in g
    assert (
        URIRef(Circ2.rdf_type),
        RDFS.isDefinedBy,
        URIRef(ExampleOntology.namespace_iri),
    ) in g
    assert (
        sum(1 for _ in g.triples((URIRef(Circ2.rdf_type), RDFS.subClassOf, None))) == 1
    )
    # check the subclass restriction
    for restriction in g.objects(URIRef(Circ2.rdf_type), RDFS.subClassOf):
        assert isinstance(restriction, BNode)
        assert (restriction, RDF.type, OWL.Restriction) in g

        max_cardinality = g.value(restriction, OWL.maxQualifiedCardinality)
        min_cardinality = g.value(restriction, OWL.minQualifiedCardinality)
        qualified_cardinality = g.value(restriction, OWL.qualifiedCardinality)
        on_class = g.value(restriction, OWL.onClass).toPython()
        on_property = g.value(restriction, OWL.onProperty).toPython()

        assert max_cardinality is None
        assert min_cardinality is None
        assert qualified_cardinality == Literal("1", datatype=XSD.nonNegativeInteger)
        assert on_class == Circ1.rdf_type
        assert on_property == C2C1.predicate_iri


def test_graph_and_triples():
    a1, a2, a3, b, c, d = init()
    # KnowledgeGraph.graph() should be equivalent to:
    # a1.graph() + a2.graph() + a3.graph() + b.graph() + c.graph() + d.graph()
    g = KnowledgeGraph.graph()

    # 6 triples: instance rdf:type
    assert (URIRef(a1.instance_iri), RDF.type, URIRef(a1.rdf_type)) in g
    assert (URIRef(a2.instance_iri), RDF.type, URIRef(a2.rdf_type)) in g
    assert (URIRef(a3.instance_iri), RDF.type, URIRef(a3.rdf_type)) in g
    assert (URIRef(b.instance_iri), RDF.type, URIRef(b.rdf_type)) in g
    assert (URIRef(c.instance_iri), RDF.type, URIRef(c.rdf_type)) in g
    assert (URIRef(d.instance_iri), RDF.type, URIRef(d.rdf_type)) in g
    print(g.serialize(format="ttl"))
    # 1 triple: a1 --> 'a1'
    assert (
        URIRef(a1.instance_iri),
        URIRef(DataProperty_A.predicate_iri),
        Literal("a1"),
    ) in g
    # 1 triple: a2 --> 'a2'
    assert (
        URIRef(a2.instance_iri),
        URIRef(DataProperty_A.predicate_iri),
        Literal("a2"),
    ) in g
    # 1 triple: a3 --> 'a3'
    assert (
        URIRef(a3.instance_iri),
        URIRef(DataProperty_A.predicate_iri),
        Literal("a3"),
    ) in g
    # 3 triples: b --> a1, a2, 3
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in g
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a2.instance_iri),
    ) in g
    assert (
        URIRef(b.instance_iri),
        URIRef(DataProperty_B.predicate_iri),
        Literal(3),
    ) in g
    # 4 triples: c --> a2, a3, b, 'c'
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a2.instance_iri),
    ) in g
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_A.predicate_iri),
        URIRef(a3.instance_iri),
    ) in g
    assert (
        URIRef(c.instance_iri),
        URIRef(ObjectProperty_C_B.predicate_iri),
        URIRef(b.instance_iri),
    ) in g
    assert (
        URIRef(c.instance_iri),
        URIRef(Data_Property_C.predicate_iri),
        Literal("c"),
    ) in g
    # 2 triples: d --> a1, c
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in g
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_C.predicate_iri),
        URIRef(c.instance_iri),
    ) in g

    # in total 20 triples
    assert sum(1 for _ in g.triples((None, None, None))) == 20


def test_all_triples_of_nodes():
    a1, a2, a3, b, c, d = init()
    g = KnowledgeGraph.all_triples_of_nodes(a1.instance_iri)
    # 1 triple: instance rdf:type
    assert (URIRef(a1.instance_iri), RDF.type, URIRef(a1.rdf_type)) in g
    # 1 triple: a1 --> 'a1'
    assert (
        URIRef(a1.instance_iri),
        URIRef(DataProperty_A.predicate_iri),
        Literal("a1"),
    ) in g
    # 1 triple: a1 --> 'a1 comment'
    assert (
        URIRef(a1.instance_iri),
        URIRef(RDFS.comment),
        Literal("a1 comment"),
    ) in g
    # 1 triple: a1 --> 'a1 label'
    assert (
        URIRef(a1.instance_iri),
        URIRef(RDFS.label),
        Literal("a1 label"),
    ) in g
    # 1 triple: b --> a1
    assert (
        URIRef(b.instance_iri),
        URIRef(ObjectProperty_B_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in g
    # 1 triple: d --> a1
    assert (
        URIRef(d.instance_iri),
        URIRef(ObjectProperty_D_A.predicate_iri),
        URIRef(a1.instance_iri),
    ) in g
    # in total 6 triples
    assert sum(1 for _ in g.triples((None, None, None))) == 6


def test_cls_rdfs_comment_label():
    comments = ["comment1", "comment2", "comment3"]
    labels = ["label1", "label2"]

    class TestRdfsCommentLabel(E):
        rdfs_comment_clz = comments
        rdfs_label_clz = labels

    class TestRdfsCommentLabelDataProperty(DatatypeProperty):
        rdfs_isDefinedBy = ExampleOntology
        rdfs_comment_clz = comments
        rdfs_label_clz = labels

    class TestRdfsCommentLabelObjectProperty(ObjectProperty):
        rdfs_isDefinedBy = ExampleOntology
        rdfs_comment_clz = comments
        rdfs_label_clz = labels

    g = Graph()
    g = TestRdfsCommentLabel._export_to_owl(g)
    g = TestRdfsCommentLabelDataProperty._export_to_owl(g, set(), set())
    g = TestRdfsCommentLabelObjectProperty._export_to_owl(g, set(), set())
    # rdfs:comment triple
    for comment in comments:
        assert (
            URIRef(TestRdfsCommentLabel.rdf_type),
            URIRef(RDFS.comment),
            Literal(comment),
        ) in g
        assert (
            URIRef(TestRdfsCommentLabelDataProperty.predicate_iri),
            URIRef(RDFS.comment),
            Literal(comment),
        ) in g
        assert (
            URIRef(TestRdfsCommentLabelObjectProperty.predicate_iri),
            URIRef(RDFS.comment),
            Literal(comment),
        ) in g
    # rdfs:label triple
    for label in labels:
        assert (
            URIRef(TestRdfsCommentLabel.rdf_type),
            URIRef(RDFS.label),
            Literal(label),
        ) in g
        assert (
            URIRef(TestRdfsCommentLabelDataProperty.predicate_iri),
            URIRef(RDFS.label),
            Literal(label),
        ) in g
        assert (
            URIRef(TestRdfsCommentLabelObjectProperty.predicate_iri),
            URIRef(RDFS.label),
            Literal(label),
        ) in g


def test_instances_with_multiple_rdf_type(initialise_sparql_client, recwarn):
    a1, a2, a3, b, c, d = init()
    # create data property and classes for this test
    Data_Property_E_Sub = DatatypeProperty.create_from_base(
        "Data_Property_E_Sub", ExampleOntology
    )
    Data_Property_E_Para = DatatypeProperty.create_from_base(
        "Data_Property_Parallel_To_E", ExampleOntology
    )

    @ExampleOntology.irirefs(data_property_e_sub=Data_Property_E_Sub)
    class E_Sub(E):
        # this class is used to test the case that the object is pulled from the KG with the correct level of subclass
        # i.e. if the object is instance of E but pulled using class D, it should NOT be pulled as E_Sub even E_Sub is a subclass of E
        data_property_e_sub: list[str]

    @ExampleOntology.irirefs(data_property_e_para=Data_Property_E_Para)
    class E_Para(D):
        data_property_e_para: list[str]

    # create an object e and e_sub and push it to the KG
    INFO_NOT_LOST_FOR_E_SUB = "this is to test information not lost for e_sub"
    INFO_NOT_LOST_FOR_E_PARA = "this is to test information not lost for parallel_to_e"
    NEW_INFO_FOR_E_SUB = "this is to test new information for e_sub"
    NEW_INFO_FOR_E_PARA = "this is to test new information for parallel_to_e"
    e = E(object_property_d_a=[a1], object_property_d_c=[c])
    e_sub = E_Sub(
        object_property_d_a=[a1],
        object_property_d_c=[c],
        data_property_e_sub=[INFO_NOT_LOST_FOR_E_SUB],
    )
    e_para = E_Para(
        object_property_d_a=[a1],
        object_property_d_c=[c],
        data_property_e_para=[INFO_NOT_LOST_FOR_E_PARA],
    )
    sparql_client = initialise_sparql_client
    e.push_to_kg(sparql_client, -1)
    e_sub.push_to_kg(sparql_client, -1)
    e_para.push_to_kg(sparql_client, -1)

    # now also insert the triples for additional rdf:type of e and e_sub due to subclassing
    sparql_client.update(
        f"insert data {{ <{e.instance_iri}> <{RDF.type.toPython()}> <{D.rdf_type}> }}"
    )
    sparql_client.update(
        f"insert data {{ <{e_sub.instance_iri}> <{RDF.type.toPython()}> <{D.rdf_type}> }}"
    )
    sparql_client.update(
        f"insert data {{ <{e_sub.instance_iri}> <{RDF.type.toPython()}> <{E.rdf_type}> }}"
    )
    # create additional triples to make e_para also rdf:type of E_Sub, as well as data property for E_Sub
    sparql_client.update(
        f"insert data {{ <{e_para.instance_iri}> <{RDF.type.toPython()}> <{E_Sub.rdf_type}> }}"
    )
    sparql_client.update(
        f'insert data {{ <{e_para.instance_iri}> <{Data_Property_E_Sub.predicate_iri}> "{INFO_NOT_LOST_FOR_E_SUB}" }}'
    )

    # after clearing the ontology object lookup, the object should be pulled from the KG again as a fresh object
    KnowledgeGraph.clear_object_lookup()

    # test 1: pull the object e using D class but it should return as E object
    e_pulled = D.pull_from_kg([e.instance_iri], sparql_client, -1)[0]
    # the id of the object should be different, meaning it's a different object
    assert id(e) != id(e_pulled)
    # the pulled object should also be instance of E, but not D
    assert type(e_pulled) is E
    assert type(e_pulled) is not D
    assert type(e_pulled) is not E_Sub

    # test 2: pull the object e using E_Sub class which should raise error
    with pytest.raises(ValueError) as e_info:
        E_Sub.pull_from_kg([e.instance_iri], sparql_client, -1)
    assert e_info.match(f"""The instance {e.instance_iri} is of type """)
    assert e_info.match(f"""{E.rdf_type}""")
    assert e_info.match(f"""{D.rdf_type}""")
    assert e_info.match(
        f"""it doesn't match the rdf:type of class {E_Sub.__name__} <{E_Sub.rdf_type}>"""
    )

    # test 3: pull the object e_sub using D class which should return as E_Sub object
    e_sub_pulled = D.pull_from_kg([e_sub.instance_iri], sparql_client, -1)[0]
    # the id of the object should be different, meaning it's a different object
    assert id(e_sub) != id(e_sub_pulled)
    # the pulled object should also be instance of E_Sub, but not D
    assert type(e_sub_pulled) is E_Sub
    assert type(e_sub_pulled) is not D
    assert type(e_sub_pulled) is not E
    # the information should be preserved
    assert e_sub_pulled.data_property_e_sub == [INFO_NOT_LOST_FOR_E_SUB]

    # test 4: pull the object e_para using D class should throw an error as there's no subclass relation between E_Sub and E_Para
    with pytest.raises(ValueError) as e_info:
        D.pull_from_kg([e_para.instance_iri], sparql_client, -1)
    assert e_info.match(f"""The instance {e_para.instance_iri} is of type """)
    assert e_info.match(f"""Amongst the pulling class {D.__name__} <{D.rdf_type}>""")
    assert e_info.match(f"""and its subclasses: {D.construct_subclass_dictionary()}""")
    assert e_info.match(f"""{E_Sub.rdf_type}""")
    assert e_info.match(f"""{E_Para.rdf_type}""")
    assert e_info.match(
        """there exist classes that are not in the same branch of the inheritance tree"""
    )
    assert e_info.match(
        """please check the inheritance tree is correctly defined in Python"""
    )

    # test 5: pull the object e_para using E_Sub class should return as E_Sub object
    e_para_pulled_as_e_sub = E_Sub.pull_from_kg(
        [e_para.instance_iri], sparql_client, -1
    )[0]
    # the id of the object should be different, meaning it's a different object
    assert id(e_para) != id(e_para_pulled_as_e_sub)
    # the pulled object should also be instance of E_Sub, but not E_Para
    assert type(e_para_pulled_as_e_sub) is E_Sub
    assert type(e_para_pulled_as_e_sub) is not E_Para
    assert type(e_para_pulled_as_e_sub) is not D
    # the information should be preserved
    assert e_para_pulled_as_e_sub.data_property_e_sub == [INFO_NOT_LOST_FOR_E_SUB]
    # if I now change the data property of E_Sub, it should not affect the data property of E_Para which is not pulled as part of e_para_pulled_as_e_sub
    e_para_pulled_as_e_sub.data_property_e_sub.append(NEW_INFO_FOR_E_SUB)
    e_para_pulled_as_e_sub.push_to_kg(sparql_client, -1)
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Sub.predicate_iri}> "{NEW_INFO_FOR_E_SUB}". }}""",
        ask=True,
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Sub.predicate_iri}> "{INFO_NOT_LOST_FOR_E_SUB}". }}""",
        ask=True,
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Para.predicate_iri}> "{INFO_NOT_LOST_FOR_E_PARA}". }}""",
        ask=True,
    )
    # NOTE below doesn't work as the string data property is treated as a non-typed literal by rdflib when inserting
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Sub.predicate_iri, NEW_INFO_FOR_E_SUB, XSD.string.toPython())
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Sub.predicate_iri, INFO_NOT_LOST_FOR_E_SUB, XSD.string.toPython())
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Para.predicate_iri, INFO_NOT_LOST_FOR_E_PARA, XSD.string.toPython())

    # test 6: pull the object e_para using E_Para class should return as E_Para object
    e_para_pulled_as_e_para = E_Para.pull_from_kg(
        [e_para.instance_iri], sparql_client, -1
    )[0]
    # the id of the object should be different, meaning it's a different object
    assert id(e_para) != id(e_para_pulled_as_e_para)
    # the pulled object should also be instance of E_Para, but not E_Sub
    assert type(e_para_pulled_as_e_para) is E_Para
    assert type(e_para_pulled_as_e_para) is not E_Sub
    assert type(e_para_pulled_as_e_para) is not D
    # the information should be preserved
    assert e_para_pulled_as_e_para.data_property_e_para == [INFO_NOT_LOST_FOR_E_PARA]
    # if I now change the data property of E_Para, it should not affect the data property of E_Sub which is not pulled as part of e_para_pulled_as_e_para
    e_para_pulled_as_e_para.data_property_e_para.append(NEW_INFO_FOR_E_PARA)
    e_para_pulled_as_e_para.push_to_kg(sparql_client, -1)
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Para.predicate_iri}> "{NEW_INFO_FOR_E_PARA}". }}""",
        ask=True,
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Para.predicate_iri}> "{INFO_NOT_LOST_FOR_E_PARA}". }}""",
        ask=True,
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Sub.predicate_iri}> "{INFO_NOT_LOST_FOR_E_SUB}". }}""",
        ask=True,
    )
    assert sparql_client.query(
        f"""ASK WHERE {{ <{e_para.instance_iri}> <{Data_Property_E_Sub.predicate_iri}> "{NEW_INFO_FOR_E_SUB}". }}""",
        ask=True,
    )
    # NOTE below doesn't work as the string data property is treated as a non-typed literal by rdflib when inserting
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Para.predicate_iri, NEW_INFO_FOR_E_PARA, XSD.string.toPython())
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Para.predicate_iri, INFO_NOT_LOST_FOR_E_PARA, XSD.string.toPython())
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Sub.predicate_iri, INFO_NOT_LOST_FOR_E_SUB, XSD.string.toPython())
    # assert sparql_client.check_if_triple_exist(e_para.instance_iri, Data_Property_E_Sub.predicate_iri, NEW_INFO_FOR_E_SUB, XSD.string.toPython())

    # test 7: create a new class and make it subclass of E_Sub and E_Para, then pulling it with D class should return as the new class object
    class New_E_Super_Sub(E_Para, E_Sub):
        pass

    # make the object e_para also rdf:type of New_E_Super_Sub
    sparql_client.update(
        f"insert data {{ <{e_para.instance_iri}> <{RDF.type.toPython()}> <{New_E_Super_Sub.rdf_type}> }}"
    )
    e_super_sub = D.pull_from_kg([e_para.instance_iri], sparql_client, -1)[0]
    # the id of the object should be different, meaning it's a different object
    assert id(e_para) != id(e_super_sub)
    # the pulled object should also be instance of New_E_Super_Sub, but not E_Sub nor E_Para
    assert type(e_super_sub) is New_E_Super_Sub
    assert type(e_super_sub) is not E_Sub
    assert type(e_super_sub) is not E_Para
    assert type(e_super_sub) is not D
    # the information should be preserved
    assert set(e_super_sub.data_property_e_para) == {
        INFO_NOT_LOST_FOR_E_PARA,
        NEW_INFO_FOR_E_PARA,
    }
    assert set(e_super_sub.data_property_e_sub) == {
        INFO_NOT_LOST_FOR_E_SUB,
        NEW_INFO_FOR_E_SUB,
    }

    # final check: all the warning messages when overiwritting the pulled object in the registry
    for w in recwarn:
        print(w.message)
        same_iri_warnings = [
            w for w in recwarn if "An object with the same IRI" in str(w.message)
        ]
    assert len(same_iri_warnings) == 2
    warning_message_1 = str(same_iri_warnings[0].message)
    assert (
        f"""An object with the same IRI {e_para.instance_iri} has already been instantiated and registered with type {E_Sub.__name__}. Replacing its registration now with type {E_Para.__name__}."""
        in warning_message_1
    )
    warning_message_2 = str(same_iri_warnings[1].message)
    assert (
        f"""An object with the same IRI {e_para.instance_iri} has already been instantiated and registered with type {E_Para.__name__}. Replacing its registration now with type {New_E_Super_Sub.__name__}."""
        in warning_message_2
    )


def test_load_nested_json():
    class TestJSONOntology(BaseOntology):
        base_url = "https://dummy.example/kg/"
        namespace = "example"
        owl_versionInfo = "0.0.1"
        rdfs_comment = "An example ontology"

    TestJSONOntology.set_dev_mode()

    Has = TestJSONOntology.create_object_property("Has")

    @TestJSONOntology.irirefs(has=Has)
    class I(GraphBaseModel):
        # rdfs_isDefinedBy = TestJSONOntology
        has: set[I] = set()

    # class I1(I):
    #     pass

    # class I2(I):
    #     pass

    # class I3(I):
    #     pass

    # Here we define the nested JSON to be loaded
    i1_iri = f"https://dummy.example/kg/example/I1_{str(uuid.uuid4())}"
    i2_iri = f"https://dummy.example/kg/example/I2_{str(uuid.uuid4())}"
    i3_iri = f"https://dummy.example/kg/example/I3_{str(uuid.uuid4())}"
    json_data = {
        "instance_iri": i1_iri,
        "has": [
            {
                "instance_iri": i2_iri,
                "has": [{"instance_iri": i3_iri, "has": []}],
            },
            {"instance_iri": i3_iri, "has": []},
        ],
    }

    # Load the JSON data into the class
    ogm_loaded_i1 = I.model_validate_json(json.dumps(json_data))

    # Now we can check the loaded data
    assert ogm_loaded_i1.has == {i2_iri, i3_iri}
    ogm_loaded_i2 = KnowledgeGraph.get_object_from_lookup(i2_iri)
    assert ogm_loaded_i2.has == {i3_iri}
    ogm_loaded_i3 = KnowledgeGraph.get_object_from_lookup(i3_iri)
    assert ogm_loaded_i3.has == set()
    # NOTE importantly, we need to check the id of the i3 pointed by i2 has the same id as the one in the loaded i3
    assert id(ogm_loaded_i3) == id(list(ogm_loaded_i2.has)[0])


def test_no_infinite_cardinality_in_owl_export():
    # test properties for this specific test
    TestDataProp = DatatypeProperty.create_from_base("TestDataProp", ExampleOntology)
    TestObjectProp = ObjectProperty.create_from_base("TestObjectProp", ExampleOntology)
    TestConstrainedDataProp = DatatypeProperty.create_from_base(
        "TestConstrainedDataProp", ExampleOntology
    )
    TestConstrainedObjectProp = ObjectProperty.create_from_base(
        "TestConstrainedObjectProp", ExampleOntology
    )

    @ExampleOntology.irirefs(
        unconstrained_list=TestDataProp,
        constrained_list=TestConstrainedDataProp,
        unconstrained_objects=TestObjectProp,
        constrained_objects=TestConstrainedObjectProp,
    )
    class TestCardinality(GraphBaseModel):
        # properties without explicit cardinality - should NOT generate cardinality restrictions
        unconstrained_list: list[
            str
        ]  # No Field constraints - should default to [0, inf] but not be serialized
        unconstrained_objects: list[
            A
        ]  # No Field constraints - should default to [0, inf] but not be serialized

        # properties with explicit cardinality - SHOULD generate cardinality restrictions
        constrained_list: Annotated[list[str], Field(min_length=1, max_length=5)]
        constrained_objects: Annotated[list[A], Field(min_length=2, max_length=3)]

    # export the class to OWL
    g = Graph()
    g = TestCardinality._export_to_owl(g)

    # test that the class exists
    assert (URIRef(TestCardinality.rdf_type), RDF.type, OWL.Class) in g

    # count cardinality restrictions for this class
    restrictions = list(g.objects(URIRef(TestCardinality.rdf_type), RDFS.subClassOf))
    cardinality_restrictions = [
        r
        for r in restrictions
        if isinstance(r, BNode) and (r, RDF.type, OWL.Restriction) in g
    ]

    # should have exactly 2 cardinality restrictions (one for each constrained property)
    assert len(cardinality_restrictions) == 2, (
        f"Expected 2 cardinality restrictions, got {len(cardinality_restrictions)}"
    )

    # check each restriction
    found_constrained_data = False
    found_constrained_object = False

    for restriction in cardinality_restrictions:
        on_property = g.value(restriction, OWL.onProperty).toPython()
        max_cardinality = g.value(restriction, OWL.maxQualifiedCardinality)
        min_cardinality = g.value(restriction, OWL.minQualifiedCardinality)

        if on_property == TestConstrainedDataProp.predicate_iri:
            found_constrained_data = True
            assert max_cardinality == Literal("5", datatype=XSD.nonNegativeInteger)
            assert min_cardinality == Literal("1", datatype=XSD.nonNegativeInteger)
        elif on_property == TestConstrainedObjectProp.predicate_iri:
            found_constrained_object = True
            assert max_cardinality == Literal("3", datatype=XSD.nonNegativeInteger)
            assert min_cardinality == Literal("2", datatype=XSD.nonNegativeInteger)
        else:
            # No restriction should exist for unconstrained properties
            assert False, (
                f"Unexpected cardinality restriction for property: {on_property}"
            )

    assert found_constrained_data, (
        "Missing cardinality restriction for constrained data property"
    )
    assert found_constrained_object, (
        "Missing cardinality restriction for constrained object property"
    )

    # verify NO restrictions exist for unconstrained properties
    for restriction in cardinality_restrictions:
        on_property = g.value(restriction, OWL.onProperty).toPython()
        assert on_property not in [
            TestDataProp.predicate_iri,
            TestObjectProp.predicate_iri,
        ], (
            f"Found unexpected cardinality restriction for unconstrained property: {on_property}"
        )

    # verify that no infinite cardinality values exist anywhere in the graph
    ttl_output = g.serialize(format="turtle")
    assert '"inf"^^xsd:nonNegativeInteger' not in ttl_output, (
        "Found infinite cardinality value in OWL export - this should not happen"
    )
    assert 'maxQualifiedCardinality "inf"' not in ttl_output, (
        "Found infinite maxQualifiedCardinality in OWL export - this should not happen"
    )


class TestOntology(BaseOntology):
    """Test ontology for simplified state management tests."""

    namespace = "test"
    base_url = "https://example.org/"


@TestOntology.irirefs()
class TestModel(GraphBaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    required_field: Optional[str] = None  # Field for testing field access control


# View switching test classes
class BaseEntity(GraphBaseModel):
    rdfs_isDefinedBy = TestOntology
    name: str = "default"


class Person(BaseEntity):
    age: int = 0


class Employee(BaseEntity):
    employee_id: str = "000"


class Manager(Employee):
    department: str = "general"


class TestSimplifiedObjectStateEnum:
    """Test the ObjectState enum for simplified state management."""

    def test_enum_values(self):
        assert ObjectState.SHALLOW.value == "shallow"
        assert ObjectState.LOADING.value == "loading"
        assert ObjectState.LOADED.value == "loaded"

    def test_enum_comparison(self):
        assert ObjectState.SHALLOW != ObjectState.LOADED
        assert ObjectState.SHALLOW != ObjectState.LOADING
        assert ObjectState.LOADING != ObjectState.LOADED
        assert ObjectState.SHALLOW == ObjectState.SHALLOW


class TestSimplifiedStateManagement:
    """Test simplified state management for OGM objects."""

    def setup_method(self):
        if TestModel.object_lookup:
            TestModel.object_lookup.clear()

    def test_normal_construction_state(self):
        obj = TestModel(instance_iri="http://example.org/test1", name="Test")
        assert obj._state == ObjectState.LOADED
        assert obj.is_loaded()
        assert not obj.is_shallow()

    def test_shallow_construction_state(self):
        obj = TestModel.shallow_construct("http://example.org/test1")
        assert obj._state == ObjectState.SHALLOW
        assert obj.is_shallow()
        assert not obj.is_loaded()


class TestSimplifiedObjectRegistration:
    """Test object registration behavior with simplified state management."""

    def setup_method(self):
        if TestModel.object_lookup:
            TestModel.object_lookup.clear()

    def test_normal_construction_registration(self):
        obj = TestModel(instance_iri="http://example.org/test1", name="Test")
        obj_id = id(obj)
        assert TestModel.object_lookup["http://example.org/test1"] is obj
        assert id(TestModel.object_lookup["http://example.org/test1"]) == obj_id
        assert len(TestModel.object_lookup) == 1

    def test_shallow_construction_registration(self):
        obj = TestModel.shallow_construct("http://example.org/test1")
        obj_id = id(obj)
        assert TestModel.object_lookup["http://example.org/test1"] is obj
        assert id(TestModel.object_lookup["http://example.org/test1"]) == obj_id
        assert len(TestModel.object_lookup) == 1

    def test_normal_construction_with_existing_loaded(self):
        obj1 = TestModel(instance_iri="http://example.org/test1", name="Original")
        obj1_id = id(obj1)
        obj2 = TestModel(instance_iri="http://example.org/test1", name="New")
        obj2_id = id(obj2)

        # should return the same object and preserve original data
        assert obj1 is obj2
        assert obj1_id == obj2_id  # objects should have the same memory ID
        assert obj1.name == "Original"
        assert len(TestModel.object_lookup) == 1

    def test_shallow_construction_with_existing_object(self):
        # test with existing loaded object
        obj1 = TestModel(instance_iri="http://example.org/test1", name="Original")
        obj1_id = id(obj1)
        obj2 = TestModel.shallow_construct("http://example.org/test1")
        obj2_id = id(obj2)

        assert obj1 is obj2
        assert obj1_id == obj2_id  # objects should have the same memory ID
        assert obj1.name == "Original"
        assert obj1.is_loaded()

        # clear and test with existing shallow object
        TestModel.object_lookup.clear()
        obj3 = TestModel.shallow_construct("http://example.org/test1")
        obj3_id = id(obj3)
        obj4 = TestModel.shallow_construct("http://example.org/test1")
        obj4_id = id(obj4)

        assert obj3 is obj4
        assert obj3_id == obj4_id  # objects should have the same memory ID
        assert obj3.is_shallow()

    def test_normal_construction_with_existing_shallow(self):
        shallow_obj = TestModel.shallow_construct("http://example.org/test1")
        shallow_obj_id = id(shallow_obj)
        loaded_obj = TestModel(
            instance_iri="http://example.org/test1",
            name="Loaded",
            description="Test",
        )
        loaded_obj_id = id(loaded_obj)

        # should return the same object reference but with loaded data
        assert shallow_obj is loaded_obj
        assert shallow_obj_id == loaded_obj_id  # objects should have the same memory ID
        assert shallow_obj._state == ObjectState.LOADED
        assert shallow_obj.name == "Loaded"
        assert shallow_obj.description == "Test"
        assert len(TestModel.object_lookup) == 1


class TestSimplifiedRepresentation:
    """Test string representation with simplified states."""

    def setup_method(self):
        if TestModel.object_lookup:
            TestModel.object_lookup.clear()

    def test_repr_with_simplified_states(self):
        loaded_obj = TestModel(instance_iri="http://example.org/test1", name="Test")
        shallow_obj = TestModel.shallow_construct("http://example.org/test2")

        repr_loaded = repr(loaded_obj)
        repr_shallow = repr(shallow_obj)

        assert "[LOADED]" in repr_loaded
        assert "[SHALLOW]" in repr_shallow


class TestSimplifiedBehaviorExpectations:
    """Test that simplified behavior works as expected."""

    def setup_method(self):
        if TestModel.object_lookup:
            TestModel.object_lookup.clear()

    def test_complete_lifecycle(self):
        # 1. create shallow object
        shallow = TestModel.shallow_construct("http://example.org/test1")
        shallow_id = id(shallow)
        assert shallow.is_shallow()

        # verify that accessing fields on shallow object raises exception
        with pytest.raises(ShallowObjectError):
            _ = shallow.name

        # 2. create loaded object with same IRI - should replace shallow
        loaded = TestModel(
            instance_iri="http://example.org/test1",
            name="Loaded",
            description="Test",
        )
        loaded_id = id(loaded)
        assert shallow is loaded  # same object reference
        assert shallow_id == loaded_id  # objects should have the same memory ID
        assert shallow.is_loaded()  # state updated
        assert shallow.name == "Loaded"  # data populated (now accessible)

        # 3. try to create another object with same IRI - should return existing
        another = TestModel(instance_iri="http://example.org/test1", name="Another")
        another_id = id(another)
        assert another is shallow
        assert another_id == shallow_id  # objects should have the same memory ID
        assert another.name == "Loaded"  # data preserved from first loaded construction

        # 4. shallow construct after loaded - should return existing
        shallow_after = TestModel.shallow_construct("http://example.org/test1")
        shallow_after_id = id(shallow_after)
        assert shallow_after is shallow
        assert shallow_after_id == shallow_id  # objects should have the same memory ID
        assert shallow_after.is_loaded()

    def test_get_by_iri(self):
        obj = TestModel(instance_iri="http://example.org/test1", name="Test")
        obj_id = id(obj)
        retrieved = TestModel.get_by_iri("http://example.org/test1")
        retrieved_id = id(retrieved)

        assert retrieved is obj
        assert retrieved_id == obj_id  # objects should have the same memory ID
        assert TestModel.get_by_iri("http://example.org/nonexistent") is None


class TestMemoryManagement:
    """Test memory management with simplified state."""

    def test_object_lookup_cleanup(self):
        TestModel(instance_iri="http://example.org/test1", name="Test")
        TestModel.shallow_construct("http://example.org/test2")

        assert len(TestModel.object_lookup) == 2

        TestModel.object_lookup.clear()
        assert len(TestModel.object_lookup) == 0


class TestViewSwitching:
    """Test multi-inheritance view switching functionality."""

    def setup_method(self):
        for cls in [BaseEntity, Person, Employee, Manager]:
            if cls.object_lookup:
                cls.object_lookup.clear()

    def test_basic_view_switching(self):
        test_iri = "http://example.org/john_doe"

        # create a Person object
        person = Person(instance_iri=test_iri, name="John Doe", age=30)
        assert type(person).__name__ == "Person"
        assert person.age == 30
        assert Person.object_lookup.get(test_iri) is person

        # create an Employee object with same IRI (should trigger warning and create new object)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            employee = Employee(
                instance_iri=test_iri, name="John Doe", employee_id="E123"
            )

            # check if warning was issued
            assert len(w) == 1
            assert (
                "has already been instantiated and registered with type Person"
                in str(w[0].message)
            )
            assert "Replacing its registration now with type Employee" in str(
                w[0].message
            )

        # verify they are different objects (view switching worked)
        assert type(employee).__name__ == "Employee"
        assert employee.employee_id == "E123"
        assert person is not employee
        assert Employee.object_lookup.get(test_iri) is employee

    def test_same_type_no_warning(self):
        test_iri = "http://example.org/jane_doe"

        person1 = Person(instance_iri=test_iri, name="Jane Doe", age=25)
        person1_id = id(person1)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            person2 = Person(instance_iri=test_iri, name="Jane Updated", age=26)
            person2_id = id(person2)

            # should not issue any warnings
            assert len(w) == 0

        # should return the same object and preserve original data
        assert person1 is person2
        assert person1_id == person2_id  # objects should have the same memory ID
        assert person1.name == "Jane Doe"  # Original data preserved
        assert person1.age == 25

    def test_shallow_construction_behavior(self):
        test_iri = "http://example.org/alex_smith"

        person = Person(instance_iri=test_iri, name="Alex Smith", age=35)
        person_id = id(person)
        shallow_person = Person.shallow_construct(test_iri)
        shallow_person_id = id(shallow_person)

        assert person is shallow_person
        assert person_id == shallow_person_id  # objects should have the same memory ID
        assert shallow_person.is_loaded()


class TestMultipleViewSwitches:
    """Test multiple view switches and warning messages."""

    def setup_method(self):
        for cls in [BaseEntity, Person, Employee, Manager]:
            if cls.object_lookup:
                cls.object_lookup.clear()

    def test_multiple_view_switches(self):
        test_iri = "http://example.org/complex_entity"
        captured_warnings = []

        # capture all warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # create as Person
            person = Person(instance_iri=test_iri, name="Alex Smith", age=35)
            assert type(person).__name__ == "Person"

            # switch to Employee (should warn)
            employee = Employee(
                instance_iri=test_iri, name="Alex Smith", employee_id="E456"
            )
            assert type(employee).__name__ == "Employee"

            # switch to Manager (should warn)
            manager = Manager(
                instance_iri=test_iri,
                name="Alex Smith",
                employee_id="E456",
                department="Engineering",
            )
            assert type(manager).__name__ == "Manager"

            # switch back to Person (no warning - existing Person object is reused)
            person2 = Person(instance_iri=test_iri, name="Alex Smith", age=36)
            assert type(person2).__name__ == "Person"

            # collect warnings
            captured_warnings = [warning.message for warning in w]

        # should capture exactly 2 warnings (Person->Employee, Employee->Manager)
        # no warning for Manager->Person because existing Person object is reused
        assert len(captured_warnings) == 2
        assert "Person" in str(captured_warnings[0]) and "Employee" in str(
            captured_warnings[0]
        )
        assert "Employee" in str(captured_warnings[1]) and "Manager" in str(
            captured_warnings[1]
        )

        # verify objects are different except for person2 which reuses person
        assert person is not employee
        assert employee is not manager
        assert person is person2  # same object reused
        assert id(person) == id(person2)  # should have same memory ID when reused


class TestFieldAccessControl:
    """Test field access control for shallow objects."""

    def setup_method(self):
        if TestModel.object_lookup:
            TestModel.object_lookup.clear()

    def test_shallow_object_field_access_restriction(self):
        shallow_obj = TestModel.shallow_construct("http://example.org/test1")

        # should be able to access instance_iri
        assert shallow_obj.instance_iri == "http://example.org/test1"

        # should be able to access internal attributes
        assert shallow_obj._state == ObjectState.SHALLOW

        # should NOT be able to access regular fields
        with pytest.raises(ShallowObjectError) as exc_info:
            _ = shallow_obj.name

        assert "Cannot access field 'name' on shallow object" in str(exc_info.value)
        assert "needs to be loaded from the knowledge graph first" in str(
            exc_info.value
        )

    def test_loaded_object_field_access_allowed(self):
        loaded_obj = TestModel(
            instance_iri="http://example.org/test1",
            name="Test",
            description="Test description",
        )

        # should be able to access all fields
        assert loaded_obj.instance_iri == "http://example.org/test1"
        assert loaded_obj.name == "Test"
        assert loaded_obj.description == "Test description"
        assert loaded_obj._state == ObjectState.LOADED


def test_direct_inheritance_export_only():
    # test 1: OwlTestClassASub inherits from OwlTestClassA
    # OwlTestClassA inherits from GraphBaseModel

    g = Graph()
    g = OwlTestClassA._export_to_owl(g)
    g = OwlTestClassASub._export_to_owl(g)

    owltest_classsub_iri = OwlTestClassASub.rdf_type
    owltest_class_iri = OwlTestClassA.rdf_type

    # OwlTestClassASub should inherit directly from OwlTestClassA
    # filter out blank nodes (cardinality restrictions) and only look at class inheritance
    owltest_classsub_class_inheritance = []
    for s, p, o in g:
        if (
            s == URIRef(owltest_classsub_iri)
            and p == RDFS.subClassOf
            and isinstance(o, URIRef)
            and not str(o).startswith("N")  # only URIRefs, not blank nodes
        ):  # exclude blank node identifiers
            owltest_classsub_class_inheritance.append(str(o))

    # assertions for direct class inheritance only
    assert len(owltest_classsub_class_inheritance) == 1, (
        f"Expected exactly 1 class inheritance relationship, found {len(owltest_classsub_class_inheritance)}: {owltest_classsub_class_inheritance}"
    )
    assert owltest_class_iri in owltest_classsub_class_inheritance, (
        f"Expected inheritance from {owltest_class_iri}, found: {owltest_classsub_class_inheritance}"
    )

    # verify that OwlTestClassASub does NOT inherit from GraphBaseModel directly
    # (it should only inherit through OwlTestClassA)
    graphbasemodel_iri = (
        GraphBaseModel.rdf_type if hasattr(GraphBaseModel, "rdf_type") else None
    )
    if graphbasemodel_iri:
        assert graphbasemodel_iri not in owltest_classsub_class_inheritance, (
            f"OwlTestClassASub should not directly inherit from GraphBaseModel, found: {owltest_classsub_class_inheritance}"
        )

    # verify that the direct inheritance relationship exists
    direct_inheritance_exists = (
        URIRef(owltest_classsub_iri),
        RDFS.subClassOf,
        URIRef(owltest_class_iri),
    ) in g
    assert direct_inheritance_exists, (
        "Direct inheritance relationship OwlTestClassASub rdfs:subClassOf OwlTestClassA should exist"
    )

    # test 2: create a 3-level hierarchy to test the fix properly
    # this simulates the original issue: C(B) and B(A) should only export C ⊑ B and B ⊑ A, not C ⊑ A
    # see https://github.com/jb2197/akg4pyscf/issues/17
    @ExampleOntology.irirefs()
    class TestBaseClassA(GraphBaseModel):
        pass

    @ExampleOntology.irirefs()
    class TestMiddleClassB(TestBaseClassA):
        pass

    @ExampleOntology.irirefs()
    class TestDerivedClassC(TestMiddleClassB):
        pass

    # export all three classes
    g2 = Graph()
    g2 = TestBaseClassA._export_to_owl(g2)
    g2 = TestMiddleClassB._export_to_owl(g2)
    g2 = TestDerivedClassC._export_to_owl(g2)

    # Check TestDerivedClass inheritance - should ONLY inherit from TestMiddleClassB, NOT TestBaseClassA
    test_derived_iri = TestDerivedClassC.rdf_type
    test_middle_iri = TestMiddleClassB.rdf_type
    test_base_iri = TestBaseClassA.rdf_type

    derived_class_inheritance = []
    for s, p, o in g2:
        if (
            s == URIRef(test_derived_iri)
            and p == RDFS.subClassOf
            and isinstance(o, URIRef)
            and not str(o).startswith("N")
        ):  # exclude blank nodes
            derived_class_inheritance.append(str(o))

    # TestDerivedClassC should only inherit directly from TestMiddleClassB
    assert len(derived_class_inheritance) == 1, (
        f"TestDerivedClassC should have exactly 1 class inheritance, found {len(derived_class_inheritance)}: {derived_class_inheritance}"
    )
    assert test_middle_iri in derived_class_inheritance, (
        f"TestDerivedClassC should inherit from TestMiddleClassB, found: {derived_class_inheritance}"
    )
    assert test_base_iri not in derived_class_inheritance, (
        f"TestDerivedClassC should NOT directly inherit from TestBaseClassA (transitive inheritance), found: {derived_class_inheritance}"
    )

    # check TestMiddleClassB inheritance - should ONLY inherit from TestBaseClassA
    middle_class_inheritance = []
    for s, p, o in g2:
        if (
            s == URIRef(test_middle_iri)
            and p == RDFS.subClassOf
            and isinstance(o, URIRef)
            and not str(o).startswith("N")
        ):  # exclude blank nodes
            middle_class_inheritance.append(str(o))

    assert len(middle_class_inheritance) == 1, (
        f"TestMiddleClassB should have exactly 1 class inheritance, found {len(middle_class_inheritance)}: {middle_class_inheritance}"
    )
    assert test_base_iri in middle_class_inheritance, (
        f"TestMiddleClassB should inherit from TestBaseClassA, found: {middle_class_inheritance}"
    )


def test_circular_reference_repr_safety():
    @ExampleOntology.irirefs()
    class PersonRepr(GraphBaseModel):
        manager: Optional["PersonRepr"] = None
        organization: Optional["OrganizationRepr"] = None

    @ExampleOntology.irirefs()
    class OrganizationRepr(GraphBaseModel):
        ceo: Optional[PersonRepr] = None

    # rebuild models to resolve forward references
    PersonRepr.model_rebuild()
    OrganizationRepr.model_rebuild()

    # test 1: simple objects should work
    person = PersonRepr(instance_iri="http://example.org/TestPerson")
    org = OrganizationRepr(instance_iri="http://example.org/TestOrg")

    # these should not cause recursion
    person_repr = repr(person)
    org_repr = repr(org)

    assert "PersonRepr" in person_repr
    assert "OrganizationRepr" in org_repr
    assert "http://example.org/TestPerson" in person_repr
    assert "http://example.org/TestOrg" in org_repr

    # test 2: shallow objects should work
    shallow_person = PersonRepr.shallow_construct(
        instance_iri="http://example.org/ShallowPerson"
    )
    shallow_org = OrganizationRepr.shallow_construct(
        instance_iri="http://example.org/ShallowOrg"
    )

    shallow_person_repr = repr(shallow_person)
    shallow_org_repr = repr(shallow_org)

    assert "PersonRepr" in shallow_person_repr
    assert "OrganizationRepr" in shallow_org_repr
    assert "http://example.org/ShallowPerson" in shallow_person_repr
    assert "http://example.org/ShallowOrg" in shallow_org_repr

    # test 3: objects with relationships should work (the main test case)
    org_with_ceo = OrganizationRepr(
        instance_iri="http://example.org/CompanyWithCEO",
        ceo=PersonRepr.shallow_construct(instance_iri="http://example.org/CEOPerson"),
    )
    now_create_ceo = PersonRepr(
        instance_iri="http://example.org/CEOPerson", organization=org_with_ceo
    )
    # now_create_ceo should have replaced the shallow ceo in org_with_ceo
    assert org_with_ceo.ceo is now_create_ceo
    assert id(org_with_ceo.ceo) == id(now_create_ceo)

    # this should not cause infinite recursion
    org_with_ceo_repr = repr(org_with_ceo)
    ceo_repr = repr(org_with_ceo.ceo)
    now_create_ceo_repr = repr(now_create_ceo)

    assert "OrganizationRepr" in org_with_ceo_repr
    assert "PersonRepr" in org_with_ceo_repr  # CEO should be mentioned in the org repr
    assert "PersonRepr" in ceo_repr
    assert "http://example.org/CompanyWithCEO" in org_with_ceo_repr
    assert "http://example.org/CEOPerson" in ceo_repr
    assert (
        ceo_repr == now_create_ceo_repr
    )  # should be the same as the one created above

    # test 4: multiple nested repr calls should all work
    nested_reprs = [
        repr(org_with_ceo),
        repr(org_with_ceo.ceo),
        repr(person),
        repr(org),
        repr(shallow_person),
        repr(shallow_org),
    ]

    # all should be strings and not cause recursion
    for nested_repr in nested_reprs:
        assert isinstance(nested_repr, str)
        assert len(nested_repr) > 0


class FieldOverrideOntology(BaseOntology):
    pass


class TestHasProperty(ObjectProperty):
    rdfs_isDefinedBy = FieldOverrideOntology


@FieldOverrideOntology.irirefs(has=TestHasProperty)
class TestParentClass(GraphBaseModel):
    has: Optional[List[TestTypeX]] = None


class TestAnotherParentClass(GraphBaseModel):
    rdfs_isDefinedBy = FieldOverrideOntology


@FieldOverrideOntology.irirefs(has=TestHasProperty)
class TestChildClass(TestParentClass):
    has: Optional[List[TestTypeZ]] = None  # override with different type


class TestMultipleInheritanceChildClass(TestAnotherParentClass, TestParentClass):
    has: Optional[List[TestTypeZ]] = None  # override with different type


@FieldOverrideOntology.irirefs()
class TestTypeX(GraphBaseModel):
    pass


@FieldOverrideOntology.irirefs()
class TestTypeZ(GraphBaseModel):
    pass


def test_field_type_override_owl_export():
    # export to OWL
    g = Graph()
    g = FieldOverrideOntology.export_to_graph(g)
    print(g.serialize(format="turtle"))

    # verify that the parent class still has the original type
    parent_spec = TestParentClass.get_field_spec("has")
    assert parent_spec.resolved_value_type == TestTypeX, (
        f"Parent class field type changed unexpectedly: expected TestTypeX, got {parent_spec.resolved_value_type}"
    )

    # check that the parent class doesn't have the restriction
    parent_iri = TestParentClass.rdf_type
    parent_restrictions = []
    for s, p, o in g:
        if s == URIRef(parent_iri) and p == RDFS.subClassOf and isinstance(o, BNode):
            # this is a restriction on the parent class
            for rs, rp, ro in g:
                if rs == o and rp == OWL.allValuesFrom:
                    parent_restrictions.append(str(ro))

    # check that the child class has the owl:allValuesFrom restriction
    child_iri = TestChildClass.rdf_type
    child_restrictions = []
    for s, p, o in g:
        if s == URIRef(child_iri) and p == RDFS.subClassOf and isinstance(o, BNode):
            # this is a restriction on the child class
            for rs, rp, ro in g:
                if rs == o and rp == OWL.allValuesFrom:
                    child_restrictions.append(str(ro))

    # the child class should have an owl:allValuesFrom restriction to TestTypeZ
    assert TestTypeZ.rdf_type in child_restrictions, (
        f"Expected owl:allValuesFrom restriction to TestTypeZ in child class, found restrictions: {child_restrictions}"
    )

    # verify the restriction structure more thoroughly
    has_all_values_restriction = False
    for s, p, o in g:
        if s == URIRef(child_iri) and p == RDFS.subClassOf and isinstance(o, BNode):
            # check if this blank node is an owl:Restriction with the correct properties
            is_restriction = (o, RDF.type, OWL.Restriction) in g
            has_on_property = (
                o,
                OWL.onProperty,
                URIRef(TestHasProperty.predicate_iri),
            ) in g
            has_all_values_from = (
                o,
                OWL.allValuesFrom,
                URIRef(TestTypeZ.rdf_type),
            ) in g

            if is_restriction and has_on_property and has_all_values_from:
                has_all_values_restriction = True
                break

    assert has_all_values_restriction, (
        "Child class should have properly structured owl:allValuesFrom restriction"
    )

    # TEST MULTIPLE INHERITANCE CHILD CLASS
    # verify that the class hierarchy is set up correctly
    assert issubclass(TestMultipleInheritanceChildClass, TestAnotherParentClass)
    assert issubclass(TestMultipleInheritanceChildClass, TestParentClass)

    # check that the multiple inheritance child class has the owl:allValuesFrom restriction
    multi_child_iri = TestMultipleInheritanceChildClass.rdf_type
    multi_child_restrictions = []
    for s, p, o in g:
        if (
            s == URIRef(multi_child_iri)
            and p == RDFS.subClassOf
            and isinstance(o, BNode)
        ):
            # this is a restriction on the multiple inheritance child class
            for rs, rp, ro in g:
                if rs == o and rp == OWL.allValuesFrom:
                    multi_child_restrictions.append(str(ro))

    # the multiple inheritance child class should have an owl:allValuesFrom restriction to TestTypeZ
    assert TestTypeZ.rdf_type in multi_child_restrictions, (
        f"Expected owl:allValuesFrom restriction to TestTypeZ in multiple inheritance child class, found restrictions: {multi_child_restrictions}"
    )

    # verify the restriction structure more thoroughly for multiple inheritance child class
    has_multi_all_values_restriction = False
    for s, p, o in g:
        if (
            s == URIRef(multi_child_iri)
            and p == RDFS.subClassOf
            and isinstance(o, BNode)
        ):
            # check if this blank node is an owl:Restriction with the correct properties
            is_restriction = (o, RDF.type, OWL.Restriction) in g
            has_on_property = (
                o,
                OWL.onProperty,
                URIRef(TestHasProperty.predicate_iri),
            ) in g
            has_all_values_from = (
                o,
                OWL.allValuesFrom,
                URIRef(TestTypeZ.rdf_type),
            ) in g

            if is_restriction and has_on_property and has_all_values_from:
                has_multi_all_values_restriction = True
                break

    assert has_multi_all_values_restriction, (
        "TestMultipleInheritanceChildClass should have an owl:allValuesFrom restriction with the correct structure"
    )

    # verify that both child classes inherit from their respective parent classes
    assert (
        URIRef(child_iri),
        RDFS.subClassOf,
        URIRef(parent_iri),
    ) in g, "TestChildClass should inherit from TestParentClass"
    assert (
        URIRef(multi_child_iri),
        RDFS.subClassOf,
        URIRef(TestAnotherParentClass.rdf_type),
    ) in g, (
        "TestMultipleInheritanceChildClass should inherit from TestAnotherParentClass"
    )
    assert (
        URIRef(multi_child_iri),
        RDFS.subClassOf,
        URIRef(parent_iri),
    ) in g, "TestMultipleInheritanceChildClass should inherit from TestParentClass"

    # verify that the field type override works correctly at runtime for multiple inheritance
    # test that field info cache correctly identifies the overridden type
    # the overridden field should point to TestTypeZ, not TestTypeX
    multi_child_spec = TestMultipleInheritanceChildClass.get_field_spec("has")
    assert multi_child_spec.resolved_value_type == TestTypeZ, (
        f"Expected field type to be TestTypeZ, but got {multi_child_spec.resolved_value_type}"
    )

    # also verify for regular single inheritance child class
    child_spec = TestChildClass.get_field_spec("has")
    assert child_spec.resolved_value_type == TestTypeZ, (
        f"Expected field type to be TestTypeZ for single inheritance, but got {child_spec.resolved_value_type}"
    )


# --------------------------------------------------------------------------------------
# Tuple-typed fields (variable-length and fixed-length homogeneous) with push/pull and OWL cardinality

TupleVarBoolProp = DatatypeProperty.create_from_base(
    "TupleVarBoolProp", ExampleOntology
)
TupleFixedBoolProp = DatatypeProperty.create_from_base(
    "TupleFixedBoolProp", ExampleOntology
)


@ExampleOntology.irirefs(
    tuple_var_bools=TupleVarBoolProp, tuple_fixed_bools=TupleFixedBoolProp
)
class TupleCarrier(GraphBaseModel):
    # variable-length homogeneous tuple
    tuple_var_bools: tuple[bool, ...]
    # fixed-length homogeneous tuple (length 3)
    # Note: RDF graphs cannot represent duplicate literal values for the same predicate.
    # Use length-2 here so both boolean values can be represented without duplicates.
    tuple_fixed_bools: tuple[bool, bool]


def test_tuple_fields_push_pull(initialise_sparql_client):
    # Arrange
    sparql_client = initialise_sparql_client
    KnowledgeGraph.clear_object_lookup()

    inst = TupleCarrier(
        tuple_var_bools=(True, False),
        tuple_fixed_bools=(True, False),
        rdfs_label={"tuple carrier"},
    )

    # Act: push to KG
    inst.push_to_kg(sparql_client)

    # Assert: rdf:List exists under each tuple predicate and preserves order
    subj = URIRef(inst.instance_iri)
    pred_var = URIRef(TupleVarBoolProp.predicate_iri)
    pred_fixed = URIRef(TupleFixedBoolProp.predicate_iri)

    heads_var = [o for _, _, o in sparql_client.store.triples((subj, pred_var, None))]
    heads_fixed = [
        o for _, _, o in sparql_client.store.triples((subj, pred_fixed, None))
    ]
    assert len(heads_var) == 1
    assert len(heads_fixed) == 1

    # Traverse rdf:List for variable-length tuple
    vals_var = []
    node = heads_var[0]
    while node and node != RDF.nil:
        first = sparql_client.store.value(node, RDF.first)
        assert first is not None
        vals_var.append(bool(first.toPython()))
        node = sparql_client.store.value(node, RDF.rest)
        if node is None:
            break
    assert tuple(vals_var) == inst.tuple_var_bools

    # Traverse rdf:List for fixed-length tuple
    vals_fixed = []
    node = heads_fixed[0]
    while node and node != RDF.nil:
        first = sparql_client.store.value(node, RDF.first)
        assert first is not None
        vals_fixed.append(bool(first.toPython()))
        node = sparql_client.store.value(node, RDF.rest)
        if node is None:
            break
    assert tuple(vals_fixed) == inst.tuple_fixed_bools

    # Act: clear and pull back
    KnowledgeGraph.clear_object_lookup()
    pulled = TupleCarrier.pull_from_kg(inst.instance_iri, sparql_client)[0]

    # Assert: reconstructed values match exactly in order via rdf:List
    assert isinstance(pulled.tuple_var_bools, tuple)
    assert pulled.tuple_var_bools == inst.tuple_var_bools
    assert isinstance(pulled.tuple_fixed_bools, tuple)
    assert pulled.tuple_fixed_bools == inst.tuple_fixed_bools


def test_tuple_cardinality_in_owl_export():
    # Export ontology TBox - TupleCarrier would look like:
    # <https://example.org/example/TupleCarrier> a owl:Class ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:subClassOf [ a owl:Restriction ;
    #             owl:onClass xsd:boolean ;
    #             owl:onProperty <https://example.org/example/tupleFixedBoolProp> ;
    #             owl:qualifiedCardinality "2"^^xsd:nonNegativeInteger ],
    #         [ a owl:Restriction ;
    #             owl:minQualifiedCardinality "1"^^xsd:nonNegativeInteger ;
    #             owl:onClass xsd:boolean ;
    #             owl:onProperty <https://example.org/example/tupleVarBoolProp> ] .
    # <https://example.org/example/tupleFixedBoolProp> a owl:DatatypeProperty ;
    #     rdfs:domain <https://example.org/example/TupleCarrier> ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:range xsd:boolean .
    # <https://example.org/example/tupleVarBoolProp> a owl:DatatypeProperty ;
    #     rdfs:domain <https://example.org/example/TupleCarrier> ;
    #     rdfs:isDefinedBy <https://example.org/example> ;
    #     rdfs:range xsd:boolean .
    g = ExampleOntology.export_to_graph()

    # Helper to get restriction nodes for a class/property
    def get_restrictions_for(prop_iri: str):
        cls_iri = URIRef(TupleCarrier.rdf_type)
        results = []
        for restr in g.objects(cls_iri, RDFS.subClassOf):
            if (restr, RDF.type, OWL.Restriction) in g:
                on_prop = g.value(restr, OWL.onProperty)
                if on_prop == URIRef(prop_iri):
                    results.append(restr)
        return results

    # Fixed-length tuple should yield exact qualified cardinality = 2
    fixed_restrs = get_restrictions_for(TupleFixedBoolProp.predicate_iri)
    assert fixed_restrs, "No restriction found for fixed-length tuple property"
    found_exact = False
    for r in fixed_restrs:
        exact = g.value(r, OWL.qualifiedCardinality)
        if exact == Literal("2", datatype=XSD.nonNegativeInteger):
            found_exact = True
            break
    assert found_exact, (
        "Expected owl:qualifiedCardinality 2 for fixed-length homogeneous tuple"
    )

    # Variable-length tuple should have minQualifiedCardinality >= 1 and no finite max
    var_restrs = get_restrictions_for(TupleVarBoolProp.predicate_iri)
    assert var_restrs, "No restriction found for variable-length tuple property"

    found_min = False
    found_max = False
    for r in var_restrs:
        min_c = g.value(r, OWL.minQualifiedCardinality)
        max_c = g.value(r, OWL.maxQualifiedCardinality)
        if min_c == Literal("1", datatype=XSD.nonNegativeInteger):
            found_min = True
        if max_c is not None:
            # any finite max would be encoded here; ensure it's absent
            found_max = True
    assert found_min, "Expected owl:minQualifiedCardinality 1 for variable-length tuple"
    assert not found_max, (
        "Did not expect owl:maxQualifiedCardinality for variable-length tuple"
    )


def test_generic_tuple_non_boolean_push_and_pull():
    """
    Validate that tuple[int, int] and tuple[float, float, float] data properties are encoded as rdf:List on push
    and correctly parsed back into Python tuples on pull.
    """

    class TupleTestOntology(BaseOntology):
        base_url = "https://example.org/"
        namespace = "tupletest"

    class IntPair(DatatypeProperty):
        rdfs_isDefinedBy = TupleTestOntology

    class FloatTriple(DatatypeProperty):
        rdfs_isDefinedBy = TupleTestOntology

    @TupleTestOntology.irirefs(int_pair=IntPair, float_triple=FloatTriple)
    class SimpleTupleModel(GraphBaseModel):
        # Optional to allow instantiation before rdf:List post-processing fills values
        int_pair: tuple[int, int] | None = None
        float_triple: tuple[float, float, float] | None = None

    # Clear any prior instances in memory to avoid interference
    KnowledgeGraph.clear_object_lookup()

    # Instantiate and push
    m = SimpleTupleModel(int_pair=(1, 2), float_triple=(1.5, 2.5, 3.5))
    client = RdflibClient()
    _grm, _gadd = m.push_to_kg(client, recursive_depth=0)

    # Verify push produced rdf:List under both predicates preserving order and datatypes
    subj = URIRef(m.instance_iri)
    pred_int = URIRef(IntPair.predicate_iri)
    pred_float = URIRef(FloatTriple.predicate_iri)
    heads_int = [o for _, _, o in client.store.triples((subj, pred_int, None))]
    heads_float = [o for _, _, o in client.store.triples((subj, pred_float, None))]
    assert len(heads_int) == 1 and len(heads_float) == 1

    # Traverse int pair
    vals = []
    node = heads_int[0]
    while node and node != RDF.nil:
        first = client.store.value(node, RDF.first)
        assert first is not None
        vals.append(int(first.toPython()))
        node = client.store.value(node, RDF.rest)
        if node is None:
            break
    assert vals == [1, 2]

    # Traverse float triple
    fvals = []
    node = heads_float[0]
    while node and node != RDF.nil:
        first = client.store.value(node, RDF.first)
        assert first is not None
        fvals.append(float(first.toPython()))
        node = client.store.value(node, RDF.rest)
        if node is None:
            break
    assert fvals == [1.5, 2.5, 3.5]

    # Now build a new graph manually with rdf:List for both predicates and test pull
    g = Graph()
    s2 = URIRef("https://example.org/tupletest/SimpleTupleModel_12345")
    g.add((s2, RDF.type, URIRef(SimpleTupleModel.rdf_type)))

    # Helper to add rdf:List for a predicate with given Python values
    def add_list(g, s, p, py_vals):
        head = BNode()
        g.add((s, p, head))
        nodes = [BNode() for _ in range(len(py_vals) - 1)] + [RDF.nil]
        cur = head
        for i, v in enumerate(py_vals):
            # Use rdflib to cast types; ints -> XSD.integer, floats -> XSD.double
            lit = Literal(v, datatype=XSD.integer if isinstance(v, int) else XSD.double)
            g.add((cur, RDF.first, lit))
            nxt = nodes[i]
            g.add((cur, RDF.rest, nxt))
            cur = nxt

    add_list(g, s2, URIRef(IntPair.predicate_iri), [10, 20])
    add_list(g, s2, URIRef(FloatTriple.predicate_iri), [3.0, 2.0, 1.0])

    client2 = RdflibClient(g)
    pulled = SimpleTupleModel.pull_from_kg(str(s2), client2, recursive_depth=0)
    assert isinstance(pulled, list) and len(pulled) == 1
    m2 = pulled[0]
    assert m2.int_pair == (10, 20)
    assert m2.float_triple == (3.0, 2.0, 1.0)


# --------------------------------------------------------------------------------------
# Optional container field semantics: Optional[List[int]] on repeated pull

OptListIntProp = DatatypeProperty.create_from_base("OptListIntProp", ExampleOntology)


@ExampleOntology.irirefs(maybe_list=OptListIntProp)
class OptListModel(GraphBaseModel):
    maybe_list: Optional[List[int]] = None


def test_optional_list_field_missing_is_none_and_preserved_on_repeated_pull():
    # Arrange: KG with an instance lacking any values for the optional list property
    KnowledgeGraph.clear_object_lookup()
    inst_iri = EXAMPLE_BASE_URL + "OptListModel_inst1"

    g = Graph()
    g.add((URIRef(inst_iri), RDF.type, URIRef(OptListModel.rdf_type)))
    client = RdflibClient(g)

    # First pull: property missing -> field remains None
    pulled = OptListModel.pull_from_kg(inst_iri, client, recursive_depth=0)
    assert isinstance(pulled, list) and len(pulled) == 1
    obj = pulled[0]
    assert obj.maybe_list is None

    # Repeated pulls with KG still missing the property remain None
    for _ in range(3):
        pulled2 = OptListModel.pull_from_kg(inst_iri, client, recursive_depth=0)
        assert len(pulled2) == 1
        assert pulled2[0].maybe_list is None

    # Set a local non-None list value and ensure it is preserved on subsequent pulls
    obj.maybe_list = [1, 2]
    for _ in range(3):
        pulled3 = OptListModel.pull_from_kg(inst_iri, client, recursive_depth=0)
        assert len(pulled3) == 1
        assert pulled3[0].maybe_list == [1, 2]


def test_optional_list_conflict_force_overwrite_semantics():
    # Arrange: KG has values [1, 3]; local will diverge to [1, 2]
    KnowledgeGraph.clear_object_lookup()
    inst_iri = EXAMPLE_BASE_URL + "OptListModel_conflict"

    g = Graph()
    g.add((URIRef(inst_iri), RDF.type, URIRef(OptListModel.rdf_type)))
    pred = URIRef(OptListIntProp.predicate_iri)
    g.add((URIRef(inst_iri), pred, Literal(1, datatype=XSD.integer)))
    g.add((URIRef(inst_iri), pred, Literal(3, datatype=XSD.integer)))

    client = RdflibClient(g)

    # Initial pull to populate cache to {1,3}
    pulled = OptListModel.pull_from_kg(inst_iri, client, recursive_depth=0)
    assert len(pulled) == 1
    obj = pulled[0]
    assert isinstance(obj.maybe_list, list)
    assert set(obj.maybe_list) == {1, 3}

    # Diverge local
    obj.maybe_list = [1, 2]

    # Modify KG so that fetched differs from cached in a way that conflicts with local:
    # cached: {1,3}; local: {1,2}; fetched: {3,4} (removed 1, kept 3, added 4)
    g.remove((URIRef(inst_iri), pred, Literal(1, datatype=XSD.integer)))
    g.add((URIRef(inst_iri), pred, Literal(4, datatype=XSD.integer)))

    # Pull without force overwrite: expect conflict exception with detailed message
    with pytest.raises(Exception) as ei:
        OptListModel.pull_from_kg(
            inst_iri, client, recursive_depth=0, force_overwrite_local=False
        )
    msg = str(ei.value)
    assert "conflicts with local changes" in msg
    # should include predicate IRI for clarity
    assert OptListIntProp.predicate_iri in msg
    # should include both remote and local set representations
    assert "Remote:" in msg and "Local" in msg and "Cached" in msg

    # Pull with force overwrite: expect warning and local overwritten to remote values
    with pytest.warns(UserWarning) as wrec:
        pulled2 = OptListModel.pull_from_kg(
            inst_iri, client, recursive_depth=0, force_overwrite_local=True
        )
    # Verify at least one warning mentions overwrite and the predicate IRI
    assert any(
        ("overwritten by the remote" in str(w.message))
        and (OptListIntProp.predicate_iri in str(w.message))
        for w in wrec
    )
    assert len(pulled2) == 1
    obj2 = pulled2[0]
    assert set(obj2.maybe_list) == {3, 4}


def test_optional_int_remote_changed_local_unchanged_overwrite_no_warning():
    # Scalar Optional[int] cannot enter the set-conflict branch without violating cardinality.
    # We validate the overwrite semantics instead: when local equals cached and remote changed,
    # pull updates local to remote with no warnings, regardless of force_overwrite flag.
    KnowledgeGraph.clear_object_lookup()
    inst_iri = EXAMPLE_BASE_URL + "OptFields_scalar_overwrite"

    g = Graph()
    g.add((URIRef(inst_iri), RDF.type, URIRef(OptFields.rdf_type)))
    pred = URIRef(OptMaybeInt.predicate_iri)
    g.add((URIRef(inst_iri), pred, Literal(1, datatype=XSD.integer)))
    client = RdflibClient(g)

    # Initial pull (cache=1, local=1)
    pulled = OptFields.pull_from_kg(inst_iri, client, recursive_depth=0)
    assert len(pulled) == 1 and pulled[0].maybe_int == 1

    # Remote change to 3, local unchanged (still equals cached)
    g.remove((URIRef(inst_iri), pred, Literal(1, datatype=XSD.integer)))
    g.add((URIRef(inst_iri), pred, Literal(3, datatype=XSD.integer)))

    # Pull without force overwrite → updated to 3, no warnings
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as w1:
        _warnings.simplefilter("always")
        pulled2 = OptFields.pull_from_kg(
            inst_iri, client, recursive_depth=0, force_overwrite_local=False
        )
    assert len(w1) == 0
    assert len(pulled2) == 1 and pulled2[0].maybe_int == 3

    # Change remote again to 5
    g.remove((URIRef(inst_iri), pred, Literal(3, datatype=XSD.integer)))
    g.add((URIRef(inst_iri), pred, Literal(5, datatype=XSD.integer)))

    # Pull with force overwrite True → also updated, still no warnings for scalar overwrite
    with _warnings.catch_warnings(record=True) as w2:
        _warnings.simplefilter("always")
        pulled3 = OptFields.pull_from_kg(
            inst_iri, client, recursive_depth=0, force_overwrite_local=True
        )
    assert len(w2) == 0
    assert len(pulled3) == 1 and pulled3[0].maybe_int == 5


def test_tuple_conflict_force_overwrite_semantics():
    # For tuple-typed fields, conflicts are detected directly (no set semantics).
    # We assert that force_overwrite_local=False raises, and True warns and overwrites.
    KnowledgeGraph.clear_object_lookup()
    inst_iri = EXAMPLE_BASE_URL + "TupleCarrier_conflict"

    # Build KG with tuple_fixed_bools = (True, False) and tuple_var_bools = (False,)
    g = Graph()
    s = URIRef(inst_iri)
    g.add((s, RDF.type, URIRef(TupleCarrier.rdf_type)))

    def add_bool_list(graph: Graph, subj: URIRef, pred_iri: str, seq: list[bool]):
        head = BNode()
        graph.add((subj, URIRef(pred_iri), head))
        cur = head
        for i, v in enumerate(seq):
            graph.add((cur, RDF.first, Literal(bool(v))))
            if i < len(seq) - 1:
                nxt = BNode()
                graph.add((cur, RDF.rest, nxt))
                cur = nxt
            else:
                graph.add((cur, RDF.rest, RDF.nil))

    add_bool_list(g, s, TupleFixedBoolProp.predicate_iri, [True, False])
    add_bool_list(g, s, TupleVarBoolProp.predicate_iri, [False])
    client = RdflibClient(g)

    # Initial pull → cache (True, False)
    pulled = TupleCarrier.pull_from_kg(inst_iri, client, recursive_depth=0)
    assert len(pulled) == 1 and pulled[0].tuple_fixed_bools == (True, False)

    # Change local to (False, False)
    pulled[0].tuple_fixed_bools = (False, False)

    # Change remote to (True, True) to ensure fetched != cached and local != cached
    # First, remove old predicate triples
    # Easiest: rebuild small graph with new list head for that predicate
    # Remove existing predicate triples from g
    pred = URIRef(TupleFixedBoolProp.predicate_iri)
    for _, _, o in list(g.triples((s, pred, None))):
        # remove the whole list chain
        node = o
        visited = set()
        while isinstance(node, BNode) and node not in visited:
            visited.add(node)
            first = g.value(node, RDF.first)
            rest = g.value(node, RDF.rest)
            if first is not None:
                g.remove((node, RDF.first, first))
            if rest is not None:
                g.remove((node, RDF.rest, rest))
            node = rest
        g.remove((s, pred, o))
    # Add new list (True, True)
    add_bool_list(g, s, TupleFixedBoolProp.predicate_iri, [True, True])

    # Pull without force overwrite: expect conflict exception
    with pytest.raises(Exception) as ei:
        TupleCarrier.pull_from_kg(
            inst_iri, client, recursive_depth=0, force_overwrite_local=False
        )
    msg = str(ei.value)
    assert "conflicts with local changes" in msg
    assert TupleFixedBoolProp.predicate_iri in msg

    # Pull with force overwrite: expect warning and overwritten to fetched
    with pytest.warns(UserWarning) as wrec:
        pulled2 = TupleCarrier.pull_from_kg(
            inst_iri, client, recursive_depth=0, force_overwrite_local=True
        )
    assert any(
        ("overwritten by the remote" in str(w.message))
        and (TupleFixedBoolProp.predicate_iri in str(w.message))
        for w in wrec
    )
    assert len(pulled2) == 1 and pulled2[0].tuple_fixed_bools == (True, True)
