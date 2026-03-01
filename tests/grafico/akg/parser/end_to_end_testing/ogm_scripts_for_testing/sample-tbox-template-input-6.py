from __future__ import annotations

from grafico.akg.ogm import BaseOntology, GraphBaseModel, ObjectProperty

# ==========================================================================================
#                                       ONTOLOGIES
# ==========================================================================================


class TestTBox_owl(BaseOntology):
    """
    Date: 09 November 2023
    Extra Metadata/Annotations/Semantics for TestTBox_owl:
        Custom Annotations:
            - annotation: http://www.theworldavatar.com/ontology/testtbox/TestTBox.owl#gitCommitHash
                value(s): c0599beca8df55873a1ab061dee64e52c510c6a0
    """

    base_url = "http://www.theworldavatar.com/ontology/testtbox/"
    namespace = "TestTBox.owl"
    rdfs_comment = {
        "OntoKin is an ontology developed for representing chemical kinetic reaction mechanisms."
    }
    owl_versionInfo = "1"


# ==========================================================================================
#                                OBJECT PROPERTIES
# ==========================================================================================


class has(ObjectProperty):
    rdfs_isDefinedBy = TestTBox_owl
    rdfs_comment_clz = {
        "Comment for C has Z",
        "Comment for A has X",
        "Comment for B has Y",
    }
    rdfs_label_clz = {"has"}


# ==========================================================================================
#                                  CLASSES AND INSTANCES
# ==========================================================================================


class X(GraphBaseModel):
    rdfs_isDefinedBy = TestTBox_owl
    rdfs_label_clz = {"X"}
    rdfs_comment_clz = {"Comment for X"}


@TestTBox_owl.irirefs(has=has)
class A(GraphBaseModel):
    rdfs_label_clz = {"A"}
    rdfs_comment_clz = {"Comment for A"}
    has: list[X] = []


class Y(X):
    rdfs_isDefinedBy = TestTBox_owl
    rdfs_label_clz = {"Y"}
    rdfs_comment_clz = {"Comment for Y"}


class B(A):
    """
    Extra Metadata/Annotations/Semantics for B:
        Unsupported OWL Restrictions (documented for reference):
            Property 'has':
                - owl:someValuesFrom: Y
    """

    rdfs_label_clz = {"B"}
    rdfs_comment_clz = {"Comment for B"}


class Z(Y):
    rdfs_isDefinedBy = TestTBox_owl
    rdfs_label_clz = {"Z"}
    rdfs_comment_clz = {"Comment for Z"}


@TestTBox_owl.irirefs(has=has)
class C(B):
    rdfs_label_clz = {"C"}
    rdfs_comment_clz = {"Comment for C"}
    has: list[Z] = []
