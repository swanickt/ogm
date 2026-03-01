from __future__ import annotations

from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    ObjectProperty,
    TransitiveProperty,
)


class ontoresearchgroup(BaseOntology):
    base_url = "https://www.theworldavatar.com/kg/"
    namespace = "ontoresearchgroup"
    rdfs_comment = {
        "An ontology to represent a research group specializing in chemistry, materials science, AI/ML, and the automation of scientific workflows."
    }
    owl_versionInfo = "1.0.0"


class worksIn(ObjectProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class focusesOn(ObjectProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class hasMember(ObjectProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class relatedTo(TransitiveProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class groupName(DatatypeProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class fieldName(DatatypeProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class establishedYear(DatatypeProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class position(DatatypeProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class name(DatatypeProperty):
    rdfs_isDefinedBy = ontoresearchgroup


class email(DatatypeProperty):
    rdfs_isDefinedBy = ontoresearchgroup


@ontoresearchgroup.irirefs(
    groupName=groupName,
    establishedYear=establishedYear,
    focusesOn=focusesOn,
    hasMember=hasMember,
)
class ResearchGroup(GraphBaseModel):
    rdfs_comment_clz = {
        "A group of researchers working together in a specialized field."
    }
    groupName: list[str] = []
    establishedYear: list[int] = []
    focusesOn: list[ResearchField] = []
    hasMember: list[Researcher] = []


@ontoresearchgroup.irirefs(
    position=position,
    name=name,
    email=email,
    worksIn=worksIn,
)
class Researcher(GraphBaseModel):
    rdfs_comment_clz = {"An individual who conducts research within the group."}
    position: list[str] = []
    name: list[str] = []
    email: list[str] = []
    worksIn: list[ResearchGroup] = []


@ontoresearchgroup.irirefs(
    fieldName=fieldName,
    relatedTo=relatedTo,
)
class ResearchField(GraphBaseModel):
    rdfs_comment_clz = {"A specific area of study or research."}
    fieldName: list[str] = []
    relatedTo: list[ResearchField] = []


class Chemistry(ResearchField):
    rdfs_comment_clz = {"The field of chemistry within the research group."}


class Automation(ResearchField):
    rdfs_comment_clz = {"The field focused on the automation of scientific workflows."}


class ArtificialIntelligence(ResearchField):
    rdfs_comment_clz = {
        "The field of artificial intelligence within the research group."
    }


class MaterialsScience(ResearchField):
    rdfs_comment_clz = {"The field of materials science within the research group."}


class MachineLearning(ArtificialIntelligence):
    rdfs_comment_clz = {
        "A subfield of artificial intelligence focused on machine learning."
    }
