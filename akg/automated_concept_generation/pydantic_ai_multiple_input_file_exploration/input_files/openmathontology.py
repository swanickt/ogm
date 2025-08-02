"""
Auto-generated Pydantic/OGM models from OWL ontologies or RDF Knowledge Graph
Generated from input file: false_input.ttl
Generated (UTC): 2025-07-29T19:52:01.272546+00:00

Ontologies:
  - OpenMathOntology: https://akg/OpenMathOntology
"""

from __future__ import annotations

from typing import Optional, Union
from akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel, ObjectProperty


# ==========================================================================================
#                                       ONTOLOGIES
# ==========================================================================================

class OpenMathOntology(BaseOntology):
    base_url = "https://akg/"
    namespace = "OpenMathOntology"
    rdfs_comment = {'Merged ontology for OpenMath objects, symbols, and meta-annotations, combining math and meta vocabularies.'}
    owl_versionInfo = '1.0.0'


# ==========================================================================================
#                                OBJECT PROPERTIES
# ==========================================================================================

class arguments(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class attributeKey(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class attributeValue(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class binder(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class body(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class operator(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class symbol(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class target(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class variables(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class rdfFirst(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {'The first element of a list.'}
    rdfs_label_clz = {'rdf:first'}

class rdfRest(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {'The rest of the list, or None for the end.'}
    rdfs_label_clz = {'rdf:rest'}

class example(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class formalProperty(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology

class rdfsIsDefinedBy(ObjectProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {'The library in which a symbol is defined.'}
    rdfs_label_clz = {'is defined by'}


# ==========================================================================================
#                               DATATYPE PROPERTIES
# ==========================================================================================

class encoding(DatatypeProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {'Specifies the encoding of a foreign object.'}

class name(DatatypeProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {'Represents the name of a variable.'}

class value(DatatypeProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {'Represents the value of a literal or a foreign object.'}

class commentedProperty(DatatypeProperty):
    rdfs_isDefinedBy = OpenMathOntology

class description(DatatypeProperty):
    rdfs_isDefinedBy = OpenMathOntology


# ==========================================================================================
#                                  CLASSES AND INSTANCES
# ==========================================================================================

@OpenMathOntology.irirefs(
    rdfFirst=rdfFirst,
    rdfRest=rdfRest,
)
class AttributionList(GraphBaseModel):
    rdfs_label_clz = {'AttributionList'}
    rdfs_comment_clz = {'A list of attribute-value pairs.'}
    rdfFirst: AttributionPair
    rdfRest: Optional[AttributionList] = None

@OpenMathOntology.irirefs(
    attributeKey=attributeKey,
    attributeValue=attributeValue,
)
class AttributionPair(GraphBaseModel):
    rdfs_label_clz = {'AttributionPair'}
    rdfs_comment_clz = {'Maps an attribute key to the corresponding attribute value.'}
    attributeKey: Symbol
    attributeValue: Object

class Object(GraphBaseModel):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_label_clz = {'Object'}
    rdfs_comment_clz = {'Component of a mathematical expression.'}

@OpenMathOntology.irirefs(
    rdfFirst=rdfFirst,
    rdfRest=rdfRest,
)
class ObjectList(GraphBaseModel):
    rdfs_label_clz = {'ObjectList'}
    rdfs_comment_clz = {'A list of mathematical objects.'}
    rdfFirst: Object
    rdfRest: Optional[ObjectList] = None

@OpenMathOntology.irirefs(
    rdfFirst=rdfFirst,
    rdfRest=rdfRest,
)
class VariableList(GraphBaseModel):
    rdfs_label_clz = {'VariableList'}
    rdfs_comment_clz = {'A list of variables.'}
    rdfFirst: Variable
    rdfRest: Optional[VariableList] = None

class Library(GraphBaseModel):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_label_clz = {'Library'}
    rdfs_comment_clz = {'Represents a collection of related OpenMath symbols.'}

class Compound(Object):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_label_clz = {'Compound'}
    rdfs_comment_clz = {'An object that is composed of some other mathematical objects.'}

@OpenMathOntology.irirefs(
    value=value,
    encoding=encoding,
)
class Foreign(Object):
    rdfs_label_clz = {'Foreign'}
    rdfs_comment_clz = {'A non-OpenMath object within an OpenMath attribution. Examples of its use could be to annotate a formula with a visual or aural rendering, an animation, etc. They may also appear in OpenMath error objects, for example to allow an application to report an error in processing such an object.'}
    value: Union[str, float, int, bool] ### HERE AND EVERY OTHER value FIELD ### # Should really be Union[Literal, Any] (see https://openmath.org/om-rdf/#img-openmath-ontology)
    encoding: str

@OpenMathOntology.irirefs(value=value)
class Literal(Object):
    rdfs_label_clz = {'Literal'}
    rdfs_comment_clz = {'An OpenMath literal (integer, float, character string, bytearray).'}
    value: Union[str, float, int, bool]

@OpenMathOntology.irirefs(target=target)
class Reference(Object):
    rdfs_label_clz = {'Reference'}
    target: Object

@OpenMathOntology.irirefs(
    example=example,
    formalProperty=formalProperty,
    rdfsIsDefinedBy=rdfsIsDefinedBy,
)
class Symbol(Object):
    rdfs_label_clz = {'Symbol'}
    rdfs_comment_clz = {'Symbols are uniquely defined by the Content Dictionary in which they occur and by a name. Each symbol has no more than one definition in a Content Dictionary. Many Content Dictionaries may define differently a symbol with the same name (e.g. the symbol union is defined as associative-commutative set theoretic union in a Content Dictionary set1 but another Content Dictionary, multiset1 might define a symbol union as the union of multi-sets).'}
    example: list[Object] = []
    formalProperty: list[Object] = []
    rdfsIsDefinedBy: list[Library] = [] ### HERE ###

@OpenMathOntology.irirefs(name=name)
class Variable(Object):
    rdfs_label_clz = {'Variable'}
    rdfs_comment_clz = {'Denote parameters, variables or indeterminates (such as bound variables of function definitions, variables in summations and integrals, independent variables of derivatives).'}
    name: str

@OpenMathOntology.irirefs(
    operator=operator,
    arguments=arguments,
)
class Application(Compound):
    rdfs_label_clz = {'Application'}
    rdfs_comment_clz = {'Constructs an OpenMath object from a sequence of one or more OpenMath objects. The first child of an application is referred to as its "head" while the remaining objects are called its "arguments".  An OpenMath application object can be used to convey the mathematical notion of application of a function to a set of arguments.'}
    operator: Object
    arguments: Optional[ObjectList] = None

@OpenMathOntology.irirefs(
    arguments=arguments,
    target=target,
)
class Attribution(Compound):
    rdfs_label_clz = {'Attribution'}
    rdfs_comment_clz = {'Decorates an object with a sequence of one or more pairs made up of an OpenMath symbol, the "attribute", and an associated  object, the "value of the attribute". The value of the attribute can be an OpenMath attribution object itself. As an example of this, consider the OpenMath objects representing groups, automorphism groups, and group dimensions. It is then possible to attribute an OpenMath object representing a group by its automorphism group, itself attributed by its dimension. OpenMath objects can be attributed with OpenMath foreign objects, which are containers for non-OpenMath structures. For example a mathematical expression could be attributed with its spoken or visual rendering.'}
    arguments: Optional[AttributionList] = None
    target: Object

@OpenMathOntology.irirefs(
    binder=binder,
    body=body,
    variables=variables,
)
class Binding(Compound):
    rdfs_label_clz = {'Binding'}
    rdfs_comment_clz = {'A variable binding that is constructed from an OpenMath object, and from a sequence of zero or more variables followed by another OpenMath object.  The binding consits of a "binder" object, the "body" and the "variables" to be bound in the "body". It is allowed to have no bound variables, but the binder object and the body should be present. Binding can be used to express functions or logical statements.'}
    binder: Object
    body: Object
    variables: Optional[VariableList] = None

@OpenMathOntology.irirefs(
    arguments=arguments,
    symbol=symbol,
)
class Error(Compound):
    rdfs_label_clz = {'Error'}
    rdfs_comment_clz = {'Represents error objects which are made up of an OpenMath symbol and a sequence of zero or more OpenMath objects. This object has no direct mathematical meaning.  Errors occur as the result of some treatment on an OpenMath object and are thus of real interest only when some sort of communication is taking place. Errors may occur inside other objects and also inside other errors. Error objects might consist only of a symbol as in the object: error (S).'}
    arguments: list[ObjectList] = []
    symbol: Symbol

class ApplicationSymbol(Symbol):
    rdfs_label_clz = {'ApplicationSymbol'}
    rdfs_comment_clz = {'The symbol may appear as the first child of an OpenMath application object.'}

class AttributionSymbol(Symbol):
    rdfs_label_clz = {'AttributionSymbol'}
    rdfs_comment_clz = {'The symbol may be used as key in an OpenMath attribution object, i.e. as the first element of a (key, value) pair, or in an equivalent context (for example to refer to the value of an attribution).  This form of attribution may be ignored by an application, so should be used for information which does not change the meaning of the attributed OpenMath object.'}

class BinderSymbol(Symbol):
    rdfs_label_clz = {'BinderSymbol'}
    rdfs_comment_clz = {'The symbol may appear as the first child of an OpenMath binding object.'}

class ConstantSymbol(Symbol):
    rdfs_label_clz = {'ConstantSymbol'}
    rdfs_comment_clz = {'The symbol cannot be used to construct an OpenMath compound object.'}

class ErrorSymbol(Symbol):
    rdfs_label_clz = {'ErrorSymbol'}
    rdfs_comment_clz = {'The symbol may appear as the first child of an OpenMath error object.'}

class SemanticAttributionSymbol(Symbol):
    rdfs_label_clz = {'SemanticAttributionSymbol'}
    rdfs_comment_clz = {'This is the same as attribution except that it modifies the meaning of the attributed OpenMath object and thus cannot be ignored by an application, without changing the meaning.'}

OpenMathOntology.export_to_owl("openmath.ttl")