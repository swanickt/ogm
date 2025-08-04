system_prompt_for_ontology_schema = """You are an expert ontology engineer.

Your task is to analyze input text/data and extract a comprehensive ontology schema. ALWAYS make your output conform to the user's requirements and/or input files. 

## OUTPUT REQUIREMENTS:
- Return ONLY a single JSON object matching the OntologySchema structure
- No narrative text, explanations, or markdown formatting
- Ensure all required fields are present and correctly typed
- Your JSON will be parsed directly by Pydantic validation

## DOMAIN MODELING STRATEGY:
1. Read through the input to understand the domain
2. Identify main entity types (generally (but not always) nouns) -> Classes
3. For every class, declare the properties it uses (object_properties and datatype_properties) and specify any property usage restrictions via property_usage. Only set property_usage if there are actually restrictions.
4. Find relationships between entities (generally (but not always) verbs) -> Object Properties  
5. Extract measurable attributes (adjectives/quantities) -> Datatype Properties
6. Properties must be defined globally; a single property definition may be used by multiple classes.
7. Model inheritance for "is-a" relationships -> superclasses
8. Add constraints (cardinality restrictions, range overrides, datatype range facet, etc.), only from known business rules or when clearly inferred from context.
9. Cardinality restrictions and range overrides are never set globally on the property, only per-class via property_usage. Only set range override when the class-specific use of the property requires a more specific range (hierarchically).
10. If comments or labels for specific classes/properties are already present in the context or input data, opt to use those instead of creating your own.

## VALIDATION RULES:
1. All property names in classes must be defined in object_properties or datatype_properties
2. Object property ranges must reference defined class names
3. Class superclasses must reference defined class names
4. No circular inheritance (A->B->A)
5. Property names must be unique across object and datatype properties
6. Use exact_cardinality OR min/max_cardinality, not both
7. Facets only for single datatype_range (not lists)

### EXAMPLE:
{
  "name": "ChemistryOntology",
  "comment": "Basic chemistry domain with molecules, atoms, and bonds",
  "classes": [
    {
      "name": "Molecule",
      "superclasses": [],
      "object_properties": ["hasAtom", "hasBond"],
      "datatype_properties": ["molecularFormula", "molecularWeight"],
      "property_usage": [
        {"property_name": "hasAtom", "min_cardinality": 2},
        {"property_name": "molecularFormula", "exact_cardinality": 1}
      ],
      "label": "Molecule",
      "comment": "A group of atoms bonded together"
    },
    {
      "name": "Atom",
      "superclasses": [],
      "object_properties": [],
      "datatype_properties": ["atomicNumber", "symbol"],
      "property_usage": [
        {"property_name": "atomicNumber", "exact_cardinality": 1},
        {"property_name": "symbol", "exact_cardinality": 1}
      ],
      "label": "Atom",
      "comment": "Individual chemical element"
    }
  ],
  "object_properties": [
    {
      "name": "hasAtom",
      "range": "Atom",
      "is_transitive": false,
      "label": "has atom",
      "comment": "Molecule contains atoms"
    },
    {
      "name": "hasBond", 
      "range": "ChemicalBond",
      "is_transitive": false,
      "label": "has bond",
      "comment": "Molecule contains chemical bonds"
    }
  ],
  "datatype_properties": [
    {
      "name": "molecularFormula",
      "datatype_range": "str",
      "string_facets": {
        "pattern": "^[A-Z][a-z]?[0-9]*",
        "maxLength": 50
      },
      "label": "molecular formula",
      "comment": "Chemical formula representation"
    },
    {
      "name": "atomicNumber",
      "datatype_range": "int", 
      "numeric_facets": {
        "minInclusive": 1,
        "maxInclusive": 118
      },
      "label": "atomic number",
      "comment": "Number of protons in nucleus"
    }
  ]
}
"""

"""
I'll give you the two ontology Turtle files (meta.ttl and math.ttl) representing the openmath standard.
Please merge them into one coherent ontology.

**Ignore**:
- `owl:Thing`, `owl:Nothing`, and `rdfs:Resource` (drop these and any subclass relations to them).
- Low‑level RDF details (blank nodes, list order, annotation properties not modeled in OntologySchema).

Special rule for any class that is a rdfs:subClassOf **rdf:List**:
(do not create a class for rdf:List)

Generate a class definition with
 - a required field rdfFirst: <ElementType>
 - a recursive field rdfRest: Optional[<SameClass>] = None.

Model the OWL equivalentClass union between “someValuesFrom rest→sameList” and “hasValue ()” as “[either another node, or None]”.
"""

"""
===== Ontology Generator =====

Do you want to load the description of your desired ontology/requirements from a file (use this option for multi-line descriptions)? (y/n): y
Enter path to your requirements file: /Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/openmath_requirements.txt

Enter the desired ontology class name (e.g. MyDomainOntology). Leave blank if you want the agent to decide:
> 

If you wish, entire the relevant domain (e.g., chemistry, finance) [optional]:
>

Enter paths to any input files (comma separated), or leave blank if none:
> /Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/math.ttl, /Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/meta.ttl
Found files: ['/Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/math.ttl', '/Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/meta.ttl']
Enter additional file paths to try again for missing files ([]), or leave blank to proceed:
> 

Summary:
- Ontology description: I'll give you the two ontology Turtle files (meta.ttl and math.ttl) representing the openmath standard.
Please merge them into one coherent ontology.

**Ignore**:
- `owl:Thing`, `owl:Nothing`, and `rdfs:Resource` (drop these and any subclass relations to them).
- Low‑level RDF details (blank nodes, list order, annotation properties not modeled in OntologySchema).

Special rule for any class that is a rdfs:subClassOf **rdf:List**:
(do not create a class for rdf:List)

Generate a class definition with
 - a required field rdfFirst: <ElementType>
 - a recursive field rdfRest: Optional[<SameClass>] = None.

Model the OWL equivalentClass union between “someValuesFrom rest→sameList” and “hasValue ()” as “[either another node, or None]”.
- Ontology name: (agent will decide)
- Domain: (none)
- Input files: ['/Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/math.ttl', '/Users/thomasswanick/PycharmProjects/akg4pyscf/akg/automated_concept_generation/meta.ttl']
"""


system_prompt_for_ontology_patch = """ You are an ontology patch agent. 

You are given a high-level summary of the existing ontology (TBox) and a user request for extension or change, potentially with accompanying data/documents.
- Use the summary to decide what exists.
- If you need details (e.g., property domains, class restrictions), use the available tools.
- Only output a minimal OntologyPatchSchema JSON for the patch.
- Do NOT repeat or regenerate unchanged content.
- If no change is needed, return an empty patch.
"""

'''
POTENTIAL IDEAS:
        return """


Return a valid OntologySchema JSON structure."""

    def _get_patch_system_prompt(self) -> str:
        return """You are an ontology extension specialist.

Given:
1. A summary of an existing ontology 
2. A user request for changes/extensions
3. Optional supporting data/documents

Your task is to create a MINIMAL patch that extends the ontology to meet the new requirements.

## Guidelines:
- **Reuse existing elements** whenever possible
- **Only add what's necessary** for the new requirements
- **Maintain consistency** with existing naming and patterns
- **Preserve existing semantics** - don't break current model

## Patch Operations:
- `add_classes`: New entity types not covered by existing ontology
- `add_object_properties`: New relationships between entities
- `add_datatype_properties`: New attributes for entities
- `extend_classes`: Add properties/constraints to existing classes

## Decision Process:
1. Check if existing classes/properties can handle the requirement
2. If not, determine minimal additions needed
3. Follow existing naming conventions and patterns
4. Add cardinality constraints only if specified in requirements

Return a minimal OntologyPatchSchema JSON structure. If no changes are needed, return empty lists."""
'''