import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import DocumentMediaType

from akg.automated_concept_generation.llm_prompts import system_prompt
from akg.automated_concept_generation.ontology_schema import OntologySchema
from akg.automated_concept_generation.ontology_schema_to_parser_metamodels import ontology_schema_to_metamodel
from akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from akg.parser.metamodel_post_processor import post_process_metamodel

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
gpt_model = os.getenv("GPT_MODEL", "gpt-4o")  # default to gpt-4o if not set


pdf_path = Path('student_friendly_molecular_integrals_h5.pdf')
ttl1 = Path("math.ttl").read_text(encoding="utf-8")
ttl2 = Path("meta.ttl").read_text(encoding="utf-8")
# inputs = BinaryContent(data=pdf_path.read_bytes(), media_type='application/pdf')


agent = Agent(
    model='openai:gpt-4.1',
    output_type=OntologySchema,
    retries=2,
    system_prompt=system_prompt,
    model_settings={
        'temperature': 0.0
    }
)

if __name__ == '__main__':

    result = agent.run_sync(
        [
            f"""
            You are given two ontology Turtle files (meta.ttl and math.ttl) representing the openmath standard.
            **Goal:** Merge them into one coherent ontology, then output *only* a JSON object that matches the OntologySchema.
            
             
            **Ignore**:
            - `owl:Thing`, `owl:Nothing`, and `rdfs:Resource` (drop these and any subclass relations to them).  
            - Low‑level RDF details (blank nodes, list order, annotation properties not modeled in OntologySchema).
            
            Special rule for any class that is a rdfs:subClassOf **rdf:List**:
            (do not create a class for rdf:List)
            
            Generate a class definition with
             - a required field rdfFirst: <ElementType>
             - a recursive field rdfRest: Optional[<SameClass>] = None.
            
            Model the OWL equivalentClass union between “someValuesFrom rest→sameList” and “hasValue ()” as “[either another node, or None]”.
            
            File 1:
            ```ttl
            {ttl1}
            ```
            
            File 2:
            ```ttl
            {ttl2}
            ```
            """
        ]
    ).output

    # For hartreefockalgorithmontolgoy
    # result = agent.run_sync(
    #     [
    #         "Read the PDF file and use your internal knowledge. Extract key domain classes, properties, and relationships relating to implementing all aspects of the Hartree-Fock algorithm. Output as OntologySchema JSON.",
    #         BinaryContent(data=pdf_path.read_bytes(), media_type='application/pdf')
    #     ]
    # ).output

    print(isinstance(result, OntologySchema))
    print(json.dumps(result.model_dump(), indent=3))
    metamodel = ontology_schema_to_metamodel(result)
    ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(metamodel)
    dump_to_py(metamodel, ordered_ontology_data, sorted_instances_and_classes, "false_input.ttl", f"{result.name.lower()}.py")


"""
==================================================================================================================
Approach 1 - LLM reads detailed metamodel schema but instantiates new changes/extensions in leaner OntologySchema.
==================================================================================================================

Existing OGM Python script
          ↓ (export to owl)
OWL/Turtle file (.ttl)
          ↓ (akg.parser)
Metamodels (detailed akg.parser version for .ttl parsing)
          │
          ├─────→ Serialize to JSON for the LLM to view
          │       (this is "read-only", probably passed in as PydanticAI dependency)
          │
          └─────→ Provide this Metamodel view to the LLM for context
                    │
                    ├─ LLM generates ONLY lean OntologySchema (changes/extensions)
                    │
                    └─→ OntologySchema (validated, structured)
                               ↓ (ontology schema to metamodel converter to update existing metamodel)
                    Updated Metamodel
                               ↓ (existing codegen pipeline)
                    Updated Python OGM Script 
                    (maybe only output a script with the new classes/properties which imports the original .py)

# Could provide some sort of other schema for recommended deletions.
# Probably easier to start without allowing deletions, only extension. 

LLMs are much less likely to hallucinate the unchanged parts (a frequent problem with full regeneration).
Want the LLM to do more advanced tasks (rename a property, move a class, delete something)? You can extend the OntologySchema or create a simple “patch schema” to support richer diffs (e.g., add, remove, modify).

This sets you up for interactive or multi-user ontology engineering in the future.
==================================================================================================================
Approach 2 - Create a metamodel -> OntologySchema converter
- If we were to do this, would need to extend OntologySchema to allow support more complex datatype facets.
- We could then go exisiting ogm script -> ttl -> metamodel -> OntologySchema
- Once created, we simply allow the LLM to iterate and change the OntologySchema object representing the existing OGM TBox
(extension, deletion, addition) based on the prompt specifications.
Ask the LLM explicitly to modify the JSON:
    - Add new classes/properties
    - Adjust existing cardinalities
    - Rename/refactor relationships
- We can then reparse OntologySchema -> metamodel -> akg.parser -> new ogm script

==================================================================================================================
- For both approaches, it might make sense for the LLM to produce a "Report" of sorts outlining its changes.
  The user can approve these changes or re-prompt the LLM with requirements/iterations.

- For both approaches, we need to define clear editing rules on how extensions and changes merge with existing ontology entities to avoid accidental overwrites.

- For both of these approaches, we can also make it so that the LLM calls certain entities from the initial OGM scripts
generated schema as needed, through a tool (e.g. it only has an interface to each class/property name and its corresponding
rdfs comments). When it needs to inspect an entity in full based on the context of its modification prompt/the input data,
it has a tool to do so.

- At scale, would need to implement some kind of RAG backend for either approach.

==================================================================================================================
Approach 3 - Interactive or Patch-Based Editing
Define a “diff” or “patch” schema—e.g., OntologySchemaPatch—which can specify only additions/changes.

LLM receives both the current ontology schema and instructions on what to change.


LLM outputs a patch (add class, modify property, change cardinality, etc.).

Your code applies the patch, validates, and regenerates.

sample:

class OntologySchemaPatch(BaseModel):
    add_classes: List[ClassDefinition] = []
    add_object_properties: List[ObjectPropertyDefinition] = []
    add_datatype_properties: List[DatatypePropertyDefinition] = []
    modify_classes: List[ClassDefinition] = []
    delete_classes: List[str] = []
    # ...etc.

==================================================================================================================
CLAUDE IDEAS:

class OntologyUpdate(BaseModel):
    '''Represents changes to an ontology.'''
    add_classes: List[ClassDefinition] = []
    modify_classes: List[ClassDefinition] = []
    remove_classes: List[str] = []  # Just names
    
    add_properties: List[Union[ObjectPropertyDefinition, DatatypePropertyDefinition]] = []
    modify_properties: List[Union[ObjectPropertyDefinition, DatatypePropertyDefinition]] = []
    remove_properties: List[str] = []

def apply_updates_to_ogm(ogm_file: str, updates: OntologyUpdate) -> str:
    '''Apply incremental updates to OGM file.'''
    # Parse AST
    tree = ast.parse(open(ogm_file).read())
    
    # Apply transformations
    transformer = OGMTransformer(updates)
    new_tree = transformer.visit(tree)
    
    # Generate code
    return ast.unparse(new_tree)

could it make sense to show the llm a metamodel schema of the existing script but only have it instnatiate any changes/extensions in ontologyschema?

Edit
That's a brilliant idea! This approach would give the LLM full context while keeping its output focused and simple. Here's how this could work:

The Hybrid Approach
python
# llm_modification_pipeline.py
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class ModificationRequest(BaseModel):
    '''What the LLM returns - only the changes.'''
    add_classes: List[ClassDefinition] = Field(default_factory=list)
    modify_classes: List[ClassDefinition] = Field(default_factory=list)
    remove_classes: List[str] = Field(default_factory=list)
    
    add_object_properties: List[ObjectPropertyDefinition] = Field(default_factory=list)
    add_datatype_properties: List[DatatypePropertyDefinition] = Field(default_factory=list)
    modify_properties: List[Union[ObjectPropertyDefinition, DatatypePropertyDefinition]] = Field(default_factory=list)
    remove_properties: List[str] = Field(default_factory=list)

class MetamodelSummary(BaseModel):
    '''Simplified view of existing Metamodel for LLM context.'''
    ontology_name: str
    ontology_iri: str
    
    classes: List[Dict[str, Any]] = Field(
        description="Existing classes with their properties and restrictions"
    )
    object_properties: List[Dict[str, Any]] = Field(
        description="Existing object properties"
    )
    datatype_properties: List[Dict[str, Any]] = Field(
        description="Existing datatype properties"
    )
    
    # Summary statistics to help LLM understand the ontology
    total_classes: int
    total_properties: int
    inheritance_depth: int
Implementation
python
def create_metamodel_summary(metamodel: Metamodel) -> MetamodelSummary:
    '''Create a concise, LLM-friendly summary of the existing metamodel.'''
    
    # Pick the primary ontology
    primary_ont = list(metamodel.ontologies.values())[0]
    
    # Summarize classes
    class_summaries = []
    for cls in metamodel.classes.values():
        summary = {
            "name": cls.name,
            "superclasses": cls.superclasses,
            "properties": cls.properties,
            "restrictions": [
                {
                    "property": r.on_property,
                    "min": r.min_cardinality,
                    "max": r.max_cardinality,
                    "exact": r.exact_cardinality
                }
                for r in cls.restrictions
            ],
            "comment": cls.comments[0] if cls.comments else None
        }
        class_summaries.append(summary)
    
    # Summarize properties
    obj_props = []
    dt_props = []
    
    for prop in metamodel.properties.values():
        summary = {
            "name": prop.name,
            "domains": prop.domains,
            "ranges": [r.name for r in prop.ranges],
            "is_functional": prop.is_functional,
            "is_transitive": prop.is_transitive,
            "comment": prop.comments[0] if prop.comments else None
        }
        
        if prop.is_object_property:
            obj_props.append(summary)
        else:
            dt_props.append(summary)
    
    # Calculate depth
    max_depth = calculate_max_inheritance_depth(metamodel)
    
    return MetamodelSummary(
        ontology_name=primary_ont.python_name,
        ontology_iri=primary_ont.namespace_iri,
        classes=class_summaries,
        object_properties=obj_props,
        datatype_properties=dt_props,
        total_classes=len(metamodel.classes),
        total_properties=len(metamodel.properties),
        inheritance_depth=max_depth
    )

def apply_modifications(metamodel: Metamodel, mods: ModificationRequest) -> Metamodel:
    '''Apply the modifications to create a new metamodel.'''
    import copy
    
    # Deep copy to avoid mutating original
    new_metamodel = copy.deepcopy(metamodel)
    primary_ont_iri = list(new_metamodel.ontologies.keys())[0]
    
    # Remove items
    for class_name in mods.remove_classes:
        if class_name in new_metamodel.classes:
            del new_metamodel.classes[class_name]
    
    for prop_name in mods.remove_properties:
        if prop_name in new_metamodel.properties:
            del new_metamodel.properties[prop_name]
    
    # Add new classes
    for cls_def in mods.add_classes:
        class_info = ClassInfo(
            name=cls_def.name,
            iri=f"{primary_ont_iri}/{cls_def.name}",
            superclasses=cls_def.superclasses,
            labels=[cls_def.label] if cls_def.label else [],
            comments=[cls_def.comment] if cls_def.comment else [],
            is_defined_by=primary_ont_iri,
            properties=cls_def.object_properties + cls_def.datatype_properties,
            restrictions=[]  # Convert from property_usage
        )
        
        # Add restrictions from property_usage
        for usage in cls_def.property_usage:
            if any([usage.min_cardinality, usage.max_cardinality, usage.exact_cardinality]):
                class_info.restrictions.append(
                    RestrictionNode(
                        on_property=usage.property_name,
                        min_cardinality=usage.min_cardinality,
                        max_cardinality=usage.max_cardinality,
                        exact_cardinality=usage.exact_cardinality
                    )
                )
        
        new_metamodel.classes[cls_def.name] = class_info
    
    # Modify existing classes
    for cls_def in mods.modify_classes:
        if cls_def.name in new_metamodel.classes:
            # Update the existing class
            existing = new_metamodel.classes[cls_def.name]
            existing.superclasses = cls_def.superclasses
            existing.properties = cls_def.object_properties + cls_def.datatype_properties
            # Rebuild restrictions...
    
    # Add properties (similar pattern)
    # ...
    
    return new_metamodel
Enhanced LLM Prompt
python
def create_modification_prompt(
    summary: MetamodelSummary,
    request: str,
    examples: Optional[List[Dict]] = None
) -> str:
    return f'''ou are modifying an existing ontology. Here's the current state:

## Current Ontology: {summary.ontology_name}

### Statistics:
- Total Classes: {summary.total_classes}
- Total Properties: {summary.total_properties}  
- Maximum Inheritance Depth: {summary.inheritance_depth}

### Existing Classes:
{json.dumps(summary.classes, indent=2)}

### Existing Object Properties:
{json.dumps(summary.object_properties, indent=2)}

### Existing Datatype Properties:
{json.dumps(summary.datatype_properties, indent=2)}

## Modification Request:
{request}

## Instructions:
1. Analyze the existing ontology structure
2. Identify what needs to be added, modified, or removed
3. Return ONLY the changes in the ModificationRequest format
4. Ensure new classes/properties follow the existing naming conventions
5. Maintain consistency with existing patterns

## Output Format:
Return a JSON object with these fields (include only non-empty sections):
- add_classes: List of new ClassDefinition objects
- modify_classes: List of ClassDefinition objects to update (include ALL fields)
- remove_classes: List of class names to remove
- add_object_properties: List of new ObjectPropertyDefinition objects
- add_datatype_properties: List of new DatatypePropertyDefinition objects
- remove_properties: List of property names to remove

Example:
{json.dumps(example_modification, indent=2)}
'''
Complete Pipeline
python
class IncrementalOGMModifier:
    def __init__(self, ogm_file: str):
        self.ogm_file = Path(ogm_file)
        
    def modify(self, request: str) -> str:
        # 1. Parse current OGM to metamodel
        graph = load_ontology_graph(self.ogm_file)
        current_metamodel = extract_complete_ontology(graph)
        
        # 2. Create summary for LLM
        summary = create_metamodel_summary(current_metamodel)
        
        # 3. Get modifications from LLM
        prompt = create_modification_prompt(summary, request)
        llm_response = call_llm(prompt)
        modifications = ModificationRequest.model_validate_json(llm_response)
        
        # 4. Apply modifications
        new_metamodel = apply_modifications(current_metamodel, modifications)
        
        # 5. Post-process and generate
        ordered_data, sorted_entities = post_process_metamodel(new_metamodel)
        
        # 6. Generate new OGM file
        output_file = self.ogm_file.with_suffix('.modified.py')
        dump_to_py(
            new_metamodel, 
            ordered_data, 
            sorted_entities,
            str(self.ogm_file), 
            str(output_file)
        )
        
        return str(output_file)
Advantages of This Approach
Minimal LLM Output: Only specify changes, not the entire ontology
Full Context: LLM sees the complete current state
Validation: Changes are validated against existing structure
Preserve Complexity: Existing complex restrictions/metadata remain intact
Clear Intent: Explicitly distinguishes additions, modifications, and removals
Advanced Features
You could extend this with:

python
class ModificationRequest(BaseModel):
    # ... existing fields ...
    
    # More sophisticated modifications
    add_restrictions: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Add restrictions to existing classes"
    )
    
    refactor_suggestions: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Suggested refactorings (e.g., 'extract superclass')"
    )
    
    validation_warnings: List[str] = Field(
        default_factory=list,
        description="Potential issues the LLM noticed"
    )
This approach gives you the best of both worlds:

LLM has full understanding of the existing structure
Output remains simple and focused
Changes are explicit and auditable
Original complexity is preserved
Would you like me to implement any specific part of this pipeline in more detail?
"""