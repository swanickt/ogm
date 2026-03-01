# OM Ontology Modifications

This document explains the minimal, targeted edits applied to the [Ontology of Units of Measure (OM)](https://github.com/HajoRijgersberg/OM) in order to produce a “Pythonic” Turtle file (`cleaned_om.ttl`) and its corresponding OGM/Pydantic code (`cleaned_om.py`).

Original ontology file: [om-2.0.rdf](https://github.com/HajoRijgersberg/OM/blob/0ae80866e9bc3e1d430cdeec82af8d7b019b8793/om-2.0.rdf)

All changes preserve the original ontology’s expressive power while removing constructs that:
1. Form unsupportable reference cycles in Python classes or instances.
2. Introduce semantic inconsistencies when rendered as OGM classes.

---

## Circular Reference Resolution
Several small strongly-connected components in the original OM ontology (`om-2.0.ttl`) would have generated property reference loops that are not currently supported by `grafico.akg.parser`.
See [issue 3](https://github.com/jb2197/akg4pyscf/issues/3) for a discussion on potential support in the future.
We found that in each of these cases, it was possible to remove one of the reference directions while keeping the core semantics intact.

---

### Reference Cycle 1

**Original Turtle** (see `om-2.0.ttl`):
```
om:gram a om:SingularUnit,
        om:Unit ;
    rdfs:label "gram"@en,
        "gram"@nl,
        "克"@zh ;
    om:hasDimension om:mass-Dimension ;
    om:hasFactor 0.0010 ;
    om:hasUnit om:kilogram ;
    om:symbol "g" ;
    rdfs:comment "The gram is a unit of mass defined as 1.0e-3 kilogram."@en .

om:kilogram a om:PrefixedUnit ;
    rdfs:label "kilogram"@en,
        "kilogram"@nl,
        "公斤"@zh ;
    om:hasDimension om:mass-Dimension ;
    om:hasPrefix om:kilo ;
    om:hasQuantity om:massOfTheInternationalPrototypeOfTheKilogram ;
    om:hasUnit om:gram ; # THIS LINE WAS REMOVED
    om:longcomment "The kilogram is a unit of mass defined as the mass of the international prototype of the kilogram. The kilogram is a base unit in the International System of Units."@en ;
    om:symbol "kg" ;
    rdfs:comment "The kilogram is a unit of mass defined as the mass of the international prototype of the kilogram."@en .
```
**Kilogram** and **gram** each have each other as their 'unit'. It is redundant and slightly semantically confusing for two entities to have each other as their base unit. Since gram included a **factor of kilogram**, we simply removed the reference to gram in the kilogram instance.
By dropping `om:hasUnit om:gram` from `kilogram`, we break the two-way link without losing the `“kilogram <-> gram”` semantic, as `gram` still points to `kilogram`.

---
### Reference Cycle 2

**Original Turtle** (see `om-2.0.ttl`):
```
om:kilogramOfCarbonDioxideEquivalent a om:PrefixedUnit ;
    rdfs:label "kilogram of carbon dioxide equivalent"@en ;
    om:hasPrefix om:kilo ;
    om:hasUnit om:gramOfCarbonDioxideEquivalent ; # THIS LINE WAS REMOVED
    om:symbol "kgCO2eq" .

om:gramOfCarbonDioxideEquivalent a om:SingularUnit,
        om:Unit ;
    rdfs:label "gram of carbon dioxide equivalent"@en ;
    om:hasFactor 0.0010 ;
    om:hasUnit om:kilogramOfCarbonDioxideEquivalent ;
    om:symbol "gCO2eq" .
```
Following the exact logic as in *Reference Cycle 1*, we simply removed the reference to the `gramOfCarbonDioxideEquivalent` instance in the `kilogramOfCarbonDioxideEquivalent` instance.

---

### Reference Cycle 3

**Original Turtle** (see `om-2.0.ttl`):
```
om:KelvinScale a om:RatioScale ;
    rdfs:label "Kelvin scale"@en,
        "Kelvinschaal"@nl,
        "开氏温标"@zh ;
    om:alternativeLabel "International Kelvin Temperature scale of 1990"@en ;
    om:hasDimension om:thermodynamicTemperature-Dimension ;
    om:hasPoint om:_1234.93OnTheKelvinScale,
        om:_13.8033OnTheKelvinScale,
        om:_1337.33OnTheKelvinScale,
        om:_1357.77OnTheKelvinScale,
        om:_234.3156OnTheKelvinScale,
        om:_24.5561OnTheKelvinScale,
        om:_273.16OnTheKelvinScale,
        om:_302.9146OnTheKelvinScale,
        om:_3To5OnTheKelvinScale,
        om:_429.7485OnTheKelvinScale,
        om:_505.078OnTheKelvinScale,
        om:_54.3584OnTheKelvinScale,
        om:_692.677OnTheKelvinScale,
        om:_83.8058OnTheKelvinScale,
        om:_933.473OnTheKelvinScale,
        om:approximately17OnTheKelvinScale,
        om:approximately203OnTheKelvinScale ;
    om:hasUnit om:kelvin .
```
Each of the **FixedPoint instances** referenced under `om:hasPoint` is of the following form:
```
om:_13.8033OnTheKelvinScale a om:FixedPoint ;
    rdfs:label "13.8033 on the Kelvin scale"@en ;
    om:hasNumericalValue "13.8033" ;
    om:hasScale om:KelvinScale .
```
We removed all the `om:hasPoint` references under the `om:KelvinScale` definition and left the `om:hasScale om:KelvinScale` references in each of the fixed point instances.
By dropping `om:hasPoint` on `KelvinScale`, but keeping each instance’s `om:hasScale`, we maintain the link (`FixedPoint -> Scale`) without introducing a cycle.

---

**Reference Cycle 4**

**Original Turtle** (see `om-2.0.ttl`):
```
om:CelsiusScale a om:IntervalScale ;
    rdfs:label "Celsius scale"@en,
        "Celsiusschaal"@nl,
        "摄氏温标"@zh ;
    om:alternativeLabel "International Celsius Temperature scale of 1990"@en ;
    om:hasDimension om:thermodynamicTemperature-Dimension ;
    om:hasFactor 1.0 ;
    om:hasOff-Set -273.15 ;
    om:hasPoint om:_-189.3442OnTheCelsiusScale,
        om:_-218.7916OnTheCelsiusScale,
        om:_-248.5939OnTheCelsiusScale,
        om:_-259.3467OnTheCelsiusScale,
        om:_-270.15To-268.15OnTheCelsiusScale,
        om:_-38.8344OnTheCelsiusScale,
        om:_0.01OnTheCelsiusScale,
        om:_1064.18OnTheCelsiusScale,
        om:_1084.62OnTheCelsiusScale,
        om:_156.5985OnTheCelsiusScale,
        om:_231.928OnTheCelsiusScale,
        om:_29.7646OnTheCelsiusScale,
        om:_419.527OnTheCelsiusScale,
        om:_660.323OnTheCelsiusScale,
        om:_961.78OnTheCelsiusScale,
        om:approximately-252.85OnTheCelsiusScale,
        om:approximately-256.15OnTheCelsiusScale ;
    om:hasScale om:KelvinScale ;
    om:hasUnit om:degreeCelsius .
```
Each **FixedPoint instance** is of the form:
```
om:_-259.3467OnTheCelsiusScale a om:FixedPoint ;
    rdfs:label "-259.3467 on the Celsius scale"@en,
        "-259.3467摄氏度"@zh ;
    om:hasNumericalValue "-259.3467" ;
    om:hasPoint om:_13.8033OnTheKelvinScale ;
    om:hasScale om:CelsiusScale .
```
Following the same logic as *reference cycle 3*, we removed all the `om:hasPoint` references under the `om:CelsiusScale` definition and left the `om:hasScale om:CelsiusScale` references in each of the fixed point instances.

---

**Reference Cycle 5**
Cycle: _127316OfTheThermodynamicTemperatureOfTheTriplePointOfWater -> ThermodynamicTemperature -> KelvinScale -> kelvin -> _127316OfTheThermodynamicTemperatureOfTheTriplePointOfWater

**Original Turtle** (see `om-2.0.ttl`):
```
om:kelvin a om:SingularUnit,
        om:Unit ;
    rdfs:label "kelvin"@en,
        "kelvin"@nl,
        "开"@zh ;
    om:hasDimension om:thermodynamicTemperature-Dimension ;
    om:hasQuantity om:_127316OfTheThermodynamicTemperatureOfTheTriplePointOfWater ; # THIS LINE WAS REMOVED
    om:longcomment "The kelvin is a unit of temperature defined as 1/273.16 of the thermodynamic temperature of the triple point of water. The kelvin is a base unit in the International System of Units."@en ;
    om:symbol "K" ;
    rdfs:comment "The kelvin is a unit of temperature defined as 1/273.16 of the thermodynamic temperature of the triple point of water."@en .

om:KelvinScale a om:RatioScale ;
    rdfs:label "Kelvin scale"@en,
        "Kelvinschaal"@nl,
        "开氏温标"@zh ;
    om:alternativeLabel "International Kelvin Temperature scale of 1990"@en ;
    om:hasDimension om:thermodynamicTemperature-Dimension ;
    om:hasUnit om:kelvin .

om:_127316OfTheThermodynamicTemperatureOfTheTriplePointOfWater a om:ThermodynamicTemperature ;
    rdfs:label "1/273.16 of the thermodynamic temperature of the triple point of water"@en .

om:ThermodynamicTemperature a owl:Class ;
    rdfs:label "thermodynamic temperature"@en,
        "absolute temperatuur"@nl ;
    om:alternativeLabel "thermodynamische temperatuur"@nl ;
    om:commonlyHasUnit om:attokelvin,
        om:centikelvin,
        om:decakelvin,
        om:decikelvin,
        om:exakelvin,
        om:femtokelvin,
        om:gigakelvin,
        om:hectokelvin,
        om:kelvin,
        om:kilokelvin,
        om:megakelvin,
        om:microkelvin,
        om:millikelvin,
        om:nanokelvin,
        om:petakelvin,
        om:picokelvin,
        om:terakelvin ;
    om:symbol "T" ;
    rdfs:comment "Thermodynamic temperature is the absolute measure of temperature. Its zero point is the temperature at which the particle constituents of matter have minimal motion and can be no colder. Thermodynamic temperature is a base quantity in the International System of Units."@en ;
    rdfs:subClassOf [ a owl:Restriction ;
            owl:hasValue om:KelvinScale ;
            owl:onProperty om:hasScale ],
        [ a owl:Restriction ;
            owl:allValuesFrom [ a owl:Restriction ;
                    owl:allValuesFrom [ a owl:Class ;
                            owl:unionOf ( om:ThermodynamicTemperatureUnit om:ThermodynamicTemperatureScale ) ] ;
                    owl:onProperty om:hasUnit ] ;
            owl:onProperty om:hasValue ],
        om:Temperature .
```
Dropping `om:hasQuantity` from kelvin breaks the cycle. The class `ThermodynamicTemperature` still lists `om:kelvin` among its common units, so no semantic intent is lost.

## Removal of `owl:allValuesFrom` Restrictions
In the original OM (`om-2.0.ttl`), many classes used universal restrictions (`owl:allValuesFrom`) inside anonymous intersections.
However, those restrictions were often not respected when later defining instances. As such, the generated Python code when running `om-2.0.ttl` through the parser
raised Pydantic validation errors. After consideration, we chose to omit all `owl:allValuesFrom` clauses rather than attempt ad-hoc fixes. We achieved this by
simply including the commented out block of code from the `restriction_is_redundant` function in the `grafico.grafico.akg.parser/metamodel_post_processor.py` script before performing the transformation
of `cleaned_om.ttl`:
```python
def restriction_is_redundant(restriction: RestrictionNode, inherited: List[RestrictionNode]) -> Tuple[bool, bool]:
    """
    Check if a restriction is redundant given inherited restrictions.

    Returns:
        Tuple[bool, bool]: (is_redundant, should_document_in_metadata)
    """
    if restriction.some_values_from: # Currently not supported by OGM
        return True, True # Redundant for code generation, but should be documented
    # # all_values_from is set to redundant for om use case
    # if restriction.all_values_from:
    #     return True, True
    return any(restrictions_are_equivalent(restriction, inherited_r) for inherited_r in inherited), False
```

**NOTE:** If a future application of the OM ontology in the `akg` project requires these `owl:allValuesFrom` constructs, it is also possible to parse only the **TBox** (class-level concepts) and omit
the **ABox** (instance-level concepts) which cause the issues.

Below, we outline an example of an instance not respecting the `owl:allValuesFrom` construct from its type definition.

**Original Turtle** (see `om-2.0.ttl`):
```
om:PrefixedUnit a owl:Class ;
    rdfs:label "prefixed unit"@en,
        "補助単位"@ja ;
    rdfs:subClassOf [ a owl:Restriction ;
            owl:allValuesFrom om:SingularUnit ;
            owl:onProperty om:hasUnit ],
        om:Unit .

om:PrefixedMole a owl:Class ;
    rdfs:label "prefixed mole"@en ;
    rdfs:subClassOf om:PrefixedUnit ;
    owl:equivalentClass [ a owl:Class ;
            owl:intersectionOf ( [ a owl:Restriction ;
                        owl:hasValue om:mole ;
                        owl:onProperty om:hasUnit ] [ a owl:Restriction ;
                        owl:cardinality "1"^^xsd:nonNegativeInteger ;
                        owl:onProperty om:hasUnit ] [ a owl:Restriction ;
                        owl:allValuesFrom om:SIPrefix ;
                        owl:onProperty om:hasPrefix ] [ a owl:Restriction ;
                        owl:cardinality "1"^^xsd:nonNegativeInteger ;
                        owl:onProperty om:hasPrefix ] ) ] .

om:PrefixedMolePerMetre a owl:Class ;
    rdfs:label "prefixed mole per metre"@en ;
    rdfs:subClassOf om:UnitDivision ;
    owl:equivalentClass [ a owl:Class ;
            owl:intersectionOf ( [ a owl:Restriction ;
                        owl:allValuesFrom om:PrefixedMole ;
                        owl:onProperty om:hasNumerator ] [ a owl:Restriction ;
                        owl:cardinality "1"^^xsd:nonNegativeInteger ;
                        owl:onProperty om:hasNumerator ] [ a owl:Restriction ;
                        owl:hasValue om:metre ;
                        owl:onProperty om:hasDenominator ] [ a owl:Restriction ;
                        owl:cardinality "1"^^xsd:nonNegativeInteger ;
                        owl:onProperty om:hasDenominator ] ) ] .

om:zeptometre a om:PrefixedUnit ;
    rdfs:label "zeptometre"@en,
        "zeptometer"@nl ;
    om:hasDimension om:length-Dimension ;
    om:hasPrefix om:zepto ;
    om:hasUnit om:metre ;
    om:symbol "zm" ;
    rdfs:comment "The zeptometre is a unit of length defined as 1.0e-21 metre."@en .

om:zeptomolePerMetre a om:PrefixedMolePerMetre ;
    rdfs:label "zeptomole per metre"@en,
        "zeptomole per meter"@nl ;
    om:alternativeSymbol "zmol m-1",
        "zmol·m-1" ;
    om:hasDenominator om:metre ;
    om:hasNumerator om:zeptomole ;
    om:symbol "zmol/m" .
```
The `om:PrefixedMolePerMetre` class is defined such that each **numerator** must be an instance of `om:PrefixedMole`, which is a subclass of `om:PrefixedUnit`.
But, `om:zeptomolePerMetre`, an instance of `om:PrefixedMolePerMetre` has `om:zeptometre` as its numerator, an instance of `om:PrefixedUnit` (which is not necessarily by definition a `om:PrefixedMole`).
Hence, the code generation ends up looking something like:
```python
@om_2.irirefs(
    hasUnit=hasUnit,
    hasPrefix=hasPrefix,
    hasDimension=hasDimension,
    hasQuantity=hasQuantity,
)
class PrefixedUnit(Unit):
    rdfs_label_clz = {'prefixed unit'}
    hasUnit: Optional[SingularUnit] = None
    hasPrefix: Optional[Prefix] = None
    hasDimension: list[Dimension] = []
    hasQuantity: list[Quantity] = []

@om_2.irirefs(
    hasUnit=hasUnit,
    hasPrefix=hasPrefix,
)
class PrefixedMole(PrefixedUnit):
    rdfs_label_clz = {'prefixed mole'}
    hasUnit: Unit = mole
    hasPrefix: SIPrefix

@om_2.irirefs(
    hasNumerator=hasNumerator,
    hasDenominator=hasDenominator,
)
class PrefixedMolePerMetre(UnitDivision):
    rdfs_label_clz = {'prefixed mole per metre'}
    hasNumerator: PrefixedMole
    hasDenominator: Unit = metre

"""
Extra Metadata/Annotations/Semantics for zeptomole:
    Custom Annotations:
        - annotation: http://www.ontology-of-units-of-measure.org/resource/om-2/symbol
            annotation label: symbol
            value(s): zmol
"""
zeptomole = PrefixedUnit(
    instance_iri="http://www.ontology-of-units-of-measure.org/resource/om-2/zeptomole",
    rdfs_label={'zeptomole'},
    hasDimension=[amountOfSubstance_Dimension],
    hasPrefix=zepto,
    hasUnit=mole,
)

"""
Extra Metadata/Annotations/Semantics for zeptomolePerMetre:
    Custom Annotations:
        - annotation: http://www.ontology-of-units-of-measure.org/resource/om-2/alternativeSymbol
            annotation label: alternative symbol
            value(s): zmol m-1, zmol·m-1
        - annotation: http://www.ontology-of-units-of-measure.org/resource/om-2/symbol
            annotation label: symbol
            value(s): zmol/m
"""
zeptomolePerMetre = PrefixedMolePerMetre(
    instance_iri="http://www.ontology-of-units-of-measure.org/resource/om-2/zeptomolePerMetre",
    rdfs_label={'zeptomole per metre'},
    hasDenominator=metre,
    hasNumerator=zeptomole, # Here, Pydantic complaints that **zeptomole** is not an instance of **PrefixedMole**
)
```
When running the script, Pydantic complains that **zeptomole** is not an instance of **PrefixedMole**.
