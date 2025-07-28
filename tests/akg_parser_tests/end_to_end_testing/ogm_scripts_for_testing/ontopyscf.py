from __future__ import annotations
from typing import ClassVar, Optional
from pydantic import Field, computed_field
from functools import cached_property

from akg.ogm import BaseOntology, GraphBaseModel
from akg4pyscf.geomt import get_geomt


class PyscfOntology(BaseOntology):
    # Below fields can be set up to provide metadata for your ontology
    base_url: ClassVar[str] = 'https://elagente.ca/'
    namespace: ClassVar[str] = 'ontopyscf'
    owl_versionInfo: ClassVar[str] = '0.0.1'
    rdfs_comment: ClassVar[str] = 'PySCF ontology'

PyscfOntology.set_dev_mode()

energy = PyscfOntology.create_datatype_property('energy')
smiles = PyscfOntology.create_datatype_property('smiles')
charge = PyscfOntology.create_datatype_property('charge')
spin = PyscfOntology.create_datatype_property('spin')
basis_set = PyscfOntology.create_datatype_property('basis_set')
method = PyscfOntology.create_datatype_property('method')
restricted = PyscfOntology.create_datatype_property('restricted')
name = PyscfOntology.create_datatype_property('name')
pyscfmolecule = PyscfOntology.create_object_property('pyscfmolecule')
solvent = PyscfOntology.create_datatype_property('solvent')
functional = PyscfOntology.create_datatype_property('functional')
chkfile = PyscfOntology.create_datatype_property('chkfile')
pyscfoutput = PyscfOntology.create_object_property('pyscfoutput')


@PyscfOntology.irirefs(
    energy=energy,
    chkfile=chkfile,
)
class PyscfOutput(GraphBaseModel):
    run_summary: str = Field(description='Summary of PySCF run returned to the user')
    energy: float
    chkfile: str


@PyscfOntology.irirefs(
    name=name,
    charge=charge,
    spin=spin,
)
class Molecule(GraphBaseModel):
    name: str = Field(description='IUPAC Name of the molecule')
    charge: float = Field(default=0, description='Charge of the molecule')
    spin: int = Field(default=0, description='Spin multiplicity of the molecule')

    @computed_field  # type: ignore[misc]
    @cached_property
    def molecule_smiles(self) -> str:
        """ Returns the SMILES representation of the molecule.
        """
        return get_geomt(self.name, 'name')['smiles']


@PyscfOntology.irirefs(
    basis_set=basis_set,
)
class PyscfMolecule(Molecule):
    basis_set: str

    @computed_field  # type: ignore[misc]
    @cached_property
    def xyz(self) -> dict:
        """ Returns the XYZ representation of the molecule.
        """
        return get_geomt(self.molecule_smiles)


@PyscfOntology.irirefs(
    pyscfmolecule=pyscfmolecule,
    method=method,
    restricted=restricted,
    solvent=solvent,
    functional=functional,
)
class PyscfInput(GraphBaseModel):
    pyscfmolecule: PyscfMolecule
    method: str
    restricted: bool
    solvent: Optional[str] = Field(
        default=None,
        description='Solvent to use for DFT calculation. If not provided, the default solvent (vacuum) will be used.'
    )
    functional: Optional[str] = Field(
        default='hf',
        description='Functional to use for DFT calculation. If not provided, the default functional (HF) will be used.'
    )


@PyscfOntology.irirefs(
    pyscfoutput=pyscfoutput,
)
class PyscfAnalysisOutput(GraphBaseModel):
    pyscfoutput: PyscfOutput
    analysis_results: list[str] = Field(description='Results of the PySCF analysis')

