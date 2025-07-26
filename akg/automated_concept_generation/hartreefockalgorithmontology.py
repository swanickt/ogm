"""
Auto-generated Pydantic/OGM models from OWL ontologies or RDF Knowledge Graph
Generated from input file: false_input.ttl
Generated (UTC): 2025-07-26T14:00:34.762658+00:00

Ontologies:
  - HartreeFockAlgorithmOntology: https://akg/HartreeFockAlgorithmOntology
"""

from __future__ import annotations

from typing import Annotated
from pydantic import Field
from akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel, ObjectProperty


# ==========================================================================================
#                                       ONTOLOGIES
# ==========================================================================================

class HartreeFockAlgorithmOntology(BaseOntology):
    base_url = "https://akg/"
    namespace = "HartreeFockAlgorithmOntology"
    rdfs_comment = {'Ontology for all key concepts, properties, and relationships involved in implementing the Hartree-Fock algorithm for quantum chemistry.'}
    owl_versionInfo = '1.0.0'


# ==========================================================================================
#                                OBJECT PROPERTIES
# ==========================================================================================

class hasAtom(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links a molecule to its constituent atoms.'}
    rdfs_label_clz = {'has atom'}

class usesBasisSet(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Specifies the basis set used for the molecule.'}
    rdfs_label_clz = {'uses basis set'}

class hasKineticMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links the core Hamiltonian to the kinetic energy matrix.'}
    rdfs_label_clz = {'has kinetic matrix'}

class hasAttractionMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links the core Hamiltonian to the electron-nuclear attraction matrix.'}
    rdfs_label_clz = {'has attraction matrix'}

class derivedFromMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the matrix from which another matrix is derived.'}
    rdfs_label_clz = {'derived from matrix'}

class hasCoreHamiltonian(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links the Fock matrix to the core Hamiltonian.'}
    rdfs_label_clz = {'has core Hamiltonian'}

class hasTwoElectronContribution(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links the Fock matrix to the two-electron contribution matrix.'}
    rdfs_label_clz = {'has two-electron contribution'}

class derivedFromDensityMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the density matrix used to compute the two-electron contribution.'}
    rdfs_label_clz = {'derived from density matrix'}

class derivedFromIntegralMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the integral matrix used to compute the two-electron contribution.'}
    rdfs_label_clz = {'derived from integral matrix'}

class hasEigenvalue(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links a molecular orbital to its eigenvalue (energy).'}
    rdfs_label_clz = {'has eigenvalue'}

class derivedFromFockMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the Fock matrix from which the molecular orbital is derived.'}
    rdfs_label_clz = {'derived from Fock matrix'}

class usesDensityMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the density matrix used in an SCF iteration.'}
    rdfs_label_clz = {'uses density matrix'}

class usesFockMatrix(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the Fock matrix used in an SCF iteration.'}
    rdfs_label_clz = {'uses Fock matrix'}

class producesEnergy(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Indicates the electronic energy produced by an SCF iteration.'}
    rdfs_label_clz = {'produces energy'}

class hasElectronicEnergy(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links the total energy to the electronic energy.'}
    rdfs_label_clz = {'has electronic energy'}

class hasNuclearRepulsion(ObjectProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Links the total energy to the nuclear-nuclear repulsion energy.'}
    rdfs_label_clz = {'has nuclear repulsion'}


# ==========================================================================================
#                               DATATYPE PROPERTIES
# ==========================================================================================

class xyzFile(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Path to the .xyz file specifying the molecule.'}
    rdfs_label_clz = {'xyz file'}

class atomicNumber(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Atomic number of the atom.'}
    rdfs_label_clz = {'atomic number'}

class coordinates(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'3D coordinates of the atom.'}
    rdfs_label_clz = {'coordinates'}

class basisSetName(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Name of the basis set (e.g., STO-3G).'}
    rdfs_label_clz = {'basis set name'}

class matrixType(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Type of integral matrix (S, T, V, G, etc.).'}
    rdfs_label_clz = {'matrix type'}

class matrixData(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Numerical data of the matrix.'}
    rdfs_label_clz = {'matrix data'}

class orbitalCoefficients(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Coefficients of the molecular orbital.'}
    rdfs_label_clz = {'orbital coefficients'}

class value(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Numerical value of the eigenvalue (orbital energy).'}
    rdfs_label_clz = {'eigenvalue'}

class convergenceCriterion(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Threshold for SCF convergence.'}
    rdfs_label_clz = {'convergence criterion'}

class iterationCount(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Number of SCF iterations performed.'}
    rdfs_label_clz = {'iteration count'}

class energyValue(DatatypeProperty):
    rdfs_isDefinedBy = HartreeFockAlgorithmOntology
    rdfs_comment_clz = {'Numerical value of the energy (electronic, total, or nuclear repulsion).'}
    rdfs_label_clz = {'energy value'}


# ==========================================================================================
#                                  CLASSES AND INSTANCES
# ==========================================================================================

@HartreeFockAlgorithmOntology.irirefs(
    hasAtom=hasAtom,
    usesBasisSet=usesBasisSet,
    xyzFile=xyzFile,
)
class Molecule(GraphBaseModel):
    rdfs_label_clz = {'Molecule'}
    rdfs_comment_clz = {'A collection of atoms with specified coordinates and atomic numbers, input as an .xyz file.'}
    hasAtom: Annotated[list[Atom], Field(min_length=1)]
    usesBasisSet: BasisSet
    xyzFile: list[str] = []

@HartreeFockAlgorithmOntology.irirefs(
    atomicNumber=atomicNumber,
    coordinates=coordinates,
)
class Atom(GraphBaseModel):
    rdfs_label_clz = {'Atom'}
    rdfs_comment_clz = {'An atomic nucleus with a position and atomic number.'}
    atomicNumber: list[int] = []
    coordinates: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(basisSetName=basisSetName)
class BasisSet(GraphBaseModel):
    rdfs_label_clz = {'Basis Set'}
    rdfs_comment_clz = {'A set of atomic orbitals used to construct molecular orbitals (e.g., STO-3G).'}
    basisSetName: list[str] = []

@HartreeFockAlgorithmOntology.irirefs(
    matrixType=matrixType,
    matrixData=matrixData,
)
class IntegralMatrix(GraphBaseModel):
    rdfs_label_clz = {'Integral Matrix'}
    rdfs_comment_clz = {'A matrix representing molecular integrals (S, T, V, G) required for Hartree-Fock.'}
    matrixType: list[str] = []
    matrixData: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    hasKineticMatrix=hasKineticMatrix,
    hasAttractionMatrix=hasAttractionMatrix,
    matrixData=matrixData,
)
class CoreHamiltonian(GraphBaseModel):
    rdfs_label_clz = {'Core Hamiltonian'}
    rdfs_comment_clz = {'The sum of kinetic and electron-nuclear attraction integral matrices (Hcore = T + V).'}
    hasKineticMatrix: IntegralMatrix
    hasAttractionMatrix: IntegralMatrix
    matrixData: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    derivedFromMatrix=derivedFromMatrix,
    matrixData=matrixData,
)
class TransformationMatrix(GraphBaseModel):
    rdfs_label_clz = {'Orthonormal Transformation Matrix'}
    rdfs_comment_clz = {'Matrix X used to transform to the orthonormal basis, derived from the overlap matrix S.'}
    derivedFromMatrix: IntegralMatrix
    matrixData: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(matrixData=matrixData)
class DensityMatrix(GraphBaseModel):
    rdfs_label_clz = {'Density Matrix'}
    rdfs_comment_clz = {'Matrix D representing the electron density, updated in each SCF iteration.'}
    matrixData: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    hasCoreHamiltonian=hasCoreHamiltonian,
    hasTwoElectronContribution=hasTwoElectronContribution,
    matrixData=matrixData,
)
class FockMatrix(GraphBaseModel):
    rdfs_label_clz = {'Fock Matrix'}
    rdfs_comment_clz = {'Matrix F constructed from the core Hamiltonian and two-electron contributions.'}
    hasCoreHamiltonian: CoreHamiltonian
    hasTwoElectronContribution: TwoElectronContribution
    matrixData: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    derivedFromDensityMatrix=derivedFromDensityMatrix,
    derivedFromIntegralMatrix=derivedFromIntegralMatrix,
    matrixData=matrixData,
)
class TwoElectronContribution(GraphBaseModel):
    rdfs_label_clz = {'Two-Electron Contribution'}
    rdfs_comment_clz = {'Matrix P representing the two-electron part of the Fock matrix.'}
    derivedFromDensityMatrix: DensityMatrix
    derivedFromIntegralMatrix: IntegralMatrix
    matrixData: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    hasEigenvalue=hasEigenvalue,
    derivedFromFockMatrix=derivedFromFockMatrix,
    orbitalCoefficients=orbitalCoefficients,
)
class MolecularOrbital(GraphBaseModel):
    rdfs_label_clz = {'Molecular Orbital'}
    rdfs_comment_clz = {'Eigenvector of the Fock matrix, representing a molecular orbital.'}
    hasEigenvalue: Eigenvalue
    derivedFromFockMatrix: FockMatrix
    orbitalCoefficients: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(value=value)
class Eigenvalue(GraphBaseModel):
    rdfs_label_clz = {'Eigenvalue'}
    rdfs_comment_clz = {'Eigenvalue associated with a molecular orbital (orbital energy).'}
    value: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    usesDensityMatrix=usesDensityMatrix,
    usesFockMatrix=usesFockMatrix,
    producesEnergy=producesEnergy,
    convergenceCriterion=convergenceCriterion,
    iterationCount=iterationCount,
)
class SCFProcedure(GraphBaseModel):
    rdfs_label_clz = {'Self-Consistent Field Procedure'}
    rdfs_comment_clz = {'The iterative process of updating the density matrix and checking for convergence.'}
    usesDensityMatrix: Annotated[list[DensityMatrix], Field(min_length=1)]
    usesFockMatrix: Annotated[list[FockMatrix], Field(min_length=1)]
    producesEnergy: Annotated[list[ElectronicEnergy], Field(min_length=1)]
    convergenceCriterion: list[float] = []
    iterationCount: list[int] = []

@HartreeFockAlgorithmOntology.irirefs(energyValue=energyValue)
class ElectronicEnergy(GraphBaseModel):
    rdfs_label_clz = {'Electronic Energy'}
    rdfs_comment_clz = {'The Hartree-Fock electronic energy expectation value (Ee).'}
    energyValue: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(
    hasElectronicEnergy=hasElectronicEnergy,
    hasNuclearRepulsion=hasNuclearRepulsion,
    energyValue=energyValue,
)
class TotalEnergy(GraphBaseModel):
    rdfs_label_clz = {'Total Energy'}
    rdfs_comment_clz = {'The total energy of the molecule, including electronic and nuclear-nuclear repulsion.'}
    hasElectronicEnergy: ElectronicEnergy
    hasNuclearRepulsion: NuclearRepulsion
    energyValue: list[float] = []

@HartreeFockAlgorithmOntology.irirefs(energyValue=energyValue)
class NuclearRepulsion(GraphBaseModel):
    rdfs_label_clz = {'Nuclear-Nuclear Repulsion'}
    rdfs_comment_clz = {'The repulsion energy between nuclei in the molecule.'}
    energyValue: list[float] = []

