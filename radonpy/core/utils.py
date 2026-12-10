#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# core.utils module
# ******************************************************************************

"""Manage molecule properties, topology records, and file interchange."""
import os
import re
import psutil
from copy import deepcopy
from itertools import permutations
import numpy as np
import pickle
import json
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)
from . import const
from ..ff import ff_class

__version__ = '1.0b2'


class Angle():
    """Store a three-atom angle term.

    Parameters
    ----------
    a : int
        Zero-based atom index a.
    b : int
        Zero-based atom index b.
    c : int
        Zero-based atom index c.
    ff : object
        Force-field coefficient record exposing ``to_dict``.

    Notes
    -----
    The atom fields are zero-based RDKit indices, and ``ff`` holds the supplied
    coefficient object.
    """
    def __init__(self, a, b, c, ff):
        """Initialize Angle. See the class docstring for parameters."""
        self.a = a
        self.b = b
        self.c = c
        self.ff = ff
    
    def to_dict(self):
        """Serialize the stored fields to a dictionary.

        Returns
        -------
        dict
            Stored fields ``a``, ``b``, ``c``, ``ff``.
        """
        dic = {
            'a': int(self.a),
            'b': int(self.b),
            'c': int(self.c),
            'ff': self.ff.to_dict()
        }
        return dic


class Dihedral():
    """Store a four-atom torsion term.

    Parameters
    ----------
    a : int
        Zero-based atom index a.
    b : int
        Zero-based atom index b.
    c : int
        Zero-based atom index c.
    d : int
        Zero-based atom index d.
    ff : object
        Force-field coefficient record exposing ``to_dict``.

    Notes
    -----
    The atom fields are zero-based RDKit indices, and ``ff`` holds the supplied
    coefficient object.
    """
    def __init__(self, a, b, c, d, ff):
        """Initialize Dihedral. See the class docstring for parameters."""
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.ff = ff

    def to_dict(self):
        """Serialize the stored fields to a dictionary.

        Returns
        -------
        dict
            Stored fields ``a``, ``b``, ``c``, ``d``, ``ff``.
        """
        dic = {
            'a': int(self.a),
            'b': int(self.b),
            'c': int(self.c),
            'd': int(self.d),
            'ff': self.ff.to_dict()
        }
        return dic


class Improper():
    """Store a four-atom improper term.

    Parameters
    ----------
    a : int
        Zero-based atom index a.
    b : int
        Zero-based atom index b.
    c : int
        Zero-based atom index c.
    d : int
        Zero-based atom index d.
    ff : object
        Force-field coefficient record exposing ``to_dict``.

    Notes
    -----
    The atom fields are zero-based RDKit indices, and ``ff`` holds the supplied
    coefficient object.
    """
    def __init__(self, a, b, c, d, ff):
        """Initialize Improper. See the class docstring for parameters."""
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.ff = ff

    def to_dict(self):
        """Serialize the stored fields to a dictionary.

        Returns
        -------
        dict
            Stored fields ``a``, ``b``, ``c``, ``d``, ``ff``.
        """
        dic = {
            'a': int(self.a),
            'b': int(self.b),
            'c': int(self.c),
            'd': int(self.d),
            'ff': self.ff.to_dict()
        }
        return dic

class CMAP():
    """Store a five-atom coupled-torsion term.

    Parameters
    ----------
    a : int
        Zero-based atom index a.
    b : int
        Zero-based atom index b.
    c : int
        Zero-based atom index c.
    d : int
        Zero-based atom index d.
    e : int
        Zero-based atom index e.
    ff : object
        Force-field coefficient record exposing ``to_dict``.

    Notes
    -----
    The atom fields are zero-based RDKit indices, and ``ff`` holds the supplied
    coefficient object.
    """
    def __init__(self, a, b, c, d, e, ff):
        """Initialize CMAP. See the class docstring for parameters."""
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.ff = ff

    def to_dict(self):
        """Serialize the stored fields to a dictionary.

        Returns
        -------
        dict
            Stored fields ``a``, ``b``, ``c``, ``d``, ``e``, ``ff``.
        """
        dic = {
            'a': int(self.a),
            'b': int(self.b),
            'c': int(self.c),
            'd': int(self.d),
            'e': int(self.e),
            'ff': self.ff.to_dict()
        }
        return dic

        
class Cell():
    """Store orthorhombic cell boundaries and derived dimensions.

    Parameters
    ----------
    xhi : float or None
        Upper x boundary in angstroms.
    xlo : float or None
        Lower x boundary in angstroms.
    yhi : float or None
        Upper y boundary in angstroms.
    ylo : float or None
        Lower y boundary in angstroms.
    zhi : float or None
        Upper z boundary in angstroms.
    zlo : float or None
        Lower z boundary in angstroms.

    Attributes
    ----------
    dx, dy, dz : float
        Side lengths, computed once as upper minus lower bounds, in angstroms.
    volume : float
        Product of the three side lengths, in cubic angstroms.
    """
    def __init__(self, xhi, xlo, yhi, ylo, zhi, zlo):
        """Initialize Cell. See the class docstring for parameters."""
        self.xhi = xhi
        self.xlo = xlo
        self.yhi = yhi
        self.ylo = ylo
        self.zhi = zhi
        self.zlo = zlo
        self.dx = xhi-xlo
        self.dy = yhi-ylo
        self.dz = zhi-zlo
        self.volume = self.dx * self.dy * self.dz

    def to_dict(self):
        """Serialize the stored fields to a dictionary.

        Returns
        -------
        dict
            Stored fields ``xhi``, ``xlo``, ``yhi``, ``ylo``, ``zhi``, ``zlo``.
        """
        dic = {
            'xhi': float(self.xhi),
            'xlo': float(self.xlo),
            'yhi': float(self.yhi),
            'ylo': float(self.ylo),
            'zhi': float(self.zhi),
            'zlo': float(self.zlo),
        }
        return dic


class RadonPyError(Exception):
    """Signal an error through the RadonPy logging interface."""
    pass


def radon_print(text, level=0):
    """Write a RadonPy log message or raise a RadonPy error.

    Parameters
    ----------
    text : str
        Message text.
    level : int
        RadonPy severity level. Default is ``0``.

    Notes
    -----
    Output is filtered by ``const.print_level``. The error level raises
    ``RadonPyError``.
    """
    if level == 0:
        text = 'RadonPy debug info: '+text
    elif level == 1:
        text = 'RadonPy info: '+text
    elif level == 2:
        text = 'RadonPy warning: '+text
    elif level == 3:
        raise RadonPyError(text)

    if level >= const.print_level or const.debug:
        print(text, flush=True)


def set_mol_id(mol, pdb=True):
    """Set molecular ID.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    pdb : bool
        Update the ChainId of PDB. Default is ``True``.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """

    molid = 1

    # Clear mol_id
    for atom in mol.GetAtoms():
        atom.SetIntProp('mol_id', 0)

    def recursive_set_mol_id(atom, molid):
        for na in atom.GetNeighbors():
            if na.GetIntProp('mol_id') == 0:
                na.SetIntProp('mol_id', molid)
                if pdb and na.GetPDBResidueInfo() is not None:
                    if molid <= len(const.pdb_id):
                        na.GetPDBResidueInfo().SetChainId(const.pdb_id[molid-1])
                recursive_set_mol_id(na, molid)

    for atom in mol.GetAtoms():
        if atom.GetIntProp('mol_id') == 0:
            atom.SetIntProp('mol_id', molid)
            if pdb and atom.GetPDBResidueInfo() is not None:
                if molid <= len(const.pdb_id):
                    atom.GetPDBResidueInfo().SetChainId(const.pdb_id[molid-1])
            recursive_set_mol_id(atom, molid)
            molid += 1

    return mol


def count_mols(mol):
    """Count molecule IDs in an RDKit molecular system.

    Count number of molecules

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.

    Returns
    -------
    int
        Molecule count derived from the topology and stored IDs.
    """

    fragments = Chem.GetMolFrags(mol, asMols=True)
    return len(fragments)


def remove_atom(mol, idx, angle_fix=False):
    """Remove a specific atom from RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    idx : int
        Atom index of removing atom in RDkit Mol object.
    angle_fix : bool
        Fix information of bond angles, dihedral angles, and improper angles.
        Default is ``False``.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """

    angles_copy = {}
    dihedrals_copy = {}
    impropers_copy = {}
    cell_copy = mol.cell if hasattr(mol, 'cell') else None

    if angle_fix:
        if hasattr(mol, 'impropers'):
            for imp in mol.impropers.values():
                imp_idx = {imp.a, imp.b, imp.c, imp.d}
                if idx in imp_idx:
                    continue

                if max(imp_idx) < idx:
                    key = '%i,%i,%i,%i' % (imp.a, imp.b, imp.c, imp.d)
                    impropers_copy[key] = imp
                else:
                    idx_a = imp.a if imp.a < idx else imp.a-1
                    idx_b = imp.b if imp.b < idx else imp.b-1
                    idx_c = imp.c if imp.c < idx else imp.c-1
                    idx_d = imp.d if imp.d < idx else imp.d-1
                    key = '%i,%i,%i,%i' % (idx_a, idx_b, idx_c, idx_d)
                    impropers_copy[key] = Improper(
                                                a=idx_a,
                                                b=idx_b,
                                                c=idx_c,
                                                d=idx_d,
                                                ff=imp.ff
                                            )

        if hasattr(mol, 'dihedrals'):
            for dih in mol.dihedrals.values():
                dih_idx = {dih.a, dih.b, dih.c, dih.d}
                if idx in dih_idx:
                    continue

                if max(dih_idx) < idx:
                    key = '%i,%i,%i,%i' % (dih.a, dih.b, dih.c, dih.d)
                    dihedrals_copy.append(dih)
                else:
                    idx_a = dih.a if dih.a < idx else dih.a-1
                    idx_b = dih.b if dih.b < idx else dih.b-1
                    idx_c = dih.c if dih.c < idx else dih.c-1
                    idx_d = dih.d if dih.d < idx else dih.d-1
                    key = '%i,%i,%i,%i' % (idx_a, idx_b, idx_c, idx_d)
                    dihedrals_copy[key] = Dihedral(
                                                a=idx_a,
                                                b=idx_b,
                                                c=idx_c,
                                                d=idx_d,
                                                ff=dih.ff
                                            )

        if hasattr(mol, 'angles'):
            for angle in mol.angles.values():
                ang_idx = {angle.a, angle.b, angle.c}
                if idx in ang_idx:
                    continue

                if max(ang_idx) < idx:
                    key = '%i,%i,%i,%i' % (ang.a, ang.b, ang.c, ang.d)
                    angles_copy[key] = angle
                else:
                    idx_a = angle.a if angle.a < idx else angle.a-1
                    idx_b = angle.b if angle.b < idx else angle.b-1
                    idx_c = angle.c if angle.c < idx else angle.c-1
                    key = '%i,%i,%i,%i' % (idx_a, idx_b, idx_c)
                    angles_copy[key] = Angle(
                                            a=idx_a,
                                            b=idx_b,
                                            c=idx_c,
                                            ff=angle.ff
                                        )

    rwmol = Chem.RWMol(mol)
    for pb in mol.GetAtomWithIdx(idx).GetNeighbors():
        rwmol.RemoveBond(idx, pb.GetIdx())

    rwmol.RemoveAtom(idx)

    mol = rwmol.GetMol()
    setattr(mol, 'angles', angles_copy)
    setattr(mol, 'dihedrals', dihedrals_copy)
    setattr(mol, 'impropers', impropers_copy)
    if cell_copy is not None: setattr(mol, 'cell', cell_copy)

    return mol


def add_bond(mol, idx1, idx2, order=Chem.rdchem.BondType.SINGLE):
    """Add a new bond in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    idx1 : int
        Atom index adding a new bond.
    idx2 : int
        Atom index adding a new bond.
    order : rdkit.Chem.BondType
        Bond order passed to the RDKit topology editor. Default is
        ``Chem.rdchem.BondType.SINGLE``.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """

    # Copy the extended attributes
    #angles_copy = mol.angles.copy() if hasattr(mol, 'angles') else {}
    #dihedrals_copy = mol.dihedrals.copy() if hasattr(mol, 'dihedrals') else {}
    #impropers_copy = mol.impropers.copy() if hasattr(mol, 'impropers') else {}
    cell_copy = mol.cell if hasattr(mol, 'cell') else None

    rwmol = Chem.RWMol(mol)
    rwmol.AddBond(idx1, idx2, order=order)
    mol = rwmol.GetMol()

    setattr(mol, 'angles', {})
    setattr(mol, 'dihedrals', {})
    setattr(mol, 'impropers', {})
    if cell_copy is not None: setattr(mol, 'cell', cell_copy)

    return mol


def remove_bond(mol, idx1, idx2):
    """Remove a specific bond in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    idx1 : int
        Atom index removing a specific bond.
    idx2 : int
        Atom index removing a specific bond.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """

    # Copy the extended attributes
    #angles_copy = mol.angles.copy() if hasattr(mol, 'angles') else {}
    #dihedrals_copy = mol.dihedrals.copy() if hasattr(mol, 'dihedrals') else {}
    #impropers_copy = mol.impropers.copy() if hasattr(mol, 'impropers') else {}
    cell_copy = mol.cell if hasattr(mol, 'cell') else None

    rwmol = Chem.RWMol(mol)
    rwmol.RemoveBond(idx1, idx2)
    mol = rwmol.GetMol()

    setattr(mol, 'angles', {})
    setattr(mol, 'dihedrals', {})
    setattr(mol, 'impropers', {})
    if cell_copy is not None: setattr(mol, 'cell', cell_copy)

    return mol


def add_angle(mol, a, b, c, ff=None):
    """Add a new angle in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    a : int
        Atom index adding a new angle.
    b : int
        Atom index adding a new angle.
    c : int
        Atom index adding a new angle.
    ff : object
        Force field supplying parameter assignment or coefficients. Default is
        ``None``.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    if not hasattr(mol, 'angles'):
        setattr(mol, 'angles', {})

    key = '%i,%i,%i' % (a, b, c)
    mol.angles[key] = Angle(a=a, b=b, c=c, ff=ff)

    return True


def remove_angle(mol, a, b, c):
    """Remove a specific angle in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    a : int
        Atom index removing a specific angle.
    b : int
        Atom index removing a specific angle.
    c : int
        Atom index removing a specific angle.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    if not hasattr(mol, 'angles'):
        return False

    # for i, angle in enumerate(mol.angles:
    #     if ((angle.a == a and angle.b == b and angle.c == c) or
    #         (angle.c == a and angle.b == b and angle.a == c)):
    #         del mol.angles[i]
    #         break

    key1 = '%i,%i,%i' % (a, b, c)
    key2 = '%i,%i,%i' % (c, b, a)
    if key1 in mol.angles:
        del mol.angles[key1]
    elif key2 in mol.angles:
        del mol.angles[key2]

    return True


def add_dihedral(mol, a, b, c, d, ff=None):
    """Add a new dihedral in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    a : int
        Atom index adding a new dihedral.
    b : int
        Atom index adding a new dihedral.
    c : int
        Atom index adding a new dihedral.
    d : int
        Atom index adding a new dihedral.
    ff : object
        Force field supplying parameter assignment or coefficients. Default is
        ``None``.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    if not hasattr(mol, 'dihedrals'):
        setattr(mol, 'dihedrals', {})

    key = '%i,%i,%i,%i' % (a, b, c, d)
    mol.dihedrals[key] = Dihedral(a=a, b=b, c=c, d=d, ff=ff)

    return True
    

def remove_dihedral(mol, a, b, c, d):
    """Remove a specific dihedral in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    a : int
        Atom index removing a specific dihedral.
    b : int
        Atom index removing a specific dihedral.
    c : int
        Atom index removing a specific dihedral.
    d : int
        Zero-based atom index d.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    if not hasattr(mol, 'dihedrals'):
        return False

    # for i, dihedral in enumerate(mol.dihedrals):
    #     if ((dihedral.a == a and dihedral.b == b and dihedral.c == c and dihedral.d == d) or
    #         (dihedral.d == a and dihedral.c == b and dihedral.b == c and dihedral.a == d)):
    #         del mol.dihedrals[i]
    #         break

    key1 = '%i,%i,%i,%i' % (a, b, c, d)
    key2 = '%i,%i,%i,%i' % (d, c, b, a)
    if key1 in mol.dihedrals:
        del mol.dihedrals[key1]
    elif key2 in mol.dihedrals:
        del mol.dihedrals[key2]

    return True


def add_improper(mol, a, b, c, d, ff=None):
    """Add a new imploper in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    a : int
        Atom index adding a new imploper.
    b : int
        Atom index adding a new imploper.
    c : int
        Atom index adding a new imploper.
    d : int
        Atom index adding a new imploper.
    ff : object
        Force field supplying parameter assignment or coefficients. Default is
        ``None``.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    if not hasattr(mol, 'impropers'):
        setattr(mol, 'impropers', {})

    key = '%i,%i,%i,%i' % (a, b, c, d)
    mol.impropers[key] = Improper(a=a, b=b, c=c, d=d, ff=ff)

    return True
    

def remove_improper(mol, a, b, c, d):
    """Remove a specific improper in RDkit Mol object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    a : int
        Atom index removing a specific improper.
    b : int
        Atom index removing a specific improper.
    c : int
        Atom index removing a specific improper.
    d : int
        Zero-based atom index d.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    if not hasattr(mol, 'impropers'):
        return False

    # match = False
    # for i, improper in enumerate(mol.impropers):
    #     if improper.a == a:
    #         for perm in permutations([b, c, d], 3):
    #             if improper.b == perm[0] and improper.c == perm[1] and improper.d == perm[2]:
    #                 del mol.impropers[i]
    #                 match = True
    #                 break
    #         if match: break

    for perm in permutations([b, c, d], 3):
        key = '%i,%i,%i,%i' % (a, perm[0], perm[1], perm[2])
        if key in mol.impropers:
            del mol.impropers[key]
            break

    return True


def MolToPDBBlock(mol, confId=0):
    """Convert RDKit Mol object to PDB block.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        Target conformer ID. Default is ``0``.

    Returns
    -------
    list of str
        PDB records for the selected conformer.
    """

    coord = mol.GetConformer(confId).GetPositions()
    PDBBlock = ['TITLE    pdb written using RadonPy']
    conect = []
    serial = 0
    ter = 0
    chainid_pre = 1
    chainid_pdb_pre = ''

    for i, atom in enumerate(mol.GetAtoms()):
        serial += 1
        resinfo = atom.GetPDBResidueInfo()
        if resinfo is None: return None

        chainid_pdb = resinfo.GetChainId()
        chainid = atom.GetIntProp('mol_id')
        if chainid != chainid_pre:
            if chainid_pdb_pre:
                PDBBlock.append('TER   %5i      %3s %1s%4i%1s' % (serial, resname, chainid_pdb_pre, resnum, icode))
            else:
                PDBBlock.append('TER   %5i      %3s %1s%4i%1s' % (serial, resname, '*', resnum, icode))
            ter += 1
            serial += 1

        record = 'HETATM' if resinfo.GetIsHeteroAtom() else 'ATOM  '
        name = atom.GetProp('ff_type') if atom.HasProp('ff_type') else atom.GetSymbol()
        altLoc = resinfo.GetAltLoc()
        resname = resinfo.GetResidueName()
        resnum = resinfo.GetResidueNumber()
        icode = resinfo.GetInsertionCode()
        x = coord[i][0]
        y = coord[i][1]
        z = coord[i][2]
        occ = resinfo.GetOccupancy() if resinfo.GetOccupancy() else 1.0
        tempf = resinfo.GetTempFactor() if resinfo.GetTempFactor() else 0.0

        if chainid_pdb:
            line = '%-6s%5i %4s%1s%3s %1s%4i%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s' % (
                    record, serial, name, altLoc, resname, chainid_pdb, resnum, icode, x, y, z, occ, tempf, atom.GetSymbol())
        else:
            line = '%-6s%5i %4s%1s%3s %1s%4i%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s' % (
                    record, serial, name, altLoc, resname, '*', resnum, icode, x, y, z, occ, tempf, atom.GetSymbol())

        PDBBlock.append(line)

        chainid_pre = chainid
        chainid_pdb_pre = chainid_pdb

        if len(atom.GetNeighbors()) > 0:
            flag = False
            conect_line = 'CONECT%5i' % (serial)
            for na in atom.GetNeighbors():
                if atom.GetIdx() < na.GetIdx():
                    conect_line += '%5i' % (na.GetIdx()+1+ter)
                    flag = True
            if flag:
                conect.append(conect_line)

    PDBBlock.append('TER   %5i      %3s %1s%4i%1s' % (serial+1, resname, chainid_pre, resnum, icode))
    PDBBlock.extend(conect)
    PDBBlock.append('END')

    return PDBBlock


def MolToPDBFile(mol, filename, confId=0):
    """Convert RDKit Mol object to PDB file.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    filename : str
        Output pdb filename.
    confId : int
        Target conformer ID. Default is ``0``.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """

    mol = set_mol_id(mol)
    PDBBlock = MolToPDBBlock(mol, confId=confId)
    if PDBBlock is None: return False

    with open(filename, 'w') as fh:
        fh.write('\n'.join(PDBBlock)+'\n')
        fh.flush()
        if hasattr(os, 'fdatasync'):
            os.fdatasync(fh.fileno())
        else:
            os.fsync(fh.fileno())

    return True


def StructureFromXYZFile(filename):
    """Read atomic coordinates from XYZ trajectory text.

    Parameters
    ----------
    filename : str
        Path of the file.

    Returns
    -------
    list of list
        Parsed XYZ frames. Each atom record holds the element and its three
        Cartesian coordinates.
    """
    with open(filename, 'r') as fh:
        lines = [s.strip() for s in fh.readlines()]

    strucs = []
    struc = []
    t_flag = False
    n_flag = False
    n_atom = 0
    c_atom = 0
    for line in lines:
        if not n_flag:
            if line.isdecimal():
                n_atom = line
                n_flag = True
        elif not t_flag:
            t_flag = True
            continue
        else:
            c_atom += 1
            element, x, y, z = line.split()
            struc.append([element, x, y, z])
            if c_atom >= n_atom:
                strucs.append(struc)
                t_flag = False
                n_flag = False
                n_atom = 0
                c_atom = 0

    return strucs


def MolToExXYZBlock(mol, confId=0):

    """Format a conformer as an extended XYZ coordinate block.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    list of str
        Extended XYZ record lines for the selected conformer.
    """
    XYZBlock = Chem.MolToXYZBlock(mol, confId=confId)
    XYZBlock = XYZBlock.split('\n')
    if mol.GetConformer(confId).HasProp('cell_xhi'):
        conf = mol.GetConformer(confId)
        cell_line = 'Lattice=\"%.4f 0.0 0.0 0.0 %.4f 0.0 0.0 0.0 %.4f\"' % (
            conf.GetDoubleProp('cell_dx'), conf.GetDoubleProp('cell_dy'), conf.GetDoubleProp('cell_dz'))
        XYZBlock[1] = cell_line
    elif hasattr(mol, 'cell'):
        cell_line = 'Lattice=\"%.4f 0.0 0.0 0.0 %.4f 0.0 0.0 0.0 %.4f\"' % (mol.cell.dx, mol.cell.dy, mol.cell.dz)
        XYZBlock[1] = cell_line

    return XYZBlock


def MolToExXYZFile(mol, filename, confId=0):

    """Write a conformer in extended XYZ format.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    filename : str
        Path of the file.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    bool
        True after writing the output file, or False when the block could not
        be built.
    """
    XYZBlock = MolToExXYZBlock(mol, confId=confId)
    if XYZBlock is None: return False
    with open(filename, 'w') as fh:
        fh.write('\n'.join(XYZBlock)+'\n')
        fh.flush()
        if hasattr(os, 'fdatasync'):
            os.fdatasync(fh.fileno())
        else:
            os.fsync(fh.fileno())

    return True


def MolToJSON(mol, file, useRDKitExtensions=False):
    """Write a molecule and its associated RadonPy data as JSON.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    file : str or path-like
        File path used by the reader or writer.
    useRDKitExtensions : bool
        Enable use RDKit Extensions when true. Default is ``False``.
    """
    json_dict = MolToJSON_dict(mol, useRDKitExtensions=useRDKitExtensions)
    with open(file, mode='w') as f:
        json.dump(json_dict, f, indent=2)


def MolToJSON_dict(mol, useRDKitExtensions=False):
    """Encode a molecule and its RadonPy properties as a JSON-compatible mapping.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    useRDKitExtensions : bool
        Enable use RDKit Extensions when true. Default is ``False``.

    Returns
    -------
    dict
        RDKit JSON with RadonPy extensions for metadata, cell, and supported
        force-field records.
    """
    Chem.SanitizeMol(mol)
    if hasattr(Chem.rdMolInterchange, 'JSONWriteParameters'):
        params = Chem.rdMolInterchange.JSONWriteParameters()
        params.useRDKitExtensions = useRDKitExtensions
        json_str = Chem.rdMolInterchange.MolToJSON(mol, params=params)
    else:
        json_str = Chem.rdMolInterchange.MolToJSON(mol)
    json_dict = json.loads(json_str)
    
    radonpy_ext = {
        'name': 'radonpy_extention',
        "formatVersion": 1,
        'lib_version': __version__,
    }

    atom_prop = []
    for a in mol.GetAtoms():
        atom_data = {}
        # FF on atoms
        if a.HasProp('ff_type'):
            atom_data['ff_type'] = a.GetProp('ff_type')
        if a.HasProp('ff_epsilon'):
            atom_data['ff_epsilon'] = a.GetDoubleProp('ff_epsilon')
        if a.HasProp('ff_sigma'):
            atom_data['ff_sigma'] = a.GetDoubleProp('ff_sigma')

        # charge
        if a.HasProp('AtomicCharge'):
            atom_data['AtomicCharge'] = a.GetDoubleProp('AtomicCharge')
        if a.HasProp('RESP'):
            atom_data['RESP'] = a.GetDoubleProp('RESP')
        if a.HasProp('ESP'):
            atom_data['ESP'] = a.GetDoubleProp('ESP')
        if a.HasProp('Mulliken'):
            atom_data['Mulliken'] = a.GetDoubleProp('Mulliken')
        if a.HasProp('Lowdin'):
            atom_data['Lowdin'] = a.GetDoubleProp('Lowdin')
        if a.HasProp('_GasteigerCharge'):
            atom_data['_GasteigerCharge'] = a.GetProp('_GasteigerCharge')
    
        # velocity
        if a.HasProp('vx'):
            atom_data['vx'] = a.GetDoubleProp('vx')
            atom_data['vy'] = a.GetDoubleProp('vy')
            atom_data['vz'] = a.GetDoubleProp('vz')

        # crosslinking
        if a.HasProp('CL_remove'):
            atom_data['CL_remove'] = a.GetBoolProp('CL_remove')
        if a.HasProp('CL_react'):
            atom_data['CL_react'] = a.GetBoolProp('CL_react')

        # others
        atom_data['isotope'] = a.GetIsotope()
        if a.HasProp('mol_id'):
            atom_data['mol_id'] = a.GetIntProp('mol_id')

        # PDB
        resinfo = a.GetPDBResidueInfo()
        if resinfo is not None:
            atom_data['ResidueName'] = resinfo.GetResidueName()
            atom_data['ResidueNumber'] = resinfo.GetResidueNumber()

        atom_prop.append(atom_data)
    radonpy_ext['atoms'] = atom_prop


    bond_prop = []
    for b in mol.GetBonds():
        bond_data = {}
        # FF on bonds
        if b.HasProp('ff_type'):
            bond_data['ff_type'] = b.GetProp('ff_type')
        if b.HasProp('ff_k'):
            bond_data['ff_k'] = b.GetDoubleProp('ff_k')
        if b.HasProp('ff_r0'):
            bond_data['ff_r0'] = b.GetDoubleProp('ff_r0')

        # crosslinking
        if b.HasProp('CL_new_bond'):
            bond_data['CL_new_bond'] = b.GetBoolProp('CL_new_bond')

        # others
        if b.HasProp('new_bond'):
            bond_data['new_bond'] = b.GetBoolProp('new_bond')

        bond_prop.append(bond_data)
    radonpy_ext['bonds'] = bond_prop

 
    # angle
    if hasattr(mol, 'angles'):
        if len(mol.angles) > 0 and hasattr(mol.angles[list(mol.angles.keys())[0]], 'to_dict'):
            angle_prop = [ang.to_dict() for key, ang in mol.angles.items()]
            radonpy_ext['angles'] = angle_prop
        else:
            angle_prop = []
            for key, ang in mol.angles.items():
                dic = {
                    'a': int(ang.a),
                    'b': int(ang.b),
                    'c': int(ang.c),
                    'ff': {
                        'ff_type': str(ang.ff.type),
                        'k': float(ang.ff.k),
                        'theta0': float(ang.ff.theta0),
                    }
                }
                angle_prop.append(dic)
            radonpy_ext['angles'] = angle_prop
    else:
        angle_prop = []
    
    # dihedral
    if hasattr(mol, 'dihedrals'):
        if len(mol.dihedrals) > 0 and hasattr(mol.dihedrals[list(mol.dihedrals.keys())[0]], 'to_dict'):
            dihedral_prop = [dih.to_dict() for key, dih in mol.dihedrals.items()]
            radonpy_ext['dihedrals'] = dihedral_prop
        else:
            dihedral_prop = []
            for key, dih in mol.dihedrals.items():
                dic = {
                    'a': int(dih.a),
                    'b': int(dih.b),
                    'c': int(dih.c),
                    'd': int(dih.d),
                    'ff': {
                        'ff_type': str(dih.ff.type),
                        'k': list([float(x) for x in dih.ff.k]),
                        'd0': list([float(x) for x in dih.ff.d0]),
                        'm': int(dih.ff.m),
                        'n': list([int(x) for x in dih.ff.n]),
                    }
                }
                dihedral_prop.append(dic)
            radonpy_ext['dihedrals'] = dihedral_prop
    else:
        dihedral_prop = []

    # improper
    if hasattr(mol, 'impropers'):
        if len(mol.impropers) > 0 and hasattr(mol.impropers[list(mol.impropers.keys())[0]], 'to_dict'):
            improper_prop = [imp.to_dict() for key, imp in mol.impropers.items()]
            radonpy_ext['impropers'] = improper_prop
        else:
            improper_prop = []
            for key, imp in mol.impropers.items():
                dic = {
                    'a': int(imp.a),
                    'b': int(imp.b),
                    'c': int(imp.c),
                    'd': int(imp.d),
                    'ff': {
                        'ff_type': str(imp.ff.type),
                        'k': float(imp.ff.k),
                        'd0': int(imp.ff.d0),
                        'n': int(imp.ff.n),
                    }
                }
                improper_prop.append(dic)
            radonpy_ext['impropers'] = improper_prop
    else:
        improper_prop = []

    # cell
    if hasattr(mol, 'cell'):
        if hasattr(mol.cell, 'to_dict'):
            cell_prop = mol.cell.to_dict()
            radonpy_ext['cell'] = cell_prop
        else:
            cell_prop = {
                'xhi': float(mol.cell.xhi),
                'xlo': float(mol.cell.xlo),
                'yhi': float(mol.cell.yhi),
                'ylo': float(mol.cell.ylo),
                'zhi': float(mol.cell.zhi),
                'zlo': float(mol.cell.zlo),
            }

    json_dict['molecules'][0]['extensions'].append(radonpy_ext)

    return json_dict


def JSONToMol(file):
    """Read a molecule and its associated RadonPy data from a JSON file.

    Parameters
    ----------
    file : str or path-like
        File path used by the reader or writer.

    Returns
    -------
    rdkit.Chem.Mol
        Resulting molecular structure.
    """
    with open(file, mode='r') as f:
        json_dict = json.load(f)
    mol = JSONToMol_dict(json_dict)
    return mol


def JSONToMol_str(json_str):
    """Deserialize a molecule from RadonPy JSON text.

    Parameters
    ----------
    json_str : str
        Text in RadonPy's molecule JSON format.

    Returns
    -------
    rdkit.Chem.Mol
        Resulting molecular structure.
    """
    json_dict = json.loads(json_str)
    mol = JSONToMol_dict(json_dict)
    return mol


def JSONToMol_dict(json_dict):
    """Rebuild an RDKit molecule and its RadonPy properties from a mapping.

    Parameters
    ----------
    json_dict : dict
        Mapping produced by the RadonPy molecule JSON writer.

    Returns
    -------
    rdkit.Chem.Mol
        Restored molecule.
    """
    radonpy_ext = None
    for ext in json_dict['molecules'][0]['extensions']:
        if 'name' in ext and ext['name'] == 'radonpy_extention':
            radonpy_ext = ext
    if radonpy_ext is None:
        radon_print('RadonPy extention data was not found in JSON file.', level=3)

    # Avoiding bug in RDKit
    for b in json_dict['molecules'][0]['bonds']:
        if 'stereo' in b and 'stereoAtoms' not in b:
            b['stereo'] = 'either'

    mol = Chem.rdMolInterchange.JSONToMols(json.dumps(json_dict))[0]
    Chem.SanitizeMol(mol)

    if not mol.HasProp('pair_style'):
        radon_print('pair_style is missing. Assuming lj for pair_style.', level=2)
        mol.SetProp('pair_style', 'lj')
    for i, a in enumerate(mol.GetAtoms()):
        atom_data = radonpy_ext['atoms'][i]

        # FF on atoms
        if 'ff_type' in atom_data:
            a.SetProp('ff_type', str(atom_data['ff_type']))
        if 'ff_epsilon' in atom_data:
            a.SetDoubleProp('ff_epsilon', float(atom_data['ff_epsilon']))
        if 'ff_sigma' in atom_data:
            a.SetDoubleProp('ff_sigma', float(atom_data['ff_sigma']))

        # charge
        if 'AtomicCharge' in atom_data:
            a.SetDoubleProp('AtomicCharge', float(atom_data['AtomicCharge']))
        if 'RESP' in atom_data:
            a.SetDoubleProp('RESP', float(atom_data['RESP']))
        if 'ESP' in atom_data:
            a.SetDoubleProp('ESP', float(atom_data['ESP']))
        if 'Mulliken' in atom_data:
            a.SetDoubleProp('Mulliken', float(atom_data['Mulliken']))
        if 'Lowdin' in atom_data:
            a.SetDoubleProp('Lowdin', float(atom_data['Lowdin']))
        if '_GasteigerCharge' in atom_data:
            a.SetProp('_GasteigerCharge', str(atom_data['_GasteigerCharge']))
    
        # velocity
        if 'vx' in atom_data:
            a.SetDoubleProp('vx', float(atom_data['vx']))
            a.SetDoubleProp('vy', float(atom_data['vy']))
            a.SetDoubleProp('vz', float(atom_data['vz']))

        # crosslinking
        if 'CL_remove' in atom_data:
            a.SetBoolProp('CL_remove', bool(atom_data['CL_remove']))
        if 'CL_react' in atom_data:
            a.SetBoolProp('CL_react', bool(atom_data['CL_react']))

        # others
        a.SetIsotope(int(atom_data['isotope']))
        if 'mol_id' in atom_data:
            a.SetIntProp('mol_id', int(atom_data['mol_id']))

        # PDB
        atom_name = str(atom_data['ff_type']) if 'ff_type' in atom_data else a.GetSymbol()
        if 'ResidueName' in atom_data and 'ResidueNumber' in atom_data:
            a.SetMonomerInfo(
                Chem.AtomPDBResidueInfo(
                    atom_name,
                    residueName=atom_data['ResidueName'],
                    residueNumber=atom_data['ResidueNumber'],
                    isHeteroAtom=False
                )
            )


    if not mol.HasProp('bond_style'):
        radon_print('bond_style is missing. Assuming harmonic for bond_style.', level=2)
        mol.SetProp('bond_style', 'harmonic')
    for i, b in enumerate(mol.GetBonds()):
        bond_data = radonpy_ext['bonds'][i]

        # FF on bonds
        if 'ff_type' in bond_data:
            b.SetProp('ff_type', str(bond_data['ff_type']))
        if 'ff_k' in bond_data:
            b.SetDoubleProp('ff_k', float(bond_data['ff_k']))
        if 'ff_r0' in bond_data:
            b.SetDoubleProp('ff_r0', float(bond_data['ff_r0']))

        # crosslinking
        if 'CL_new_bond' in bond_data:
            b.SetBoolProp('CL_new_bond', bool(bond_data['CL_new_bond']))

        # others
        if 'new_bond' in bond_data:
            b.SetBoolProp('new_bond', bool(bond_data['new_bond']))

    if not mol.HasProp('angle_style'):
        radon_print('angle_style is missing. Assuming harmonic for angle_style.', level=2)
        mol.SetProp('angle_style', 'harmonic')
    if 'angles' in radonpy_ext:
        if mol.GetProp('angle_style') == 'harmonic':
            angle_class = ff_class.Angle_harmonic
        else:
            radon_print('angle_style %s is not available.' % mol.GetProp('angle_style'), level=3)

        angle_prop = {}
        for ang in radonpy_ext['angles']:
            key = '%i,%i,%i' % (int(ang['a']), int(ang['b']), int(ang['c']))
            angle_prop[key] = Angle(
                a = int(ang['a']),
                b = int(ang['b']),
                c = int(ang['c']),
                ff = angle_class(**ang['ff'])
            )
        setattr(mol, 'angles', angle_prop)


    if not mol.HasProp('dihedral_style'):
        radon_print('dihedral_style is missing. Assuming fourier for dihedral_style.', level=2)
        mol.SetProp('dihedral_style', 'fourier')
    if 'dihedrals' in radonpy_ext:
        if mol.GetProp('dihedral_style') == 'fourier':
            dihedral_class = ff_class.Dihedral_fourier
        elif mol.GetProp('dihedral_style') == 'harmonic':
            dihedral_class = ff_class.Dihedral_harmonic
        else:
            radon_print('dihedral_style %s is not available.' % mol.GetProp('dihedral_style'), level=3)

        dihedral_prop = {}
        for dih in radonpy_ext['dihedrals']:
            key = '%i,%i,%i,%i' % (int(dih['a']), int(dih['b']), int(dih['c']), int(dih['d']))
            dihedral_prop[key] = Dihedral(
                a = int(dih['a']),
                b = int(dih['b']),
                c = int(dih['c']),
                d = int(dih['d']),
                ff = dihedral_class(**dih['ff'])
            )
        setattr(mol, 'dihedrals', dihedral_prop)


    if not mol.HasProp('improper_style'):
        radon_print('improper_style is missing. Assuming cvff for improper_style.', level=2)
        mol.SetProp('improper_style', 'cvff')
    if 'impropers' in radonpy_ext:
        if mol.GetProp('improper_style') == 'cvff':
            improper_class = ff_class.Improper_cvff
        elif mol.GetProp('improper_style') == 'umbrella':
            improper_class = ff_class.Improper_umbrella
        else:
            radon_print('improper_style %s is not available.' % mol.GetProp('improper_style'), level=3)

        improper_prop = {}
        for imp in radonpy_ext['impropers']:
            key = '%i,%i,%i,%i' % (int(imp['a']), int(imp['b']), int(imp['c']), int(imp['d']))
            improper_prop[key] = Improper(
                a = int(imp['a']),
                b = int(imp['b']),
                c = int(imp['c']),
                d = int(imp['d']),
                ff = improper_class(**imp['ff'])
            )
        setattr(mol, 'impropers', improper_prop)


    # cell
    if 'cell' in radonpy_ext and 'xhi' in radonpy_ext['cell']:
        cell_prop = Cell(**radonpy_ext['cell'])
        setattr(mol, 'cell', cell_prop)

    return mol


def picklable(mol=None):
    """Enable RDKit property serialization for pickling.

    Parameters
    ----------
    mol : rdkit.Chem.Mol or None
        Molecule on which to operate. Default is ``None``.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    return mol


def restore_picklable(mol=None):
    # Backward campatibility
    """Restore picklable.

    Parameters
    ----------
    mol : rdkit.Chem.Mol or None
        Molecule on which to operate. Default is ``None``.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """
    return mol


def pickle_dump(mol, path):
    """Serialize a molecule with its properties to a pickle file.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    path : str or path-like
        Filesystem path.
    """
    Chem.SanitizeMol(mol)
    mol = picklable(mol)
    with open(path, mode='wb') as f:
        pickle.dump(mol, f)


def pickle_load(path):
    """Load a molecule from a pickle file.

    Parameters
    ----------
    path : str or path-like
        Filesystem path.

    Returns
    -------
    rdkit.Chem.Mol
        Resulting molecular structure.
    """
    try:
        with open(path, mode='rb') as f:
            mol = pickle.load(f)
    except Exception as e:
        radon_print('Cannot load pickle file %s. %s' % (path, e), level=2)
        return None

    # Backward campatibility from version 0.2 to 1.0
    if hasattr(mol, 'angles'):
        if type(mol.angles) == list:
            mol.angles = {'%i,%i,%i' % (ang.a, ang.b, ang.c): ang for ang in mol.angles}

    if hasattr(mol, 'dihedrals'):
        if type(mol.dihedrals) == list:
            mol.dihedrals = {'%i,%i,%i,%i' % (dih.a, dih.b, dih.c, dih.d): dih for dih in mol.dihedrals}

    if hasattr(mol, 'impropers'):
        if type(mol.impropers) == list:
            mol.impropers = {'%i,%i,%i,%i' % (imp.a, imp.b, imp.c, imp.d): imp for imp in mol.impropers}

    return mol


def deepcopy_mol(mol):
    """Create an independent copy of an RDKit molecule and its RadonPy metadata.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.

    Returns
    -------
    rdkit.Chem.Mol
        Deep copy of the input molecule.
    """
    mol = picklable(mol)
    copy_mol = deepcopy(mol)

    return copy_mol


def cpu_count():
    """Report the number of available CPU slots.

    Returns
    -------
    int
        Logical CPU count determined for the current execution environment.
    """
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError as e:
        cpu_count = psutil.cpu_count(logical=False)
        if cpu_count is None:
            cpu_count = psutil.cpu_count(logical=True)

    return cpu_count


def tqdm_stub(it, **kwargs):
    """Pass an iterable through when no progress-bar implementation is used.

    Parameters
    ----------
    it : iterable
        Iterable used by the caller.
    **kwargs : dict
        Accepted by the signature and unused in this implementation.

    Returns
    -------
    iterable
        The input iterable.
    """
    return it


def star2h(smiles):
    """Encode wildcard linkers as isotope-labeled hydrogen in SMILES.

    Parameters
    ----------
    smiles : str
        SMILES representation of the input structure.

    Returns
    -------
    str
        SMILES with converted linker tokens.
    """
    smiles = smiles.replace('[*]', '[3H]')
    smiles = re.sub(r'\[([0-9]+)\*\]', lambda m: '[%iH]' % int(int(m.groups()[0])+2), smiles)
    smiles = smiles.replace('*', '[3H]')
    smiles = smiles.replace('[X]', '[65535H]')
    smiles = smiles.replace('[LP-]', '[65534H-]')
    return smiles


def h2star(smiles):
    """Convert isotope-labeled linker hydrogens back to wildcards.

    Parameters
    ----------
    smiles : str
        SMILES representation of the input structure.

    Returns
    -------
    str
        SMILES with converted wildcard tokens.
    """
    smiles = smiles.replace('[65534H-]', '[LP-]')
    smiles = smiles.replace('[65535H]', '[X]')
    smiles = smiles.replace('[3H]', '*')
    smiles = re.sub(
        r'\[([0-9]+)H\]',
        lambda m: '[%i*]' % int(int(m.groups()[0])-2) if int(int(m.groups()[0])) >= 3 else '[%iH]' % int(int(m.groups()[0])),
        smiles)
    return smiles


def mol_from_smiles(smiles, coord=True, version=3, ez='E', chiral='S', stereochemistry_control=True, sanitize=True):

    """Build an RDKit molecule from SMILES with optional geometry and
    stereochemistry.

    Parameters
    ----------
    smiles : str
        SMILES representation of the input structure.
    coord : array_like
        Cartesian coordinates. Default is ``True``.
    version : int
        Embedding procedure selector. Default is ``3``.
    ez : {'E', 'Z'}
        Requested configuration at eligible double bonds. Default is ``'E'``.
    chiral : {'R', 'S'}
        Requested configuration at eligible stereocenters. Default is ``'S'``.
    stereochemistry_control : bool
        Enable stereochemistry control when true. Default is ``True``.
    sanitize : bool
        Enable sanitize when true. Default is ``True``.

    Returns
    -------
    rdkit.Chem.Mol or None
        Molecule after the operation. None when no molecule is produced.
    """
    smi = star2h(smiles)
    l = re.findall(r'\[([0-9]+)H\]', smi)
    labels = [int(x) for x in l if int(x) >= 3]
    if len(labels) > 0:
        n_conn = smi.count('[%iH]' % min(labels))
    else:
        n_conn = 0

    if version == 3:
        etkdg = AllChem.ETKDGv3()
    elif version == 2:
        etkdg = AllChem.ETKDGv2()
    else:
        etkdg = AllChem.ETKDG()
    etkdg.enforceChirality=True
    etkdg.useRandomCoords = False
    if hasattr(etkdg, 'maxIterations'):
        etkdg.maxIterations = 100
    elif hasattr(etkdg, 'maxAttempts'):
        etkdg.maxAttempts = 100
    else:
        radon_print('The installed RDKit version is not supported.', level=3)

    try:
        if sanitize:
            mol = Chem.MolFromSmiles(smi)
            mol = Chem.AddHs(mol)
        else:
            mol = Chem.MolFromSmiles(smi, sanitize=False)
    except Exception as e:
        radon_print('Cannot transform to RDKit Mol object from %s' % smiles, level=3)
        return None

    if stereochemistry_control:
        ### cis/trans and chirality control
        Chem.AssignStereochemistry(mol)

        # Get polymer backbone
        backbone_atoms = []
        backbone_bonds = []
        backbone_dih = []

        if n_conn == 2:
            link_idx = []
            for atom in mol.GetAtoms():
                if atom.GetSymbol() == "H" and atom.GetIsotope() >= 3:
                    link_idx.append(atom.GetIdx())
            backbone_atoms = Chem.GetShortestPath(mol, link_idx[0], link_idx[1])

            for i in range(len(backbone_atoms)-1):
                bond = mol.GetBondBetweenAtoms(backbone_atoms[i], backbone_atoms[i+1])
                backbone_bonds.append(bond.GetIdx())
                if bond.GetBondTypeAsDouble() == 2 and str(bond.GetStereo()) == 'STEREONONE' and not bond.IsInRing():
                    backbone_dih.append((backbone_atoms[i-1], backbone_atoms[i], backbone_atoms[i+1], backbone_atoms[i+2]))

        # List of unspecified double bonds (except for bonds in polymer backbone and a ring structure)
        db_list = []
        for bond in mol.GetBonds():
            if bond.GetBondTypeAsDouble() == 2 and str(bond.GetStereo()) == 'STEREONONE' and not bond.IsInRing():
                if n_conn == 2 and bond.GetIdx() in backbone_bonds:
                    continue
                else:
                    db_list.append(bond.GetIdx())

        # Enumerate stereo isomers
        opts = StereoEnumerationOptions(unique=True, tryEmbedding=True)
        isomers = tuple(EnumerateStereoisomers(mol, options=opts))

        if len(isomers) > 1:
            radon_print('%i candidates of stereoisomers were generated.' % len(isomers))
            chiral_num_max = 0
            
            for isomer in isomers:
                ez_flag = False
                chiral_flag = 0

                Chem.AssignStereochemistry(isomer)

                # Contorol unspecified double bonds (except for bonds in polymer backbone and a ring structure)
                ez_list = []
                for idx in db_list:
                    bond = isomer.GetBondWithIdx(idx)
                    if str(bond.GetStereo()) == 'STEREOANY' or str(bond.GetStereo()) == 'STEREONONE':
                        continue
                    elif ez == 'E' and (str(bond.GetStereo()) == 'STEREOE' or str(bond.GetStereo()) == 'STEREOTRANS'):
                        ez_list.append(True)
                    elif ez == 'Z' and (str(bond.GetStereo()) == 'STEREOZ' or str(bond.GetStereo()) == 'STEREOCIS'):
                        ez_list.append(True)
                    else:
                        ez_list.append(False)

                if len(ez_list) > 0:
                    ez_flag = np.all(np.array(ez_list))
                else:
                    ez_flag = True

                # Contorol unspecified chirality
                chiral_list = np.array(Chem.FindMolChiralCenters(isomer))
                if len(chiral_list) > 0:
                    chiral_centers = chiral_list[:, 0]

                    chirality = chiral_list[:, 1]
                    chiral_num = np.count_nonzero(chirality == chiral)
                    if chiral_num == len(chiral_list):
                        chiral_num_max = chiral_num
                        chiral_flag = 2
                    elif chiral_num > chiral_num_max:
                        chiral_num_max = chiral_num
                        chiral_flag = 1
                else:
                    chiral_flag = 2

                if ez_flag and chiral_flag:
                    mol = isomer
                    if chiral_flag == 2:
                        break

    # Generate 3D coordinates
    if coord:
        try:
            enbed_res = AllChem.EmbedMolecule(mol, etkdg)
        except Exception as e:
            radon_print('Cannot generate 3D coordinate of %s' % smiles, level=3)
            return None
        if enbed_res == -1:
            etkdg.useRandomCoords = True
            try:
                enbed_res = AllChem.EmbedMolecule(mol, etkdg)
            except Exception as e:
                radon_print('Cannot generate 3D coordinate of %s' % smiles, level=3)
                return None
            if enbed_res == -1:
                radon_print('Cannot generate 3D coordinate of %s' % smiles, level=3)
                return None

    # Dihedral angles of unspecified double bonds in a polymer backbone are modified to 180 degree.
    if stereochemistry_control:
        if len(backbone_dih) > 0:
            for dih_idx in backbone_dih:
                Chem.rdMolTransforms.SetDihedralDeg(mol.GetConformer(0), dih_idx[0], dih_idx[1], dih_idx[2], dih_idx[3], 180.0)

                for na in mol.GetAtomWithIdx(dih_idx[2]).GetNeighbors():
                    na_idx = na.GetIdx()
                    if na_idx != dih_idx[1] and na_idx != dih_idx[3]:
                        break
                Chem.rdMolTransforms.SetDihedralDeg(mol.GetConformer(0), dih_idx[0], dih_idx[1], dih_idx[2], na_idx, 0.0)

    return mol

def mol_from_pdb(pdb_file, charge=False, proximityBonding=True):

    """Read a PDB structure into an RDKit molecule.

    Parameters
    ----------
    pdb_file : str or None
        Path used for PDB file.
    charge : bool
        Enable charge when true. Default is ``False``.
    proximityBonding : bool
        Enable proximity Bonding when true. Default is ``True``.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule after the operation.
    """
    mol = Chem.MolFromPDBFile(pdb_file, removeHs=False, proximityBonding=proximityBonding)

    # read charges
    if charge:
        charges = []
        lines = []
        try:
            f = open(pdb_file, 'r')
            lines = f.readlines()
            f.close()
        except:
            f.close()
            print("ERROR: Failed to read " + pdb_file)
            sys.exit()

        try:
            for i, line in enumerate(lines):
                if line[:4] == 'ATOM':
                    q = float(line[80:].strip())
                    charges.append(q)
                    continue
        except:
            print("ERROR: Failed to read charges from " + pdb_file)
            sys.exit()

        natom = mol.GetNumAtoms()
        if natom != len(charges):
            print("ERROR: Failed to read charges from " + pdb_file)

        for i, atom in enumerate(mol.GetAtoms()):
            atom.SetDoubleProp('AtomicCharge', charges[i])

    natom = mol.GetNumAtoms()
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetProp('ff_type', atom.GetPDBResidueInfo().GetName().replace(' ', ''))
        atom.SetBoolProp('terminal', i == 0 or i == natom - 1)
        
    return mol

def is_in_ring(ab, max_size=10):

    """Test for in ring.

    Parameters
    ----------
    ab : rdkit.Chem.Atom or rdkit.Chem.Bond
        Object whose ring membership is queried.
    max_size : int
        Largest ring size to check. Default is ``10``.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """
    for i in range(3, max_size+1):
        if ab.IsInRingSize(int(i)):
            return True
    return False


def picklable_const():
    """Collect values of process settings for distribution to spawned workers.

    Returns
    -------
    dict
        Picklable settings keyed by their names in ``core.const``.
    """
    c = {}
    for v in dir(const):
        if v.count('__') != 2 and v != 'os':
            c[v] = getattr(const, v)
    return c


def restore_const(c):
    """Restore RadonPy process settings from a saved mapping.

    Parameters
    ----------
    c : dict
        Settings produced by ``picklable_const``.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """
    for k, v in c.items():
        setattr(const, k, v)
    return True

