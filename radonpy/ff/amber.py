#  Copyright (c) 2024. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# ff.amber module
# ******************************************************************************

"""Assign AMBER force-field parameters from AmberTools LEaP data."""
import numpy as np
import os
import json
from itertools import permutations
from rdkit import Chem
from ..core import calc, utils
from . import ff_class, leap
import subprocess
import sys

__version__ = '1.0b1'


class AMBER():
    """Assign AMBER parameters by translating an AmberTools LEaP topology.

    amber.AMBER() class

    Forcefield object with typing rules for Amber model.

    Parameters
    ----------
    db_file : str or None
        Parameter database path. None selects the bundled database. Default is
        ``None``.
    work_dir : str or None
        Directory for working files. Default is ``None``.

    Attributes
    ----------
    ff_name: amber
    pair_style: lj
    bond_style: harmonic
    angle_style: harmonic
    dihedral_style: fourier
    improper_style: cvff
    """

    def __init__(self, db_file=None, work_dir=None):
        """Initialize AMBER. See the class docstring for parameters."""
        self.name = 'amber'
        self.pair_style = 'lj'
        self.bond_style = 'harmonic'
        self.angle_style = 'harmonic'
        self.dihedral_style = 'fourier'
        self.improper_style = 'cvff'
        self.work_dir = work_dir

    def ff_assign(self, mol, charge=None, retryMDL=True, useMDL=True):
        """Assign force-field properties on the molecule in place.

        AMBER force field assignment for RDkit Mol object

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        charge : str or None
            Optional charge model passed to the charge assignment routine.
            Default is ``None``.
        retryMDL : bool
            Retry assignment using MDL aromaticity model if default aromaticity
            model is failure.
        useMDL : bool
            Assignment using MDL aromaticity model. Default is ``True``.

        Returns
        -------
        bool
            Whether the parameter assignment succeeded.
        """

        if useMDL:
            Chem.rdmolops.Kekulize(mol, clearAromaticFlags=True)
            Chem.rdmolops.SetAromaticity(mol, model=Chem.rdmolops.AromaticityModel.AROMATICITY_MDL)

        mol.SetProp('ff_name', str(self.name))

        lmp = leap.LEaP_FF_LAMMPS()
        lmp.assign(mol, self.work_dir, 'leaprc.protein.ff19SB')
        
        if charge == "lmp":
            for i, q in enumerate(lmp.charges):
                mol.GetAtomWithIdx(i).SetDoubleProp('AtomicCharge', q)

        result = self.assign_ptypes(mol, lmp.atoms, lmp.atom_type_names,
                                    lmp.pair_coeffs)
        if result: result = self.assign_btypes(mol, lmp.bonds, lmp.bond_coeffs)
        if result: result = self.assign_atypes(mol, lmp.angles, lmp.angle_coeffs)
        if result: result = self.assign_dtypes(mol, lmp.dihedrals)
        if result: result = self.assign_itypes(mol)
        if result: result = self.assign_ctypes(mol, lmp.cmap_params, lmp.cmaps)
        if result and charge is not None: result = calc.assign_charges(mol, charge=charge)

        return result


    def assign_ptypes(self, mol, atoms, atypenames, pair_coeffs):
        """Assign nonbonded atom types.

        AMBER specific particle typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        atoms : sequence
            Topology atom records in source order.
        atypenames : sequence of str
            Atom type names from the source topology.
        pair_coeffs : sequence
            Coefficient records for nonbonded types.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('pair_style', self.pair_style)
        
        for i, p in enumerate(mol.GetAtoms()):
            it = atoms[i][0]
            self.set_ptype(p, atypenames[it], pair_coeffs[it])

        return result_flag

    def set_ptype(self, p, pt, pair_coeff):
        """Set ptype.

        Parameters
        ----------
        p : rdkit.Chem.Atom
            Atom being typed.
        pt : str
            Atom force-field type.
        pair_coeff : sequence of float
            Lennard-Jones coefficient record read during typing.

        Returns
        -------
        bool
            Whether the nonbonded atom properties were successfully assigned.
        """
        p.SetProp('ff_type', pt)
        p.SetDoubleProp('ff_epsilon', pair_coeff[0])
        p.SetDoubleProp('ff_sigma', pair_coeff[1])

        return p
        
        
    def assign_btypes(self, mol, bonds, bond_coeffs):
        """Assign bond types.

        AMBER specific bond typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        bonds : sequence
            Connectivity records from the source topology.
        bond_coeffs : sequence
            Coefficient records for bond types.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('bond_style', self.bond_style)

        for i, b in enumerate(mol.GetBonds()):
            a1 = b.GetBeginAtom()
            a2 = b.GetEndAtom()
            ba = a1.GetProp('ff_type')
            bb = a2.GetProp('ff_type')

            i1 = a1.GetIdx()
            i2 = a2.GetIdx()

            for bond in bonds:
                it = bond[0]
                if ((bond[1] == i1 and bond[2] == i2) or 
                    (bond[1] == i2 and bond[2] == i1)):
                    coeff = bond_coeffs[it]
                    bt = '%s,%s,%f,%f' % (ba, bb, coeff[0], coeff[1])
                    self.set_btype(b, bt, coeff)
        
        return result_flag
    

    def set_btype(self, b, bt, bond_coeff):

        """Set btype.

        Parameters
        ----------
        b : rdkit.Chem.Bond
            RDKit bond being typed.
        bt : str
            Bond force-field type.
        bond_coeff : sequence of float
            Bond coefficient record read during typing.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        b.SetProp('ff_type', bt)
        b.SetDoubleProp('ff_k', bond_coeff[0])
        b.SetDoubleProp('ff_r0', bond_coeff[1])

        return True
        

    def assign_atypes(self, mol, angles, angle_coeffs):
        """Assign angle terms.

        AMBER specific angle typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        angles : sequence
            Angle records from the source topology.
        angle_coeffs : sequence
            Coefficient records for angle types.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('angle_style', self.angle_style)
        setattr(mol, 'angles', {})
        
        for angle in angles:
            at = angle[0]
            i0 = angle[1]
            i1 = angle[2]
            i2 = angle[3]

            p0 = mol.GetAtomWithIdx(i0)
            p1 = mol.GetAtomWithIdx(i1)
            p2 = mol.GetAtomWithIdx(i2)
            
            coeff = angle_coeffs[at]

            pt0 = p0.GetProp('ff_type')
            pt1 = p1.GetProp('ff_type')
            pt2 = p2.GetProp('ff_type')
            at = '%s,%s,%s,%f,%f' % (pt0, pt1, pt2, coeff[0], coeff[1])
            
            result = self.set_atype(mol, i0, i1, i2, at, coeff)
            if not result:
                result_flag = False
            
        return result_flag

    def set_atype(self, mol, a, b, c, at, coeff):
            
        """Set atype.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        a : int
            Zero-based index of atom a in the interaction.
        b : int
            Zero-based index of atom b in the interaction.
        c : int
            Zero-based index of atom c in the interaction.
        at : str
            Angle force-field type.
        coeff : object
            Parameters for the selected force-field interaction.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        angle = utils.Angle(
            a=a, b=b, c=c,
            ff=ff_class.Angle_harmonic(
                ff_type=at,
                k=coeff[0],
                theta0=coeff[1]
            )
        )
        
        key = '%i,%i,%i' % (a, b, c)
        mol.angles[key] = angle
        
        return True

    def assign_dtypes(self, mol, dihedrals):
        """Assign torsion terms.

        AMBER specific dihedral typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        dihedrals : sequence
            Dihedral records from the source topology.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('dihedral_style', self.dihedral_style)
        setattr(mol, 'dihedrals', {})

        dih_dict = {}
        
        for d in dihedrals:
            i0 = d[0]
            i1 = d[1]
            i2 = d[2]
            i3 = d[3]
            key = '%i,%i,%i,%i' % (i0, i1, i2, i3)

            if key in dih_dict:
                dih_dict[key].append(d)
            else:
                dih_dict[key] = [d]

        for key, dih_list in dih_dict.items():
            d = dih_list[0]
            i0 = d[0]
            i1 = d[1]
            i2 = d[2]
            i3 = d[3]

            p0 = mol.GetAtomWithIdx(i0)
            p1 = mol.GetAtomWithIdx(i1)
            p2 = mol.GetAtomWithIdx(i2)
            p3 = mol.GetAtomWithIdx(i3)
            
            p0t = p0.GetProp('ff_type')
            p1t = p1.GetProp('ff_type')
            p2t = p2.GetProp('ff_type')
            p3t = p3.GetProp('ff_type')
            dt = '%s,%s,%s,%s' % (p0t, p1t, p2t, p3t)
            for d in dih_list:
                dt += ',%f,%f,%f' % (d[4], d[5], d[6])
            
            result = self.set_dtype(mol, i0, i1, i2, i3, dt, dih_list)
            if not result:
                result_flag = False
                
        return result_flag


    def set_dtype(self, mol, a, b, c, d, dt, dih_list):

        """Set dtype.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        a : int
            Zero-based index of atom a in the interaction.
        b : int
            Zero-based index of atom b in the interaction.
        c : int
            Zero-based index of atom c in the interaction.
        d : int
            Zero-based index of atom d in the interaction.
        dt : str
            Dihedral force-field type.
        dih_list : sequence
            Fourier term records for the selected dihedral type.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        key = '%i,%i,%i,%i' % (a, b, c, d)
        m  = len(dih_list)
        d0 = [ d[4] for d in dih_list ]
        k  = [ d[5] for d in dih_list ]
        n  = [ d[6] for d in dih_list ]
        
        ff=ff_class.Dihedral_fourier(
            ff_type=dt,
            k=k,
            d0=d0,
            m=m,
            n=n,
        )
        dihedral = utils.Dihedral(a=a, b=b, c=c, d=d, ff=ff)
        mol.dihedrals[key] = dihedral
        
        return True

    def assign_itypes(self, mol):
        """Assign improper terms.

        AMBER specific improper typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        mol.SetProp('improper_style', self.improper_style)
        setattr(mol, 'impropers', {})
        
        return True            

    def assign_ctypes(self, mol, cmap_params, cmaps):
        """Assign CMAP terms.

        AMBER specific dihedral typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        cmap_params : sequence
            CMAP coefficient tables from the source topology.
        cmaps : sequence
            Atom and type records for CMAP interactions.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        setattr(mol, 'cmaps', {})

        for cmap in cmaps:
            ic = cmap[0]
            i0 = cmap[1][0]
            i1 = cmap[1][1]
            i2 = cmap[1][2]
            i3 = cmap[1][3]
            i4 = cmap[1][4]
            
            ct = cmap_params[ic][0]
            prm = cmap_params[ic][1]

            result = self.set_ctype(mol, i0, i1, i2, i3, i4, ct, prm)
            if not result:
                result_flag = False
                
        return result_flag

    def set_ctype(self, mol, a, b, c, d, e, ct, prm):

        """Set ctype.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        a : int
            Zero-based index of atom a in the interaction.
        b : int
            Zero-based index of atom b in the interaction.
        c : int
            Zero-based index of atom c in the interaction.
        d : int
            Zero-based index of atom d in the interaction.
        e : int
            Zero-based index of atom e in the interaction.
        ct : str
            CMAP force-field type.
        prm : sequence of float
            Coefficient values for the selected CMAP grid.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        key = '%i,%i,%i,%i,%i' % (a, b, c, d, e)
        
        ff=ff_class.CMAP_24(
            ff_type=ct,
            prm=prm,
        )
        cmap = utils.CMAP(a=a, b=b, c=c, d=d, e=e, ff=ff)
        mol.cmaps[key] = cmap
        
        return True

    def load_ff_json(self, json_file):
        """Read the parameter tables from a force-field JSON database.

        Parameters
        ----------
        json_file : str
            Path to the force-field parameter JSON file.

        Returns
        -------
        Container
            Force-field parameter tables indexed by type.
        """
        with open(json_file) as f:
            j = json.loads(f.read())

        ff = self.Container()
        ff.pt = {}
        ff.bt = {}
        ff.at = {}
        ff.dt = {}
        ff.it = {}

        ff.ff_name = j.get('ff_name')
        ff.ff_class = j.get('ff_class')
        ff.pair_style = j.get('pair_style')
        ff.bond_style = j.get('bond_style')
        ff.angle_style = j.get('angle_style')
        ff.dihedral_style = j.get('dihedral_style')
        ff.improper_style = j.get('improper_style')
        
        for pt in j.get('particle_types'):
            pt_obj = self.Container()
            for key in pt.keys():
                setattr(pt_obj, key, pt[key])
            ff.pt[pt['name']] = pt_obj
        
        for bt in j.get('bond_types'):
            bt_obj = self.Container()
            for key in bt.keys():
                setattr(bt_obj, key, bt[key])
            ff.bt[bt['name']] = bt_obj
            ff.bt[bt['rname']] = bt_obj
        
        for at in j.get('angle_types'):
            at_obj = self.Container()
            for key in at.keys():
                setattr(at_obj, key, at[key])
            ff.at[at['name']] = at_obj
            ff.at[at['rname']] = at_obj
        
        for dt in j.get('dihedral_types'):
            dt_obj = self.Container()
            for key in dt.keys():
                setattr(dt_obj, key, dt[key])
            ff.dt[dt['name']] = dt_obj
            ff.dt[dt['rname']] = dt_obj
        
        for it in j.get('improper_types'):
            it_obj = self.Container()
            for key in it.keys():
                setattr(it_obj, key, it[key])
            ff.it[it['name']] = it_obj
        
        return ff
            
    
    class Container(object):
        """Store force-field tables loaded from the parameter database."""
        pass


    ## Backward compatibility
    class Angle_ff():
        """Store coefficients for a harmonic angle term.

        Parameters
        ----------
        ff_type : str or None
            Force-field type identifier. Default is ``None``.
        k : float or None
            Harmonic angle stiffness. Default is ``None``.
        theta0 : float or None
            Reference angle in degrees. Default is ``None``.
        """
        def __init__(self, ff_type=None, k=None, theta0=None):
            """Initialize Angle_ff. See the class docstring for parameters."""
            self.type = ff_type
            self.k = k
            self.theta0 = theta0
            self.theta0_rad = theta0*(np.pi/180)

        def to_dict(self):
            """Serialize the stored fields to a dictionary.

            Returns
            -------
            dict
                Stored fields ``ff_type``, ``k``, ``theta0``.
            """
            dic = {
                'ff_type': str(self.type),
                'k': float(self.k),
                'theta0': float(self.theta0),
            }
            return dic
        
        
    class Dihedral_ff():
        """Store coefficients for a Fourier dihedral term.

        Parameters
        ----------
        ff_type : str or None
            Force-field type identifier. Default is ``None``.
        k : sequence of float
            Fourier amplitudes. Default is ``[]``.
        d0 : sequence of float
            Phase offsets in degrees. Default is ``[]``.
        m : int or None
            Number of Fourier terms. Default is ``None``.
        n : sequence of int
            Periodicities for the component terms. Default is ``[]``.
        """
        def __init__(self, ff_type=None, k=[], d0=[], m=None, n=[]):
            """Initialize Dihedral_ff. See the class docstring for parameters."""
            self.type = ff_type
            self.k = np.array(k)
            self.d0 = np.array(d0)
            self.d0_rad = np.array(d0)*(np.pi/180)
            self.m = m
            self.n = np.array(n)
        
        def to_dict(self):
            """Serialize the stored fields to a dictionary.

            Returns
            -------
            dict
                Stored fields ``ff_type``, ``k``, ``d0``, ``m``, ``n``.
            """
            dic = {
                'ff_type': str(self.type),
                'k': [float(x) for x in self.k],
                'd0': [float(x) for x in self.d0],
                'm': int(self.m),
                'n': [int(x) for x in self.n],
            }
            return dic

        
    class Improper_ff():
        """Store coefficients for a CVFF improper term.

        Parameters
        ----------
        ff_type : str or None
            Force-field type identifier. Default is ``None``.
        k : float or None
            Improper torsion energy amplitude. Default is ``None``.
        d0 : int
            Sign coefficient. Default is ``-1``.
        n : int or None
            Improper torsion periodicity. Default is ``None``.
        """
        def __init__(self, ff_type=None, k=None, d0=-1, n=None):
            """Initialize Improper_ff. See the class docstring for parameters."""
            self.type = ff_type
            self.k = k
            self.d0 = d0
            self.n = n
        
        def to_dict(self):
            """Serialize the stored fields to a dictionary.

            Returns
            -------
            dict
                Stored fields ``ff_type``, ``k``, ``d0``, ``n``.
            """
            dic = {
                'ff_type': str(self.type),
                'k': float(self.k),
                'd0': float(self.d0),
                'n': int(self.n),
            }
            return dic

