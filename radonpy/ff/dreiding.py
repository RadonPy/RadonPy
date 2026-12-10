#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.
#  Author: Teruki Tsurimoto @ Sekisui Chemical Co., Ltd.
# ******************************************************************************
# ff.dreiding module
# ******************************************************************************

"""Assign DREIDING atom types and bonded and nonbonded parameters."""
import numpy as np
import os
import json
from itertools import permutations
from rdkit import Chem
from ..core import calc, utils
from . import ff_class

__version__ = '1.0b2'


class Dreiding():
    """Assign DREIDING parameters to an RDKit molecule.

    Dreiding.Dreiding() class

    Forcefield object with typing rules for Dreiding model.
    By default reads data file in forcefields subdirectory.

    Parameters
    ----------
    db_file : str or None
        Parameter database path. None selects the bundled database. Default is
        ``None``.

    Attributes
    ----------
    ff_name: dreiding
    pair_style: lj
    bond_style: harmonic
    angle_style: harmonic
    dihedral_style: harmonic
    improper_style: umbrella
    ff_class: 1
    """
    def __init__(self, db_file=None):
        """Initialize Dreiding. See the class docstring for parameters."""
        if db_file is None:
            db_file = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'ff_dat', 'dreiding.json')
        self.param = self.load_ff_json(db_file)
        self.name = 'dreiding'
        self.pair_style = 'lj'
        self.bond_style = 'harmonic'
        self.angle_style = 'harmonic'
        self.dihedral_style = 'harmonic'
        self.improper_style = 'umbrella'
        self.ff_class = '1'
        self.param.c_c12 = 0.0
        self.param.c_c13 = 0.0
        self.param.c_c14 = 5/6
        self.param.lj_c12 = 0.0
        self.param.lj_c13 = 0.0
        self.param.lj_c14 = 0.5
        self.max_ring_size = 14
        self.alt_ptype = {}


    def ff_assign(self, mol, charge=None, retryMDL=True, useMDL=True):
        """Assign force-field properties on the molecule in place.

        Dreiding force field assignment for RDkit Mol object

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
        mol.SetProp('ff_class', str(self.ff_class))
        result = self.assign_ptypes(mol)
        if result: result = self.assign_btypes(mol)
        if result: result = self.assign_atypes(mol)
        if result: result = self.assign_dtypes(mol)
        if result: result = self.assign_itypes(mol)
        if result and charge is not None: result = calc.assign_charges(mol, charge=charge)
        
        if not result and retryMDL and not useMDL:
            utils.radon_print('Retry to assign with MDL aromaticity model', level=1)
            Chem.rdmolops.Kekulize(mol, clearAromaticFlags=True)
            Chem.rdmolops.SetAromaticity(mol, model=Chem.rdmolops.AromaticityModel.AROMATICITY_MDL)

            result = self.assign_ptypes(mol)
            if result: result = self.assign_btypes(mol)
            if result: result = self.assign_atypes(mol)
            if result: result = self.assign_dtypes(mol)
            if result: result = self.assign_itypes(mol)
            if result and charge is not None: result = calc.assign_charges(mol, charge=charge)
            if result: utils.radon_print('Success to assign with MDL aromaticity model', level=1)

        return result


    def assign_ptypes(self, mol):
        """Assign nonbonded atom types.

        GAFF specific particle typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('pair_style', self.pair_style)
        
        for p in mol.GetAtoms():
            if not self.assign_ptypes_atom(p):
                result_flag = False
        
        return result_flag


    def assign_ptypes_atom(self, p):
        """Assign nonbonded atom types atom.

        Dreiding specific particle typing rules for atom.

        Parameters
        ----------
        p : rdkit.Chem.Atom
            Rdkit atom object.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True

        p.bond_orders = [x.GetBondTypeAsDouble() for x in p.GetBonds()]

        if p.GetSymbol() == 'H':
            self.set_ptype(p, 'H_')
        elif p.GetSymbol() == 'C':
            if p.bond_orders and (4 in p.bond_orders or p.GetIsAromatic()):
                self.set_ptype(p, 'C_R')
            elif p.GetTotalDegree()  == 4:
                self.set_ptype(p, 'C_3')
            elif p.GetTotalDegree()  == 3:
                self.set_ptype(p, 'C_2')
            elif p.GetTotalDegree()  == 2:
                self.set_ptype(p, 'C_1')
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False

        elif p.GetSymbol() == 'N':
            if p.bond_orders and (4 in p.bond_orders or p.GetIsAromatic()):
                self.set_ptype(p, 'N_R')
            elif 2 in p.bond_orders:
                self.set_ptype(p, 'N_2')
            elif 3 in p.bond_orders:
                self.set_ptype(p, 'N_1')
            elif 1 in p.bond_orders:
                for pb in p.GetNeighbors():
                    if pb.GetSymbol() == 'C' and pb.GetTotalDegree() == 3:
                        self.set_ptype(p, 'N_2')
                if not p.GetProp('ff_type'):
                    self.set_ptype(p, 'N_3')
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False

        elif p.GetSymbol() == 'O':
            if p.bond_orders and (4 in p.bond_orders or p.GetIsAromatic()):
                self.set_ptype(p, 'O_R')
            elif 2 in p.bond_orders:
                self.set_ptype(p, 'O_2')
            elif 3 in p.bond_orders:
                self.set_ptype(p, 'O_1')
            elif 1 in p.bond_orders and len(set(p.bond_orders)) == 1:
                self.set_ptype(p, 'O_3')
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False

        elif p.GetSymbol() == 'F':
            self.set_ptype(p, 'F_')
        elif p.GetSymbol() == 'P':
            self.set_ptype(p, 'P_3')
        elif p.GetSymbol() == 'S':
            self.set_ptype(p, 'S_3')
        elif p.GetSymbol() == 'Cl':
            self.set_ptype(p, 'Cl')
        elif p.GetSymbol() == 'Br':
            self.set_ptype(p, 'Br')
        elif p.GetSymbol() == 'Si':
            self.set_ptype(p, 'Si3')
        elif p.GetSymbol() == 'B':
            if p.GetTotalDegree() == 4:
                self.set_ptype(p, 'B_3')
            elif p.GetTotalDegree() == 3:
                self.set_ptype(p, 'B_2')
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False

        elif p.GetSymbol() == 'Al':
            self.set_ptype(p, 'Al3')
        elif p.GetSymbol() == 'Ga':
            self.set_ptype(p, 'Ga3')
        elif p.GetSymbol() == 'Ge':
            self.set_ptype(p, 'Ge3')
        elif p.GetSymbol() == 'As':
            self.set_ptype(p, 'As3')
        elif p.GetSymbol() == 'Se':
            self.set_ptype(p, 'Se3')
        elif p.GetSymbol() == 'In':
            self.set_ptype(p, 'In3')
        elif p.GetSymbol() == 'Sn':
            self.set_ptype(p, 'Sn3')
        elif p.GetSymbol() == 'Sb':
            self.set_ptype(p, 'Sb3')
        elif p.GetSymbol() == 'Te':
            self.set_ptype(p, 'Te3')
        elif p.GetSymbol() == 'I':
            self.set_ptype(p, 'I_')
        elif p.GetSymbol() == 'Na':
            self.set_ptype(p, 'Na')
        elif p.GetSymbol() == 'Ca':
            self.set_ptype(p, 'Ca')
        elif p.GetSymbol() == 'Fe':
            self.set_ptype(p, 'Fe')
        elif p.GetSymbol() == 'Zn':
            self.set_ptype(p, 'Zn')
        elif p.GetSymbol() == 'Ru':
            self.set_ptype(p, 'Ru')
        elif p.GetSymbol() == 'Ti':
            self.set_ptype(p, 'Ti')

        elif p.GetSymbol() == '*':
            p.SetProp('ff_type', '*')
            p.SetDoubleProp('ff_epsilon', 0.0)
            p.SetDoubleProp('ff_sigma', 0.0)

        ######################################
        # Assignment error
        ######################################
        else:
            utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                        % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
            result_flag = False        
        
        return result_flag
        
        
    def set_ptype(self, p, pt):
        """Set ptype.

        Parameters
        ----------
        p : rdkit.Chem.Atom
            Atom being typed.
        pt : str
            Atom force-field type.

        Returns
        -------
        bool
            Whether the nonbonded atom properties were successfully assigned.
        """
        p.SetProp('ff_type', pt)
        p.SetDoubleProp('ff_epsilon', self.param.pt[pt].epsilon)
        p.SetDoubleProp('ff_sigma', self.param.pt[pt].sigma)
        
        return p
        
        
    def assign_btypes(self, mol):
        """Assign bond types.

        GAFF specific bond typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('bond_style', self.bond_style)

        for b in mol.GetBonds():
            if not self.assign_btypes_bond(b):
                result_flag = False

        return result_flag


    def assign_btypes_bond(self, b):
        """Assign bond types bond.

        Dreiding specific bond typing rules.

        Parameters
        ----------
        b : int
            Rdkit bond object.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        ba = b.GetBeginAtom().GetProp('ff_type')
        bb = b.GetEndAtom().GetProp('ff_type')
        bt = '%s,%s' % (ba, bb)
        
        result = self.set_btype(b, bt)
        if not result:
            alt1 = self.alt_ptype[ba] if ba in self.alt_ptype.keys() else None
            alt2 = self.alt_ptype[bb] if bb in self.alt_ptype.keys() else None
            if alt1 is None and alt2 is None:
                utils.radon_print(('Can not assign this bond %s,%s' % (ba, bb)), level=2)
                return False
            
            bt_alt = []
            if alt1: bt_alt.append('%s,%s' % (alt1, bb))
            if alt2: bt_alt.append('%s,%s' % (ba, alt2))
            if alt1 and alt2: bt_alt.append('%s,%s' % (alt1, alt2))

            for bt in bt_alt:
                result = self.set_btype(b, bt)
                if result:
                    utils.radon_print('Using alternate bond type %s instead of %s,%s' % (bt, ba, bb))
                    break
                    
            if not b.HasProp('ff_type'):
                utils.radon_print(('Can not assign this bond %s,%s' % (ba, bb)), level=2)
                return False
                    
        return True
    
    
    def set_btype(self, b, bt):
        """Set btype.

        Parameters
        ----------
        b : rdkit.Chem.Bond
            RDKit bond being typed.
        bt : str
            Bond force-field type.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        if bt not in self.param.bt:
            return False
            
        b.SetProp('ff_type', self.param.bt[bt].tag)
        b.SetDoubleProp('ff_k', self.param.bt[bt].k)
        b.SetDoubleProp('ff_r0', self.param.bt[bt].r0)
        
        return True
        

    def assign_atypes(self, mol):
        """Assign angle terms.

        Dreiding specific angle typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('angle_style', self.angle_style)
        setattr(mol, 'angles', {})
        
        for p in mol.GetAtoms():
            if not self.assign_atypes_atom(mol, p):
                result_flag = False

        return result_flag


    def assign_atypes_atom(self, mol, p, replace=False):
        """Assign angle terms atom.

        Dreiding specific angle typing rules for an atom.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        p : rdkit.Chem.Atom
            Atom being typed.
        replace : bool
            Enable replace when true. Default is ``False``.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        b = p.GetIdx()

        for p1 in p.GetNeighbors():
            a = p1.GetIdx()

            for p2 in p.GetNeighbors():
                c = p2.GetIdx()

                if a == c:
                    continue

                unique = True
                key1 = '%i,%i,%i' % (a, b, c)
                key2 = '%i,%i,%i' % (c, b, a)

                if key1 in mol.angles:
                    if replace:
                        del mol.angles[key1]
                    else:
                        unique = False
                elif key2 in mol.angles:
                    if replace:
                        del mol.angles[key2]
                    else:
                        unique = False

                if unique or replace:
                    pt1 = p1.GetProp('ff_type')
                    pt = p.GetProp('ff_type')
                    pt2 = p2.GetProp('ff_type')
                    at = '%s,%s,%s' % (pt1, pt, pt2)
                    
                    result = self.set_atype(mol, a=a, b=b, c=c, at=at)
                    
                    if not result:
                        utils.radon_print(('Can not assign this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                        result_flag = False
                        continue

        return result_flag
    

    def set_atype(self, mol, a, b, c, at):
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

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        if at not in self.param.at:
            pt = at.split(',')
            at1 = 'X,%s,X' % (pt[1])
            if at1 in self.param.at:
                at = at1
            else:
                return False
    
        angle = utils.Angle(
            a=a, b=b, c=c,
            ff=ff_class.Angle_harmonic(
                ff_type=self.param.at[at].tag,
                k=self.param.at[at].k,
                theta0=self.param.at[at].theta0
            )
        )
        
        key = '%i,%i,%i' % (a, b, c)
        mol.angles[key] = angle
        
        return True
    

    def assign_dtypes(self, mol):
        """Assign torsion terms.

        Dreiding specific dihedral typing rules.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        mol.SetProp('dihedral_style', self.dihedral_style)
        setattr(mol, 'dihedrals', {})

        for b in mol.GetBonds():
            if not self.assign_dtypes_bond(mol, b):
                result_flag = False

        return result_flag


    def assign_dtypes_bond(self, mol, bond, replace=False):
        """Assign torsion terms bond.

        Dreiding specific dihedral typing rules for a bond.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        bond : rdkit.Chem.Bond
            Rdkit bond object.
        replace : bool
            Enable replace when true. Default is ``False``.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True

        p1 = bond.GetBeginAtom()
        p2 = bond.GetEndAtom()
        b = p1.GetIdx()
        c = p2.GetIdx()

        for p1b in p1.GetNeighbors():
            a = p1b.GetIdx()
            if c == a:
                continue

            for p2b in p2.GetNeighbors():
                d = p2b.GetIdx()

                if b == d or a == d:
                    continue

                unique = True
                key1 = '%i,%i,%i,%i' % (a, b, c, d)
                key2 = '%i,%i,%i,%i' % (d, c, b, a)

                if key1 in mol.dihedrals:
                    if replace:
                        del mol.dihedrals[key1]
                    else:
                        unique = False
                elif key2 in mol.dihedrals:
                    if replace:
                        del mol.dihedrals[key2]
                    else:
                        unique = False

                if unique or replace:
                    p1bt = p1b.GetProp('ff_type')
                    p1t = p1.GetProp('ff_type')
                    p2t = p2.GetProp('ff_type')
                    p2bt = p2b.GetProp('ff_type')
                    dt = '%s,%s,%s,%s' % (p1bt, p1t, p2t, p2bt)
                    
                    result = self.set_dtype(mol, a=a, b=b, c=c, d=d, dt=dt)
                    
                    if not result:
                        alt1 = self.alt_ptype[p1t] if p1t in self.alt_ptype else None
                        alt2 = self.alt_ptype[p2t] if p2t in self.alt_ptype else None
                        if alt1 is None and alt2 is None:
                            utils.radon_print('Can not assign this dihedral %s,%s,%s,%s' % (p1bt, p1t, p2t, p2bt), level=2)
                            result_flag = False
                            continue
                        
                        dt_alt = []
                        if alt1: dt_alt.append('%s,%s,%s,%s' % (p1bt, alt1, p2t, p2bt))
                        if alt2: dt_alt.append('%s,%s,%s,%s' % (p1bt, p1t, alt2, p2bt))
                        if alt1 and alt2: dt_alt.append('%s,%s,%s,%s' % (p1bt, alt1, alt2, p2bt))
                        
                        for dt in dt_alt:
                            result = self.set_dtype(mol, a=a, b=b, c=c, d=d, dt=dt)
                            if result:
                                utils.radon_print('Using alternate dihedral type %s instead of %s,%s,%s,%s' % (dt, p1bt, p1t, p2t, p2bt))
                                break
                                
                        if not result:
                            utils.radon_print(('Can not assign this dihedral %s,%s,%s,%s' % (p1bt, p1t, p2t, p2bt)), level=2)
                            result_flag = False
    
        return result_flag


    def set_dtype(self, mol, a, b, c, d, dt):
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

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        if dt not in self.param.dt:
            pt = dt.split(',')
            dt1 = 'X,%s,%s,X' % (pt[1], pt[2])
            dt2 = 'X,%s,%s,%s' % (pt[1], pt[2], pt[3])
            dt3 = '%s,%s,%s,X' % (pt[0], pt[1], pt[2])
            if dt1 in self.param.dt:
                dt = dt1
            elif dt2 in self.param.dt:
                dt = dt2
            elif dt3 in self.param.dt:
                dt = dt3
            else:
                return False

        dihedral = utils.Dihedral(
            a=a, b=b, c=c, d=d,
            ff=ff_class.Dihedral_harmonic(
                ff_type=self.param.dt[dt].tag,
                k=self.param.dt[dt].k,
                d0=self.param.dt[dt].d,
                n=self.param.dt[dt].n
            )
        )
        
        key = '%i,%i,%i,%i' % (a, b, c, d)        
        mol.dihedrals[key] = dihedral
        
        return True


    def assign_itypes(self, mol):
        """Assign improper terms.

        Dreiding specific improper typing rules.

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
        
        for p in mol.GetAtoms():
            self.assign_itypes_atom(mol, p)
        
        return True            


    def assign_itypes_atom(self, mol, p, replace=False):
        """Assign improper terms atom.

        Dreiding specific improper typing rules for an atom.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.
        p : rdkit.Chem.Atom
            Rdkit atom object.
        replace : bool
            Enable replace when true. Default is ``False``.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        if p.GetTotalDegree() == 3:
            a = p.GetIdx()

            for perm in permutations(p.GetNeighbors(), 3):
                pt = p.GetProp('ff_type')
                p1t = perm[0].GetProp('ff_type')
                p2t = perm[1].GetProp('ff_type')
                p3t = perm[2].GetProp('ff_type')
                it = '%s,%s,%s,%s' % (pt, p1t, p2t, p3t)
                b = perm[0].GetIdx()
                c = perm[1].GetIdx()
                d = perm[2].GetIdx()
                key = '%i,%i,%i,%i' % (a, b, c, d)

                if replace:
                    if key in mol.impropers:
                        del mol.impropers[key]

                result = self.set_itype(mol, a=a, b=b, c=c, d=d, it=it)
                
                if not result:
                    alt1 = self.alt_ptype[pt] if pt in self.alt_ptype else None
                    alt2 = self.alt_ptype[p1t] if p1t in self.alt_ptype else None
                    alt3 = self.alt_ptype[p2t] if p2t in self.alt_ptype else None
                    alt4 = self.alt_ptype[p3t] if p3t in self.alt_ptype else None
                    if alt1 is None and alt2 is None and alt3 is None and alt4 is None:
                        break
                    
                    it_alt = []
                    if alt1: it_alt.append('%s,%s,%s,%s' % (alt1, p1t, p2t, p3t))
                    if alt2: it_alt.append('%s,%s,%s,%s' % (pt, alt2, p2t, p3t))
                    if alt3: it_alt.append('%s,%s,%s,%s' % (pt, p1t, alt3, p3t))
                    if alt4: it_alt.append('%s,%s,%s,%s' % (pt, p1t, p2t, alt4))

                    if alt1 and alt2: it_alt.append('%s,%s,%s,%s' % (alt1, alt2, p2t, p3t))
                    if alt1 and alt3: it_alt.append('%s,%s,%s,%s' % (alt1, p1t, alt3, p3t))
                    if alt1 and alt4: it_alt.append('%s,%s,%s,%s' % (alt1, p1t, p2t, alt4))
                    if alt2 and alt3: it_alt.append('%s,%s,%s,%s' % (pt, alt2, alt3, p3t))
                    if alt2 and alt4: it_alt.append('%s,%s,%s,%s' % (pt, alt2, p2t, alt4))
                    if alt3 and alt4: it_alt.append('%s,%s,%s,%s' % (pt, p1t, alt3, alt4))
                    
                    if alt1 and alt2 and alt3: it_alt.append('%s,%s,%s,%s' % (alt1, alt2, alt3, p3t))
                    if alt1 and alt2 and alt4: it_alt.append('%s,%s,%s,%s' % (alt1, alt2, p2t, alt4))
                    if alt1 and alt3 and alt4: it_alt.append('%s,%s,%s,%s' % (alt1, p1t, alt3, alt4))
                    if alt2 and alt3 and alt4: it_alt.append('%s,%s,%s,%s' % (pt, alt2, alt3, alt4))

                    if alt1 and alt2 and alt3 and alt4: it_alt.append('%s,%s,%s,%s' % (alt1, alt2, alt3, alt4))
                    
                    for it in it_alt:
                        result = self.set_itype(mol, a=a, b=b, c=c, d=d, it=it)
                        if result:
                            utils.radon_print('Using alternate improper type %s instead of %s,%s,%s,%s' % (it, pt, p1t, p2t, p3t))
                            break
                if result:
                    break
    
        return True            


    def set_itype(self, mol, a, b, c, d, it):
        """Set itype.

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
        it : str
            Improper force-field type.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        if it not in self.param.it:
            pt = it.split(',')
            it1 = '%s,X,%s,%s' % (pt[0], pt[2], pt[3])
            it2 = '%s,X,X,%s' % (pt[0], pt[3])
            it3 = '%s,X,X,X' % (pt[0])
            it4 = 'X,X,X,%s' % (pt[3])
            if it1 in self.param.it:
                it = it1
            elif it2 in self.param.it:
                it = it2
            elif it3 in self.param.it:
                it = it3
            elif it4 in self.param.it:
                it = it4
            else:
                return False
        
        improper = utils.Improper(
            a=a, b=b, c=c, d=d,
            ff=ff_class.Improper_umbrella(
                ff_type=self.param.it[it].tag,
                k=self.param.it[it].k,
                x0=self.param.it[it].x0
            )
        )
        
        key = '%i,%i,%i,%i' % (a, b, c, d)
        mol.impropers[key] = improper
        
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
        """Store coefficients for a harmonic dihedral term.

        Parameters
        ----------
        ff_type : str or None
            Force-field type identifier. Default is ``None``.
        k : float or None
            Harmonic torsion amplitude. Default is ``[]``.
        d0 : int or None
            Sign coefficient of the torsion term. Default is ``[]``.
        n : int or None
            Torsion periodicity. Default is ``[]``.
        """
        def __init__(self, ff_type=None, k=[], d0=[], n=[]):
            """Initialize Dihedral_ff. See the class docstring for parameters."""
            self.type = ff_type
            self.k = np.array(k)
            self.d0 = np.array(d0)
            self.d0_rad = np.array(d0)*(np.pi/180)
            self.n = np.array(n)
        
        def to_dict(self):
            """Serialize the stored fields to a dictionary.

            Returns
            -------
            dict
                Stored fields ``ff_type``, ``k``, ``d0``, ``n``.
            """
            dic = {
                'ff_type': str(self.type),
                'k': [float(x) for x in self.k],
                'd0': [float(x) for x in self.d0],
                'n': [int(x) for x in self.n],
            }
            return dic

        
    class Improper_ff():
        """Store coefficients for a umbrella improper term.

        Parameters
        ----------
        ff_type : str or None
            Force-field type identifier. Default is ``None``.
        k : float or None
            Umbrella force constant. Default is ``None``.
        x0 : float or None
            Reference improper angle in degrees. Default is ``None``.
        """
        def __init__(self, ff_type=None, k=None, x0=None):
            """Initialize Improper_ff. See the class docstring for parameters."""
            self.type = ff_type
            self.k = k
            self.x0 = x0
        
        def to_dict(self):
            """Serialize the stored fields to a dictionary.

            Returns
            -------
            dict
                Stored fields ``ff_type``, ``k``, ``x0``.
            """
            dic = {
                'ff_type': str(self.type),
                'k': float(self.k),
                'x0': int(self.x0),
            }
            return dic


class Dreiding_UT(Dreiding):
    """Assign parameters from the DREIDING united-atom database.

    Dreiding.Dreiding_UT() class

    Forcefield object with typing rules for Dreiding model.
    By default reads data file in forcefields subdirectory.
    Dreiding_UT is modified Dreiding model that LJ parameters are re-fitted to use RESP charge model.
    K. Sasaki, T. Yamashita, J. Chem. Inf. Model. 2021, 61, 3, 1172–1179

    Parameters
    ----------
    db_file : str or None
        Parameter database path. None selects the bundled database. Default is
        ``None``.

    Attributes
    ----------
    ff_name: dreiding_ut
    pair_style: lj
    bond_style: harmonic
    angle_style: harmonic
    dihedral_style: harmonic
    improper_style: umbrella
    ff_class: 1
    """
    def __init__(self, db_file=None):
        """Initialize Dreiding_UT. See the class docstring for parameters."""
        if db_file is None:
            db_file = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'ff_dat', 'dreiding_ut.json')
        super().__init__(db_file)
        self.name = 'dreiding_ut'

