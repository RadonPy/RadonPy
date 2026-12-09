#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# ff.gaff module
# ******************************************************************************

"""Assign General Amber Force Field types and parameters to RDKit molecules."""
import numpy as np
import os
import json
from itertools import permutations
from rdkit import Chem
from ..core import calc, utils
from . import ff_class

__version__ = '1.0b2'


class GAFF():
    """Assign GAFF parameters to an RDKit molecule.

    gaff.GAFF() class

    Forcefield object with typing rules for Gaff model.
    By default reads data file in forcefields subdirectory.

    Parameters
    ----------
    db_file : str or None
        Parameter database path. None selects the bundled database. Default is
        ``None``.

    Attributes
    ----------
    ff_name: gaff
    pair_style: lj
    bond_style: harmonic
    angle_style: harmonic
    dihedral_style: fourier
    improper_style: cvff
    ff_class: 1
    """
    def __init__(self, db_file=None):
        """Initialize GAFF. See the class docstring for parameters."""
        if db_file is None:
            db_file = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'ff_dat', 'gaff.json')
        self.param = self.load_ff_json(db_file)
        self.name = 'gaff'
        self.pair_style = 'lj'
        self.bond_style = 'harmonic'
        self.angle_style = 'harmonic'
        self.dihedral_style = 'fourier'
        self.improper_style = 'cvff'
        self.ff_class = '1'
        self.param.c_c12 = 0.0
        self.param.c_c13 = 0.0
        self.param.c_c14 = 5/6
        self.param.lj_c12 = 0.0
        self.param.lj_c13 = 0.0
        self.param.lj_c14 = 0.5
        self.max_ring_size = 14
        self.elctrwd_elements = {'N', 'O', 'F', 'Cl', 'Br', 'I'}
        self.conj_chain = {'ce', 'cg', 'ne', 'pe'}
        self.conj_ring = {'cc', 'nc', 'pc'}
        self.conj_rep = {'ce': 'cf', 'cg': 'ch', 'ne': 'nf', 'pe': 'pf',
                            'cc': 'cd', 'nc': 'nd', 'pc': 'pd'}
        self.alt_ptype = {
            'cc': 'c2', 'cd': 'c2', 'ce': 'c2', 'cf': 'c2', 'cg': 'c1', 'ch': 'c1',
            'cp': 'ca', 'cq': 'ca', 'cu': 'c2', 'cv': 'c2', 'cx': 'c3', 'cy': 'c3',
            'h1': 'hc', 'h2': 'hc', 'h3': 'hc', 'h4': 'ha', 'h5': 'ha',
            'nb': 'nc', 'nc': 'n2', 'nd': 'n2', 'ne': 'n2', 'nf': 'n2',
            'pb': 'pc', 'pc': 'p2', 'pd': 'p2', 'pe': 'p2', 'pf': 'p2',
            'p4': 'px', 'px': 'p4', 'p5': 'py', 'py': 'p5',
            's4': 'sx', 'sx': 's4', 's6': 'sy', 'sy': 's6'
        }


    def ff_assign(self, mol, charge=None, retryMDL=True, useMDL=True):
        """Assign force-field properties on the molecule in place.

        GAFF force field assignment for RDkit Mol object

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

        ###########################################
        # Assignment of special atom type in GAFF
        ###########################################
        if result_flag:
            self.assign_special_ptype(mol)
        
        return result_flag



    def assign_ptypes_atom(self, p):
        """Assign nonbonded atom types atom.

        GAFF2 specific particle typing rules for atom.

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

        ######################################
        # Assignment routine of H
        ######################################
        if p.GetSymbol() == 'H':
            nb_sym = p.GetNeighbors()[0].GetSymbol()

            if nb_sym == 'O':
                water = False
                for pb in p.GetNeighbors():
                    if pb.GetSymbol() == 'O' and pb.GetTotalNumHs(includeNeighbors=True) == 2:
                        water = True
                if water:
                    self.set_ptype(p, 'hw')
                else:
                    self.set_ptype(p, 'ho')
                    
            elif nb_sym == 'N':
                self.set_ptype(p, 'hn')
                
            elif nb_sym == 'P':
                self.set_ptype(p, 'hp')
                
            elif nb_sym == 'S':
                self.set_ptype(p, 'hs')
                
            elif nb_sym == 'C':
                for pb in p.GetNeighbors():
                    if pb.GetSymbol() == 'C':
                        elctrwd = 0
                        degree = pb.GetTotalDegree()

                        for pbb in pb.GetNeighbors():
                            pbb_degree = pbb.GetTotalDegree()
                            pbb_sym = pbb.GetSymbol()
                            if pbb_sym in self.elctrwd_elements and pbb_degree < 4: 
                                elctrwd += 1
                        if elctrwd == 0:
                            if str(pb.GetHybridization()) == 'SP2' or str(pb.GetHybridization()) == 'SP':
                                self.set_ptype(p, 'ha')
                            else:
                                self.set_ptype(p, 'hc')
                        elif degree == 4 and elctrwd == 1:
                            self.set_ptype(p, 'h1')
                        elif degree == 4 and elctrwd == 2:
                            self.set_ptype(p, 'h2')
                        elif degree == 4 and elctrwd == 3:
                            self.set_ptype(p, 'h3')
                        elif degree == 3 and elctrwd == 1:
                            self.set_ptype(p, 'h4')
                        elif degree == 3 and elctrwd == 2:
                            self.set_ptype(p, 'h5')
                        else:
                            utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                                        % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2)
                            result_flag = False

            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2)
                result_flag = False
                            
                            
                            
        ######################################
        # Assignment routine of C
        ######################################
        elif p.GetSymbol() == 'C':
            hyb = str(p.GetHybridization())
            
            if hyb == 'SP3':
                if p.IsInRingSize(3):
                    self.set_ptype(p, 'cx')
                elif p.IsInRingSize(4):
                    self.set_ptype(p, 'cy')
                else:
                    self.set_ptype(p, 'c3')
                
            elif hyb == 'SP2':
                p_idx = p.GetIdx()
                carbonyl = False
                cs = False
                conj = 0
                for pb in p.GetNeighbors():
                    if pb.GetSymbol() == 'O':
                        pb_idx = pb.GetIdx()
                        pb_degree = pb.GetTotalDegree()
                        for b in pb.GetBonds():
                            if (
                                (b.GetBeginAtom().GetIdx() == p_idx and b.GetEndAtom().GetIdx() == pb_idx) or
                                (b.GetBeginAtom().GetIdx() == pb_idx and b.GetEndAtom().GetIdx() == p_idx)
                            ):
                                if b.GetBondTypeAsDouble() == 2 and pb_degree == 1:
                                    carbonyl = True

                for b in p.GetBonds():
                    if b.GetIsConjugated():
                        conj += 1

                if carbonyl:
                    self.set_ptype(p, 'c')  # Carbonyl carbon
                elif p.GetIsAromatic():
                    self.set_ptype(p, 'ca')

                    # For biphenyl head atom
                    for b in p.GetBonds():
                        if b.GetBondTypeAsDouble() == 1:
                            bp = b.GetBeginAtom() if p_idx == b.GetEndAtom().GetIdx() else b.GetEndAtom()
                            if bp.GetIsAromatic():
                                self.set_ptype(p, 'cp')
                                if bp.GetSymbol() == 'C':
                                    self.set_ptype(bp, 'cp')

                elif p.IsInRingSize(3):
                    self.set_ptype(p, 'cu')
                elif p.IsInRingSize(4):
                    self.set_ptype(p, 'cv')
                elif conj >= 2:
                    if utils.is_in_ring(p, max_size=self.max_ring_size):
                        self.set_ptype(p, 'cc')
                    else:
                        self.set_ptype(p, 'ce')
                else:
                    self.set_ptype(p, 'c2')  # Other sp2 carbon
                    
            elif hyb == 'SP':
                conj = 0
                for b in p.GetBonds():
                    if b.GetIsConjugated():
                        conj += 1

                if conj >= 2:
                    self.set_ptype(p, 'cg')
                else:
                    self.set_ptype(p, 'c1')
                
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False
                
                
                
        ######################################
        # Assignment routine of N
        ######################################
        elif p.GetSymbol() == 'N':
            hyb = str(p.GetHybridization())
            degree = p.GetTotalDegree()

            if hyb == 'SP':
                self.set_ptype(p, 'n1')
                
            elif degree == 2:
                bond_orders = []
                conj = 0
                for b in p.GetBonds():
                    bond_orders.append(b.GetBondTypeAsDouble())
                    if b.GetIsConjugated():
                        conj += 1

                if p.GetIsAromatic():
                    self.set_ptype(p, 'nb')
                elif 2 in bond_orders:
                    if conj >= 2:
                        if utils.is_in_ring(p, max_size=self.max_ring_size):
                            self.set_ptype(p, 'nc')
                        else:
                            self.set_ptype(p, 'ne')
                    else:
                        self.set_ptype(p, 'n2')
                else:
                    utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                                % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                    result_flag = False
                    
            elif degree == 3:
                amide = False
                aromatic_ring = False
                no2 = 0
                sp2 = 0
                for pb in p.GetNeighbors():
                    pb_sym = pb.GetSymbol()
                    pb_hyb = str(pb.GetHybridization())

                    if pb_sym == 'C':
                        if pb.GetIsAromatic():
                            aromatic_ring = True
                        for b in pb.GetBonds():
                            bp = b.GetBeginAtom() if pb.GetIdx() == b.GetEndAtom().GetIdx() else b.GetEndAtom()
                            if (bp.GetSymbol() == 'O' or bp.GetSymbol() == 'S') and b.GetBondTypeAsDouble() == 2:
                                amide = True
                    elif pb_sym == 'O':
                        no2 += 1
                    if pb_hyb == 'SP2' or pb_hyb == 'SP':
                        sp2 += 1
                if no2 >= 2:
                    self.set_ptype(p, 'no')
                elif amide:
                    self.set_ptype(p, 'n')
                elif p.GetIsAromatic():
                    self.set_ptype(p, 'na')
                elif sp2 >= 2:
                    self.set_ptype(p, 'na')
                elif aromatic_ring:
                    self.set_ptype(p, 'nh')
                else:
                    self.set_ptype(p, 'n3')
                    
            elif degree == 4:
                self.set_ptype(p, 'n4')
                
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False



        ######################################
        # Assignment routine of O
        ######################################
        elif p.GetSymbol() == 'O':
            if p.GetTotalDegree() == 1:
                self.set_ptype(p, 'o')
            elif p.GetTotalNumHs(includeNeighbors=True) == 2:
                self.set_ptype(p, 'ow')
            elif p.GetTotalNumHs(includeNeighbors=True) == 1:
                self.set_ptype(p, 'oh')
            else:
                self.set_ptype(p, 'os')



        ######################################
        # Assignment routine of F, Cl, Br, I
        ######################################
        elif p.GetSymbol() == 'F':
            self.set_ptype(p, 'f')
        elif p.GetSymbol() == 'Cl':
            self.set_ptype(p, 'cl')
        elif p.GetSymbol() == 'Br':
            self.set_ptype(p, 'br')
        elif p.GetSymbol() == 'I':
            self.set_ptype(p, 'i')
            
            
            
        ######################################
        # Assignment routine of P
        ######################################
        elif p.GetSymbol() == 'P':
            p_idx = p.GetIdx()
            degree = p.GetTotalDegree()

            if p.GetIsAromatic():
                self.set_ptype(p, 'pb')
                
            elif degree == 2:
                conj = 0
                for b in p.GetBonds():
                    if b.GetIsConjugated():
                        conj += 1

                if conj >= 2:
                    if utils.is_in_ring(p, max_size=self.max_ring_size):
                        self.set_ptype(p, 'pc')
                    else:
                        self.set_ptype(p, 'pe')
                else:
                    self.set_ptype(p, 'p2')
                
            elif degree == 3:
                bond_orders = [x.GetBondTypeAsDouble() for x in p.GetBonds()]
                if 2 in bond_orders:
                    conj = False
                    for pb in p.GetNeighbors():
                        for b in pb.GetBonds():
                            if b.GetBeginAtom().GetIdx() != p_idx and b.GetEndAtom().GetIdx() != p_idx:
                                if b.GetBondTypeAsDouble() >= 1.5:
                                    conj = True
                    if conj:
                        self.set_ptype(p, 'px')
                    else:
                        self.set_ptype(p, 'p4')
                else:
                    self.set_ptype(p, 'p3')
                    
            elif degree == 4:
                conj = False
                for pb in p.GetNeighbors():
                    for b in pb.GetBonds():
                        if b.GetBeginAtom().GetIdx() != p_idx and b.GetEndAtom().GetIdx() != p_idx:
                            if b.GetBondTypeAsDouble() >= 1.5:
                                conj = True
                if conj:
                    self.set_ptype(p, 'py')
                else:
                    self.set_ptype(p, 'p5')

            elif degree == 5 or degree == 6:
                self.set_ptype(p, 'p5')
                    
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False



        ######################################
        # Assignment routine of S
        ######################################
        elif p.GetSymbol() == 'S':
            p_idx = p.GetIdx()
            degree = p.GetTotalDegree()

            if degree == 1:
                self.set_ptype(p, 's')
                
            elif degree == 2:
                bond_orders = [x.GetBondTypeAsDouble() for x in p.GetBonds()]
                if p.GetIsAromatic():
                    self.set_ptype(p, 'ss')
                elif p.GetTotalNumHs(includeNeighbors=True) == 1:
                    self.set_ptype(p, 'sh')
                elif 2 in bond_orders:
                    self.set_ptype(p, 's2')
                else:
                    self.set_ptype(p, 'ss')
                
            elif degree == 3:
                conj = False
                for pb in p.GetNeighbors():
                    for b in pb.GetBonds():
                        if b.GetBeginAtom().GetIdx() != p_idx and b.GetEndAtom().GetIdx() != p_idx:
                            if b.GetBondTypeAsDouble() >= 1.5:
                                conj = True
                if conj:
                    self.set_ptype(p, 'sx')
                else:
                    self.set_ptype(p, 's4')
                    
            elif degree == 4:
                conj = False
                for pb in p.GetNeighbors():
                    for b in pb.GetBonds():
                        if b.GetBeginAtom().GetIdx() != p_idx and b.GetEndAtom().GetIdx() != p_idx:
                            if b.GetBondTypeAsDouble() >= 1.5:
                                conj = True
                if conj:
                    self.set_ptype(p, 'sy')
                else:
                    self.set_ptype(p, 's6')

            elif degree == 5 or degree == 6:
                self.set_ptype(p, 's6')
                
            else:
                utils.radon_print('Cannot assignment index %i, element %s, num. of bonds %i, hybridization %s'
                            % (p.GetIdx(), p.GetSymbol(), p.GetTotalDegree(), str(p.GetHybridization())), level=2 )
                result_flag = False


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


    def assign_special_ptype(self, mol):
        """Assign special ptype.

        Assignment of special particle type in GAFF
            C: cc, cd, ce, cf, cg, ch, cp, cq
            N: nc, nd, ne, nf
            P: pc, pd, pe, pf

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule on which to operate.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        for p in mol.GetAtoms():
            self.assign_special_ptype_atom(p)
        
        return True
        
        
    def assign_special_ptype_atom(self, p):
        # Replacement of ce to cf
        """Assign special ptype atom.

        Parameters
        ----------
        p : rdkit.Chem.Atom
            Atom being typed.

        Returns
        -------
        bool
            True on successful assignment and False on reported failure.
        """
        if p.GetProp('ff_type') in self.conj_chain: # Chain
            for b in p.GetBonds():
                if b.GetBondTypeAsDouble() == 2 or b.GetBondTypeAsDouble() == 3:
                    bp = b.GetBeginAtom() if p.GetIdx() == b.GetEndAtom().GetIdx() else b.GetEndAtom()
                    if bp.GetProp('ff_type') in self.conj_chain:
                        self.set_ptype(bp, self.conj_rep[bp.GetProp('ff_type')])
                        for bpb in bp.GetBonds():
                            if bpb.GetBondTypeAsDouble() == 1:
                                bpbp = bpb.GetBeginAtom() if bp.GetIdx() == bpb.GetEndAtom().GetIdx() else bpb.GetEndAtom()
                                if bpbp.GetProp('ff_type') in self.conj_chain:
                                    self.set_ptype(bpbp, self.conj_rep[bpbp.GetProp('ff_type')])
                                    
        # Replacement of cc to cd
        elif p.GetProp('ff_type') in self.conj_ring: # Kekulized Ring
            for b in p.GetBonds():
                if b.GetBondTypeAsDouble() == 2:
                    bp = b.GetBeginAtom() if p.GetIdx() == b.GetEndAtom().GetIdx() else b.GetEndAtom()
                    if bp.GetProp('ff_type') in self.conj_ring:
                        self.set_ptype(bp, self.conj_rep[bp.GetProp('ff_type')])
                        for bpb in bp.GetBonds():
                            if bpb.GetBondTypeAsDouble() == 1:
                                bpbp = bpb.GetBeginAtom() if bp.GetIdx() == bpb.GetEndAtom().GetIdx() else bpb.GetEndAtom()
                                if bpbp.GetProp('ff_type') in self.conj_ring:
                                    self.set_ptype(bpbp, self.conj_rep[bpbp.GetProp('ff_type')])

        # Replacement of cp to cq
        elif p.GetProp('ff_type') == 'cp':
            for b in p.GetBonds():
                if b.GetBondTypeAsDouble() == 1.5:
                    bp = b.GetBeginAtom() if p.GetIdx() == b.GetEndAtom().GetIdx() else b.GetEndAtom()
                    if bp.GetProp('ff_type') == 'cp':
                        self.set_ptype(bp, 'cq')
                        for cqb in bp.GetBonds():
                            if cqb.GetBondTypeAsDouble() == 1:
                                cqbp = cqb.GetBeginAtom() if bp.GetIdx() == cqb.GetEndAtom().GetIdx() else cqb.GetEndAtom()
                                if cqbp.GetProp('ff_type') == 'cp':
                                    self.set_ptype(cqbp, 'cq')
        return True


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

        GAFF specific bond typing rules for a bond.

        Parameters
        ----------
        b : int
            Rdkit bond object.

        Returns
        -------
        bool
            Result of the operation.
        """
        result_flag = True
        ba = b.GetBeginAtom().GetProp('ff_type')
        bb = b.GetEndAtom().GetProp('ff_type')
        bt = '%s,%s' % (ba, bb)
        
        result = self.set_btype(b, bt)
        if not result:
            alt1 = self.alt_ptype[ba] if ba in self.alt_ptype else None
            alt2 = self.alt_ptype[bb] if bb in self.alt_ptype else None
            if alt1 is None and alt2 is None:
                utils.radon_print(('Can not assign this bond %s,%s' % (ba, bb)), level=2)
                result_flag = False
                return result_flag
            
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
                result_flag = False

        return result_flag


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

        GAFF specific angle typing rules.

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

        GAFF specific angle typing rules for an atom.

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
                        alt1 = self.alt_ptype[pt1] if pt1 in self.alt_ptype else None
                        alt2 = self.alt_ptype[pt] if pt in self.alt_ptype else None
                        alt3 = self.alt_ptype[pt2] if pt2 in self.alt_ptype else None
                        if alt1 is None and alt2 is None and alt3 is None:
                            emp_result = self.empirical_angle_param(mol, p1, p, p2)
                            if not emp_result:
                                utils.radon_print(('Can not assign this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                                result_flag = False
                            continue

                        at_alt = []
                        if alt1: at_alt.append('%s,%s,%s' % (alt1, pt, pt2))
                        if alt2: at_alt.append('%s,%s,%s' % (pt1, alt2, pt2))
                        if alt3: at_alt.append('%s,%s,%s' % (pt1, pt, alt3))
                        if alt1 and alt2: at_alt.append('%s,%s,%s' % (alt1, alt2, pt2))
                        if alt1 and alt3: at_alt.append('%s,%s,%s' % (alt1, pt, alt3))
                        if alt2 and alt3: at_alt.append('%s,%s,%s' % (pt1, alt2, alt3))
                        if alt1 and alt2 and alt3: at_alt.append('%s,%s,%s' % (alt1, alt2, alt3))
                        
                        for at in at_alt:
                            result = self.set_atype(mol, a=a, b=b, c=c, at=at)
                            if result:
                                utils.radon_print('Using alternate angle type %s instead of %s,%s,%s' % (at, pt1, pt, pt2))
                                break
                                
                        if not result:
                            emp_result = self.empirical_angle_param(mol, p1, p, p2)
                            if not emp_result:
                                utils.radon_print(('Can not assign this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                                result_flag = False

        return result_flag


    def empirical_angle_param(self, mol, a, b, c):

        """Estimate missing GAFF angle coefficients from existing parameter
        tables.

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

        Returns
        -------
        bool
            True when the check succeeds and False otherwise.
        """
        param_C = {'H':0.000, 'C':1.339, 'N':1.300, 'O':1.249, 'F':0.000, 'Cl':0.000, 'Br':0.000, 'I':0.000, 'P':0.906, 'S':1.448, 'Si': 0.894}
        param_Z = {'H':0.784, 'C':1.183, 'N':1.212, 'O':1.219, 'F':1.166, 'Cl':1.272, 'Br':1.378, 'I':1.398, 'P':1.620, 'S':1.280, 'Si': 1.016}

        emp_theta = None
        emp_k_ang = None

        pt1 = a.GetProp('ff_type')
        pt = b.GetProp('ff_type')
        pt2 = c.GetProp('ff_type')

        at1 = '%s,%s,%s' % (pt1, pt, pt1)
        at2 = '%s,%s,%s' % (pt2, pt, pt2)

        bt1 = '%s,%s' % (pt1, pt)
        bt2 = '%s,%s' % (pt, pt2)

        if b.GetSymbol() in ['H', 'F', 'Cl', 'Br', 'I']:
            utils.radon_print(('Can not estimate parameters of this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
            return False

        # Estimate theta0
        if at1 not in self.param.at or at2 not in self.param.at or bt1 not in self.param.bt or bt2 not in self.param.bt:
            alt1 = self.alt_ptype[pt1] if pt1 in self.alt_ptype else None
            alt2 = self.alt_ptype[pt] if pt in self.alt_ptype else None
            alt3 = self.alt_ptype[pt2] if pt2 in self.alt_ptype else None
            if alt1 is None and alt2 is None and alt3 is None:
                utils.radon_print(('Can not estimate parameters of this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                return False

            if at1 not in self.param.at:
                if alt1 and '%s,%s,%s' % (alt1, pt, alt1) in self.param.at:
                    at1 = '%s,%s,%s' % (alt1, pt, alt1)
                elif alt2 and '%s,%s,%s' % (pt1, alt2, pt1) in self.param.at:
                    at1 = '%s,%s,%s' % (pt1, alt2, pt1)
                elif alt1 and alt2 and '%s,%s,%s' % (alt1, alt2, alt1) in self.param.at:
                    at1 = '%s,%s,%s' % (alt1, alt2, alt1)
                else:
                    utils.radon_print(('Can not estimate parameters of this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                    return False

            if at2 not in self.param.at:
                if alt3 and '%s,%s,%s' % (alt3, pt, alt3) in self.param.at:
                    at2 = '%s,%s,%s' % (alt3, pt, alt3)
                elif alt2 and '%s,%s,%s' % (pt2, alt2, pt2) in self.param.at:
                    at2 = '%s,%s,%s' % (pt2, alt2, pt2)
                elif alt3 and alt2 and '%s,%s,%s' % (alt3, alt2, alt3) in self.param.at:
                    at2 = '%s,%s,%s' % (alt3, alt2, alt3)
                else:
                    utils.radon_print(('Can not estimate parameters of this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                    return False

            if bt1 not in self.param.bt:
                if alt1 and '%s,%s' % (alt1, pt) in self.param.bt:
                    bt1 = '%s,%s' % (alt1, pt)
                elif alt2 and '%s,%s' % (pt1, alt2) in self.param.bt:
                    bt1 = '%s,%s' % (pt1, alt2)
                elif alt1 and alt2 and '%s,%s' % (alt1, alt2) in self.param.bt:
                    bt1 = '%s,%s' % (alt1, alt2)
                else:
                    utils.radon_print(('Can not estimate parameters of this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                    return False

            if bt2 not in self.param.bt:
                if alt2 and '%s,%s' % (alt2, pt2) in self.param.bt:
                    bt2 = '%s,%s' % (alt2, pt2)
                elif alt3 and '%s,%s' % (pt, alt3) in self.param.bt:
                    bt2 = '%s,%s' % (pt, alt3)
                elif alt2 and alt3 and '%s,%s' % (alt2, alt3) in self.param.bt:
                    bt2 = '%s,%s' % (alt2, alt3)
                else:
                    utils.radon_print(('Can not estimate parameters of this angle %s,%s,%s' % (pt1, pt, pt2)), level=2)
                    return False

        emp_theta = (self.param.at[at1].theta0 + self.param.at[at2].theta0)/2
        emp_k_ang = (143.9*param_Z[a.GetSymbol()]*param_C[b.GetSymbol()]*param_Z[c.GetSymbol()]
                    / (self.param.bt[bt1].r0 + self.param.bt[bt2].r0) / np.sqrt(emp_theta*np.pi/180)
                    * np.exp(-2*(self.param.bt[bt1].r0 - self.param.bt[bt2].r0)**2/(self.param.bt[bt1].r0 + self.param.bt[bt2].r0)**2) )

        angle = utils.Angle(
            a=a.GetIdx(), b=b.GetIdx(), c=c.GetIdx(),
            ff=self.Angle_ff(
                ff_type = '%s,%s,%s' % (pt1, pt, pt2),
                k = emp_k_ang,
                theta0 = emp_theta
            )
        )
        
        key = '%i,%i,%i' % (a.GetIdx(), b.GetIdx(), c.GetIdx())
        mol.angles[key] = angle

        utils.radon_print('Using empirical angle parameters theta0 = %f, k_angle = %f for %s,%s,%s'
                    % (emp_theta, emp_k_ang, pt1, pt, pt2), level=1)

        return True
        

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

        GAFF specific dihedral typing rules.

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

        GAFF specific dihedral typing rules for a bond.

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
            ff=ff_class.Dihedral_fourier(
                ff_type=self.param.dt[dt].tag,
                k=self.param.dt[dt].k,
                d0=self.param.dt[dt].d,
                m=self.param.dt[dt].m,
                n=self.param.dt[dt].n
            )
        )

        key = '%i,%i,%i,%i' % (a, b, c, d)        
        mol.dihedrals[key] = dihedral
        
        return True


    def assign_itypes(self, mol):
        """Assign improper terms.

        GAFF specific improper typing rules.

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

        GAFF specific improper typing rules for an atom.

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
            if it1 in self.param.it:
                it = it1
            elif it2 in self.param.it:
                it = it2
            else:
                return False
            
        improper = utils.Improper(
            a=a, b=b, c=c, d=d,
            ff=ff_class.Improper_cvff(
                ff_type=self.param.it[it].tag,
                k=self.param.it[it].k,
                d0=self.param.it[it].d,
                n=self.param.it[it].n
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

