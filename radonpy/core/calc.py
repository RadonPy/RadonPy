#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# core.calc module
# ******************************************************************************

"""Calculate molecular geometry, atom properties, and molecular mechanics
quantities.
"""
import numpy as np
import math
import socket
import os
from math import sqrt, sin, cos
from copy import deepcopy
from scipy.stats import maxwell
import multiprocessing as MP
import concurrent.futures as confu
import gc
from decimal import Decimal
from fractions import Fraction
from rdkit import Chem
from rdkit.Chem import AllChem, TorsionFingerprints
from rdkit import Geometry as Geom
from rdkit.ML.Cluster import Butina
from . import utils, const

__version__ = '1.0b2'

MD_avail = True
try:
    from ..sim import md
except ImportError:
    MD_avail = False

qm_avail = True
try:
    from ..sim.qm_wrapper import QMw
except ImportError:
    qm_avail = False

if const.tqdm_disable:
    tqdm = utils.tqdm_stub
else:
    try:
        from tqdm.autonotebook import tqdm
    except ImportError:
        tqdm = utils.tqdm_stub

if const.mpi4py_avail:
    try:
        from mpi4py.futures import MPIPoolExecutor
    except ImportError as e:
        utils.radon_print('Cannot import mpi4py. Change to const.mpi4py_avail = False. %s' % e, level=2)
        const.mpi4py_avail = False


def fix_trans(coord):
    # Centering
    """Center Cartesian coordinates at their arithmetic centroid.

    Parameters
    ----------
    coord : array_like
        Cartesian coordinates of shape (n_atoms, 3).

    Returns
    -------
    numpy.ndarray
        Centered coordinates with the input shape. Integer inputs are promoted
        by the mean and subtraction. The input is unchanged.
    """
    m = np.mean(coord, axis=0)
    tx = coord - m
    return tx


def fix_rot(coord, ref):
    # Kabsch algorithm
    """Rotate coordinates onto a reference by the Kabsch algorithm.

    Parameters
    ----------
    coord : numpy.ndarray
        Real Cartesian coordinates of shape (n_atoms, 3).
    ref : array_like
        Reference coordinates of shape (n_atoms, 3) in matching atom order.
        NumPy converts this input when forming the dot product.

    Returns
    -------
    numpy.ndarray
        Rotated coordinates with shape (n_atoms, 3).

    Notes
    -----
    The SVD rotation excludes reflections and leaves both inputs unchanged.
    Center both coordinate sets first to remove translations.
    """
    H = np.dot(coord.T, ref)
    U, s, Vt = np.linalg.svd(H, full_matrices=True)
    d = (np.linalg.det(Vt) * np.linalg.det(U)) < 0.0
    if d:
        Vt[-1, :] *= -1
    R = np.dot(U, Vt)
    
    # Rotate
    tx = np.dot(coord, R)
    return tx


def rmsd(coord, ref):
    """Calculate the root-mean-square displacement after centering and alignment.

    Parameters
    ----------
    coord : array_like
        Cartesian coordinates of shape (n_atoms, 3).
    ref : array_like
        Reference coordinates in matching atom order with shape (n_atoms, 3).

    Returns
    -------
    float
        RMS displacement in the same length units as the inputs.
    """
    x = fix_trans(coord)
    ref = fix_trans(ref)
    x = fix_rot(x, ref)
    diff = np.array(ref) - np.array(x)
    N = len(x)
    return np.sqrt(np.sum(diff**2) / N)


def set_coord(atom):
    """Copy stored coordinate properties to Python attributes on an RDKit atom.

    Parameters
    ----------
    atom : rdkit.Chem.Atom
        Atom with double properties ``x``, ``y``, and ``z``.

    Returns
    -------
    rdkit.Chem.Atom
        The same atom with attributes ``x``, ``y``, and ``z``.
    """
    atom.x = atom.GetDoubleProp('x')
    atom.y = atom.GetDoubleProp('y')
    atom.z = atom.GetDoubleProp('z')
    return atom
    
    
def centering_mol(mol, confId=0):
    """Center the selected conformer in place.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    numpy.ndarray
        Centered Cartesian coordinates of shape (n_atoms, 3), in angstroms.
    """
    coord = mol.GetConformer(confId).GetPositions()
    coord = fix_trans(coord)

    for i in range(mol.GetNumAtoms()):
        mol.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    return coord


def fix_rot_mol(mol, ref, confId=0):
    """Rotate the selected conformer onto a reference in place.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    ref : array_like
        Reference coordinates in matching atom order, in angstroms.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    numpy.ndarray
        Rotated Cartesian coordinates of shape (n_atoms, 3), in angstroms.

    Notes
    -----
    The rotation does not center the coordinates. See ``fix_rot``.
    """
    coord = mol.GetConformer(confId).GetPositions()
    coord = fix_rot(coord, ref)
    
    for i in range(mol.GetNumAtoms()):
        mol.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    return coord


def distance(a, b):
    """Calculate the Euclidean distance between two atoms.

    Parameters
    ----------
    a : rdkit.Chem.Atom
        First atom with stored ``x``, ``y``, and ``z`` double properties.
    b : rdkit.Chem.Atom
        Second atom with the same coordinate properties.

    Returns
    -------
    float
        Distance in the units of the stored atom coordinates.

    Notes
    -----
    Copies the properties onto both atoms as Python attributes.
    """
    a = set_coord(a)
    b = set_coord(b)
    dis = sqrt((b.x - a.x)**2 + (b.y - a.y)**2 + (b.z - a.z)**2)
    
    return dis
    
    
def distance_matrix(coord1, coord2=None):
    """Calculate all pairwise Euclidean distances between coordinate sets.

    Parameters
    ----------
    coord1 : array_like
        First coordinate set of shape (n, d).
    coord2 : array_like or None
        Second coordinate set of shape (m, d). None uses the first set. Default
        is ``None``.

    Returns
    -------
    numpy.ndarray
        Array of shape (len(coord1), len(coord2)) in input length units.
    """
    coord1 = np.array(coord1)
    coord2 = np.array(coord2) if coord2 is not None else coord1
    return np.sqrt(np.sum((coord1[:, np.newaxis, :] - coord2[np.newaxis, :, :])**2, axis=-1))


def distance_matrix_mol(mol1, mol2=None):
    """Calculate pairwise distances using conformer ID 0.

    Parameters
    ----------
    mol1 : rdkit.Chem.Mol
        First input molecule.
    mol2 : rdkit.Chem.Mol or None
        Second molecule. None computes distances within mol1. Default is
        ``None``.

    Returns
    -------
    numpy.ndarray
        Pairwise distances in angstroms with one row per atom of mol1.
    """
    coord1 = np.array(mol1.GetConformer(0).GetPositions())
    coord2 = np.array(mol2.GetConformer(0).GetPositions()) if mol2 is not None else coord1
    return np.sqrt(np.sum((coord1[:, np.newaxis, :] - coord2[np.newaxis, :, :])**2, axis=-1))


def angle(a, b, c, rad=False):
    """Calculate the angle at the second position.

    Parameters
    ----------
    a : rdkit.Chem.Atom
        First atom with stored x, y, and z double properties.
    b : rdkit.Chem.Atom
        Second atom with stored x, y, and z double properties.
    c : rdkit.Chem.Atom
        Third atom with stored x, y, and z double properties.
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    float
        Angle in degrees by default or radians when ``rad`` is true.

    Notes
    -----
    Copies each atom's stored coordinates to Python attributes.
    """
    a = set_coord(a)
    b = set_coord(b)
    c = set_coord(c)

    va = np.array([a.x-b.x, a.y-b.y, a.z-b.z])
    vc = np.array([c.x-b.x, c.y-b.y, c.z-b.z])

    return angle_vec(va, vc, rad=rad)


def angle_coord(a, b, c, rad=False):
    """Calculate the angle at the second position.

    Parameters
    ----------
    a : array_like
        First Cartesian position with three components.
    b : array_like
        Second Cartesian position with three components.
    c : array_like
        Third Cartesian position with three components.
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    float
        Angle in degrees by default or radians when ``rad`` is true.

    Notes
    -----
    Degenerate geometries can produce NaN.
    """
    va = np.array([a[0]-b[0], a[1]-b[1], a[2]-b[2]])
    vc = np.array([c[0]-b[0], c[1]-b[1], c[2]-b[2]])

    return angle_vec(va, vc, rad=rad)


def angle_vec(va, vc, rad=False):
    """Calculate the unsigned angle between two vectors.

    Parameters
    ----------
    va : array_like
        First vector.
    vc : array_like
        Second vector.
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    float
        Angle in [0, 180] degrees or [0, π] radians. An undefined angle can be
        NaN.

    Notes
    -----
    The normalized dot product is clipped to [-1, 1] before applying arccos.
    """
    vcos = np.dot(va, vc) / (
        np.linalg.norm(va) * np.linalg.norm(vc)
    )
    vcos = np.clip(vcos, -1.0, 1.0)
    angle = np.arccos(vcos)

    return angle if rad else math.degrees(angle)


def angle_vec_matrix(vec1, vec2, rad=False):
    """Calculate pairwise unsigned angles between rows of two arrays.

    Parameters
    ----------
    vec1 : array_like
        First array of vectors of shape (n, d).
    vec2 : array_like
        Second array of vectors of shape (m, d).
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    numpy.ndarray
        Angles of shape (n, m). Zero-length vectors can yield NaN.
    """
    vec1 = np.asarray(vec1)
    vec2 = np.asarray(vec2)

    n1 = np.linalg.norm(vec1, axis=1)
    n2 = np.linalg.norm(vec2, axis=1)

    vcos = (vec1 @ vec2.T) / np.outer(n1, n2)
    vcos = np.clip(vcos, -1.0, 1.0)
    angle = np.arccos(vcos)

    return angle if rad else np.degrees(angle)


def find_liner_angle(mol, confId=0):
    """Test for a bonded angle strictly above 175 degrees.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    bool
        True if a pair of distinct neighbors makes an angle in (175, 180]
        degrees.
    """
    coord = mol.GetConformer(confId).GetPositions()

    for p in mol.GetAtoms():
        b = p.GetIdx()

        for p1 in p.GetNeighbors():
            a = p1.GetIdx()

            for p2 in p.GetNeighbors():
                c = p2.GetIdx()

                if a == c:
                    continue

                ang = angle_coord(coord[a], coord[b], coord[c])
                if 175 < np.abs(ang) <= 180:
                    return True
    return False


def dihedral(a, b, c, d, rad=False):
    """Calculate the signed torsion across the second and third positions.

    Parameters
    ----------
    a : rdkit.Chem.Atom
        First atom with stored x, y, and z double properties.
    b : rdkit.Chem.Atom
        Second atom with stored x, y, and z double properties.
    c : rdkit.Chem.Atom
        Third atom with stored x, y, and z double properties.
    d : rdkit.Chem.Atom
        Fourth atom with stored x, y, and z double properties.
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    float
        Angle in degrees by default or radians when ``rad`` is true.

    Notes
    -----
    Copies each atom's stored coordinates to Python attributes.
    """
    a = set_coord(a)
    b = set_coord(b)
    c = set_coord(c)
    d = set_coord(d)

    va = np.array([a.x-b.x, a.y-b.y, a.z-b.z])
    vb = np.array([b.x-c.x, b.y-c.y, b.z-c.z])
    vc = np.array([c.x-b.x, c.y-b.y, c.z-b.z])
    vd = np.array([d.x-c.x, d.y-c.y, d.z-c.z])
        
    return dihedral_vec(va, vc, vb, vd, rad=rad)


def dihedral_coord(a, b, c, d, rad=False):
    """Calculate the signed torsion across the second and third positions.

    Parameters
    ----------
    a : array_like
        First Cartesian position with three components.
    b : array_like
        Second Cartesian position with three components.
    c : array_like
        Third Cartesian position with three components.
    d : array_like
        Fourth Cartesian position with three components.
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    float
        Angle in degrees by default or radians when ``rad`` is true.

    Notes
    -----
    Degenerate geometries can produce NaN.
    """
    va = np.array([a[0]-b[0], a[1]-b[1], a[2]-b[2]])
    vb = np.array([b[0]-c[0], b[1]-c[1], b[2]-c[2]])
    vc = np.array([c[0]-b[0], c[1]-b[1], c[2]-b[2]])
    vd = np.array([d[0]-c[0], d[1]-c[1], d[2]-c[2]])

    return dihedral_vec(va, vc, vb, vd, rad=rad)


def dihedral_vec(va, vc, vb, vd, rad=False):
    """Calculate a signed torsion from four displacement vectors.

    Parameters
    ----------
    va : array_like
        Displacement from the second point to the first.
    vc : array_like
        Displacement from the second point to the third.
    vb : array_like
        Displacement from the third point to the second.
    vd : array_like
        Displacement from the third point to the fourth.
    rad : bool
        Return radians when true and degrees otherwise. Default is ``False``.

    Returns
    -------
    float
        Signed torsion in degrees or radians. Degenerate planes can yield NaN.
    """
    vcross1 = np.cross(va, vc)
    vcross2 = np.cross(vb, vd)
    vcos = np.dot(vcross1, vcross2) / (np.linalg.norm(vcross1) * np.linalg.norm(vcross2))

    if vcos > 1: vcos = 1
    elif vcos < -1: vcos = -1

    vcross3 = np.cross(vcross1, vcross2)
    rot = 1 if np.dot(vc, vcross3) >= 0 else -1

    dih = np.arccos(vcos) * rot
    dih = dih if rad else math.degrees(dih)
    
    return dih


def rotate_rod(coord, vec, theta, center=np.array([0., 0., 0.])):
    """Rotate points about an axis using Rodrigues' formula.

    Parameters
    ----------
    coord : array_like
        Cartesian coordinates of shape (n_atoms, 3).
    vec : array_like
        Three-component real axis vector. The function normalizes a nonzero
        vector before rotating.
    theta : float
        Rotation angle in radians.
    center : array_like
        A point on the axis in coordinate units. Default is ``np.array([0.0,
        0.0, 0.0])``.

    Returns
    -------
    array_like
        A new array for a nonzero axis. A zero-length axis returns ``coord``
        itself.
    """
    if np.linalg.norm(vec) == 0.0:
        return coord
    
    coord_tr = np.array(coord - center)
    vec = vec / np.linalg.norm(vec)

    rot = np.array([
        [cos(theta)+(1-cos(theta))*vec[0]**2, vec[0]*vec[1]*(1-cos(theta))-vec[2]*sin(theta), vec[0]*vec[2]*(1-cos(theta))+vec[1]*sin(theta)],
        [vec[1]*vec[0]*(1-cos(theta))+vec[2]*sin(theta), cos(theta)+(1-cos(theta))*vec[1]**2, vec[1]*vec[2]*(1-cos(theta))-vec[0]*sin(theta)],
        [vec[2]*vec[0]*(1-cos(theta))-vec[1]*sin(theta), vec[2]*vec[1]*(1-cos(theta))+vec[0]*sin(theta), cos(theta)+(1-cos(theta))*vec[2]**2],
    ])

    coord_rot = np.dot(rot, coord_tr.T)

    return np.array(coord_rot.T) + center


def grad_lj_rigid_tr(coord1, coord2, sigma=2.7, epsilon=0.1):
    """Calculate the Lennard-Jones gradient on the first set of positions.

    Parameters
    ----------
    coord1 : array_like
        First set of Cartesian coordinates.
    coord2 : array_like or None
        Second set of Cartesian coordinates.
    sigma : float
        Lennard-Jones length scale in coordinate units. Default is ``2.7``.
    epsilon : float
        Lennard-Jones energy scale. Default is ``0.1``.

    Returns
    -------
    numpy.ndarray
        Summed gradient over the second set, with the shape of coord1.
    """
    delta1 = (coord1[:, np.newaxis, :] - coord2[np.newaxis, :, :])
    dist_matrix = distance_matrix(coord1, coord2)
    lj_c = -24 * epsilon * ( (2 * sigma**12 * dist_matrix**(-14)) - (sigma**6 * dist_matrix**(-8)) )
    lj_grad_tr = np.sum(lj_c[:, :, np.newaxis] * delta1, axis=1)
    return lj_grad_tr


def wrap(coord, xhi, xlo, yhi, ylo, zhi, zlo):
    """Wrap Cartesian coordinates into an orthorhombic cell.

    Parameters
    ----------
    coord : array_like
        Cartesian coordinates of shape (n_atoms, 3).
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

    Returns
    -------
    numpy.ndarray
        Floating-point copy of shape (n_atoms, 3) with periodic components in
        [lo, hi).

    Raises
    ------
    ValueError
        If an axis has only one bound or its length is nonfinite or nonpositive.

    Notes
    -----
    Modulo wrapping supports displacements spanning multiple cell lengths.
    Leave both bounds as None to skip an axis.
    """
    wcoord = np.array(coord, dtype=float, copy=True)

    for i, (hi, lo) in enumerate([
        (xhi, xlo),
        (yhi, ylo),
        (zhi, zlo),
    ]):
        # Non-periodic direction
        if hi is None and lo is None:
            continue

        if hi is None or lo is None:
            raise ValueError(
                "Both cell boundaries must be specified."
            )

        length = hi - lo

        if not np.isfinite(length) or length <= 0.0:
            raise ValueError(
                "Cell length must be finite and positive."
            )

        wcoord[:, i] = np.mod(
            wcoord[:, i] - lo, length
        ) + lo

    return wcoord


def wrap_mol(mol, confId=0):
    """Wrap the selected conformer's coordinates into the molecule's cell.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    numpy.ndarray
        Wrapped coordinates of shape (n_atoms, 3), in angstroms.

    Notes
    -----
    The molecule is copied before centering fragments. That centering step uses
    conformer ID 0.
    """
    mol = mol_trans_in_cell(mol)
    coord = np.array(mol.GetConformer(confId).GetPositions())
    return wrap(coord, mol.cell.xhi, mol.cell.xlo, mol.cell.yhi, mol.cell.ylo, mol.cell.zhi, mol.cell.zlo)


def wrap_cubic(coord, length):
    """Wrap coordinates into a cubic cell centered at the origin.

    Parameters
    ----------
    coord : array_like
        Cartesian coordinates.
    length : float
        Positive finite half-length of the cell in the same units as coord. The
        full cell length is twice this value.

    Returns
    -------
    numpy.ndarray
        Wrapped array with the input shape and values in [-length, length).

    Raises
    ------
    ValueError
        If length is nonfinite or nonpositive.

    Notes
    -----
    Modulo wrapping supports displacements spanning multiple cell lengths.
    """
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError(
            "Cell half-length must be finite and positive."
        )

    return np.mod(
        np.asarray(coord, dtype=float) + length,
        2.0 * length
    ) - length


def wrap_cubic_mol(mol, confId=0):
    """Wrap a conformer into a centered cubic cell using ``mol.cell.xhi``.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    numpy.ndarray
        Wrapped coordinates of shape (n_atoms, 3), in angstroms.

    Notes
    -----
    The stored x upper bound is used as the half-length.
    """
    coord = np.array(mol.GetConformer(confId).GetPositions())
    length = mol.cell.xhi
    return wrap_cubic(coord, length)


def mol_trans_in_cell(mol, confId=0):

    """Translate whole molecular fragments into the primary cell.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    rdkit.Chem.Mol
        Deep copy with translated coordinates on the selected conformer.

    Notes
    -----
    Each fragment is translated by whole cell lengths based on its geometric
    center.
    """
    mol_c = utils.deepcopy_mol(mol)
    mol_c = utils.set_mol_id(mol_c)
    n_mol = utils.count_mols(mol_c)
    coord = np.array(mol_c.GetConformer(confId).GetPositions())
    cell_center = [(mol_c.cell.xhi+mol_c.cell.xlo)/2, (mol_c.cell.yhi+mol_c.cell.ylo)/2, (mol_c.cell.zhi+mol_c.cell.zlo)/2]
    mol_coord_list = []

    for i in range(1, n_mol+1):
        mol_coord = []

        for j, atom in enumerate(mol_c.GetAtoms()):
            if i == atom.GetIntProp('mol_id'):
                mol_coord.append(coord[j])

        mol_coord = np.array(mol_coord)
        mol_coord_center = np.mean(mol_coord, axis=0)
        x_shift = round((mol_coord_center[0] - cell_center[0]) / mol_c.cell.dx) * mol_c.cell.dx
        y_shift = round((mol_coord_center[1] - cell_center[1]) / mol_c.cell.dy) * mol_c.cell.dy
        z_shift = round((mol_coord_center[2] - cell_center[2]) / mol_c.cell.dz) * mol_c.cell.dz

        for j, atom in enumerate(mol_c.GetAtoms()):
            if i == atom.GetIntProp('mol_id'):
                coord[j] -= np.array([x_shift, y_shift, z_shift])

    for i in range(mol_c.GetNumAtoms()):
        mol_c.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    return mol_c


def mirror_inversion_mol(mol, confId=0):
    """Reflect a conformer through the xy plane.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.

    Returns
    -------
    rdkit.Chem.Mol
        Deep copy with negated z coordinates.
    """
    mol_c = utils.deepcopy_mol(mol)
    coord = np.array(mol_c.GetConformer(confId).GetPositions())
    coord[:, 2] = coord[:, 2] * -1.0
    for i in range(mol_c.GetNumAtoms()):
        mol_c.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    return mol_c


def molecular_weight(mol, ignore_linker=True):
    """Sum the masses of the explicit atoms.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    ignore_linker : bool
        Exclude hydrogen with isotope number 3 or higher. Default is ``True``.

    Returns
    -------
    float
        Numerical molecular weight in g/mol.
    """
    mol_weight = 0.0
    for atom in mol.GetAtoms():
        if ignore_linker and atom.GetSymbol() == "H" and atom.GetIsotope() >= 3:
            pass
        else:
            mol_weight += atom.GetMass()

    return mol_weight


def get_num_radicals(mol):
    """Sum the explicit atoms' radical-electron counts.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.

    Returns
    -------
    int
        Number of radical electrons.
    """
    nr = 0
    for atom in mol.GetAtoms():
        nr += atom.GetNumRadicalElectrons()
    return nr


def assign_charges(mol, charge='gasteiger', confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='charge', qm_solver='psi4',
    opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br':'6-31G(d)', 'I': 'lanl2dz'}, 
    geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
    charge_method='HF', charge_basis='6-31G(d)', charge_basis_gen={'Br':'6-31G(d)', 'I': 'lanl2dz'},
    total_charge=None, total_multiplicity=None, **kwargs):
    """Assign partial charges to the molecule in place.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate. The quantum models require an existing
        conformer and a configured QM backend.
    charge : {'gasteiger', 'zero', 'RESP', 'ESP', 'Mulliken', 'Lowdin'}
        Case-sensitive charge model selector. Default is ``'gasteiger'``.
    confId : int
        Existing RDKit conformer ID used by quantum methods. Default is ``0``.
    opt : bool
        Optimize geometry before the quantum charge calculation. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is ``'charge'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    charge_method : str
        Using method in the charge calculation.
        Default is ``'HF'``.
    charge_basis : str
        Using basis set in the charge calculation.
        Default is ``'6-31G(d)'``.
    charge_basis_gen : dict
        Using basis set in the charge calculation for each element. Default is
        ``{'Br': '6-31G(d)', 'I': 'lanl2dz'}``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Options forwarded to QMw for quantum models, including memory, thread,
        and SCF settings. Explicit total_charge and total_multiplicity supply
        charge and multiplicity overrides.

    Returns
    -------
    bool
        True on success, or False if the quantum calculation reports an error.

    Raises
    ------
    core.utils.RadonPyError
        If the selected charge model is unsupported or the quantum wrapper cannot be imported.

    Notes
    -----
    Writes ``AtomicCharge`` in elementary charge units. The Gasteiger model
    uses RDKit. The quantum branches run the selected solver, which can write
    log and scratch files, and store model-specific atom properties. If
    ``opt`` is true, optimized coordinates are written to the input conformer
    before the charge calculation. They can remain changed if that later
    calculation fails.
    """

    if charge == 'zero':
        for p in mol.GetAtoms():
            p.SetDoubleProp('AtomicCharge', 0.0)

    elif charge == 'gasteiger':
        Chem.rdPartialCharges.ComputeGasteigerCharges(mol)
        for p in mol.GetAtoms():
            p.SetDoubleProp('AtomicCharge', float(p.GetProp('_GasteigerCharge')))

    elif charge in ['RESP', 'ESP', 'Mulliken', 'Lowdin']:
        if not qm_avail:
            utils.radon_print('Cannot import psi4_wrapper. You can use psi4_wrapper by "conda install -c psi4 psi4 resp dftd3"', level=3)
            return False

        if type(total_charge) is int:
            kwargs['charge'] = total_charge
        if type(total_multiplicity) is int:
            kwargs['multiplicity'] = total_multiplicity

        psi4mol = QMw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir, qm_solver=qm_solver, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen,
                        name=log_name, **kwargs)
        if opt:
            psi4mol.optimize(geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
            if psi4mol.error_flag: return False
            coord = psi4mol.mol.GetConformer(confId).GetPositions()
            for i, atom in enumerate(psi4mol.mol.GetAtoms()):
                mol.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

        psi4mol.method = charge_method
        psi4mol.basis = charge_basis
        psi4mol.basis_gen = charge_basis_gen

        if charge == 'RESP':
            psi4mol.resp()
            if psi4mol.error_flag: return False
            for i, atom in enumerate(psi4mol.mol.GetAtoms()):
                mol.GetAtomWithIdx(i).SetDoubleProp('RESP', atom.GetDoubleProp('RESP'))
                mol.GetAtomWithIdx(i).SetDoubleProp('ESP', atom.GetDoubleProp('ESP'))
                mol.GetAtomWithIdx(i).SetDoubleProp('AtomicCharge', atom.GetDoubleProp('RESP'))

        elif charge == 'ESP':
            psi4mol.resp()
            if psi4mol.error_flag: return False
            for i, atom in enumerate(psi4mol.mol.GetAtoms()):
                mol.GetAtomWithIdx(i).SetDoubleProp('RESP', atom.GetDoubleProp('RESP'))
                mol.GetAtomWithIdx(i).SetDoubleProp('ESP', atom.GetDoubleProp('ESP'))
                mol.GetAtomWithIdx(i).SetDoubleProp('AtomicCharge', atom.GetDoubleProp('ESP'))

        elif charge == 'Mulliken':
            psi4mol.mulliken_charge(recalc=True)
            if psi4mol.error_flag: return False
            for i, atom in enumerate(psi4mol.mol.GetAtoms()):
                mol.GetAtomWithIdx(i).SetDoubleProp('MullikenCharge', atom.GetDoubleProp('MullikenCharge'))
                mol.GetAtomWithIdx(i).SetDoubleProp('AtomicCharge', atom.GetDoubleProp('MullikenCharge'))

        elif charge == 'Lowdin':
            psi4mol.lowdin_charge(recalc=True)
            if psi4mol.error_flag: return False
            for i, atom in enumerate(psi4mol.mol.GetAtoms()):
                mol.GetAtomWithIdx(i).SetDoubleProp('LowdinCharge', atom.GetDoubleProp('LowdinCharge'))
                mol.GetAtomWithIdx(i).SetDoubleProp('AtomicCharge', atom.GetDoubleProp('LowdinCharge'))

        del psi4mol
        gc.collect()

    else:
        utils.radon_print('%s is not implemented in RadonPy.' % (charge), level=3)
        return False

    return True


def charge_neutralize(mol, tol=1e-5):
    """Remove mean charge drift from the stored atomic charges.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    tol : float
        Convergence tolerance for the charge correction. Default is ``1e-05``.

    Returns
    -------
    rdkit.Chem.Mol
        Resulting molecular structure.
    """
    charge = 0.0
    for p in mol.GetAtoms():
        charge += p.GetDoubleProp('AtomicCharge')

    if abs(charge) > tol:
        corr = charge/mol.GetNumAtoms()
        for p in mol.GetAtoms():
            p.SetDoubleProp('AtomicCharge', p.GetDoubleProp('AtomicCharge')-corr)

    return mol


def charge_neutralize2(mol, tol=1e-12, retry=100):
    """Iteratively reduce the total stored atomic charge within a tolerance.

    Charge neutralization

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    tol : float
        Convergence tolerance for the charge correction. Default is ``1e-12``.
    retry : int
        Maximum number of retries. Default is ``100``.

    Returns
    -------
    rdkit.Chem.Mol
        Resulting molecular structure.
    """

    charge = Decimal('%.16e' % 0.0)
    for p in mol.GetAtoms():
        charge += Decimal('%.16e' % (p.GetDoubleProp('AtomicCharge')))

    if abs(charge) > tol:
        for i in range(retry):
            corr = Fraction(charge) / mol.GetNumAtoms()
            for p in mol.GetAtoms():
                p.SetDoubleProp(
                    'AtomicCharge',
                    float(Decimal('%.16e' % p.GetDoubleProp('AtomicCharge'))-Decimal('%.16e' % float(corr)))
                )

            charge_new = Decimal('%.16e' % 0.0)
            for p in mol.GetAtoms():
                charge_new += Decimal('%.16e' % (p.GetDoubleProp('AtomicCharge')))

            if abs(charge_new) < tol:
                break
            elif charge == charge_new:
                break
            else:
                charge = charge_new

        c_sign = charge.as_tuple()['sign']
        c_digit = list(charge.as_tuple()['digits'])
        c_exp = charge.as_tuple()['exponent']

        if c_digit[-1] == 0:
            del c_digit[-1]
            c_exp += 1

        num = int(''.join(c_digit))


    return mol


def set_velocity(mol, temp, d_type='maxwell'):
    """Draw atomic velocities and remove center-of-mass drift.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    temp : float
        Temperature in kelvin.
    d_type : {'maxwell', 'gaussian'}
        Distribution passed to the corresponding velocity sampler. Default is
        ``'maxwell'``.

    Returns
    -------
    rdkit.Chem.Mol
        The input molecule with velocity properties updated.

    Notes
    -----
    Writes double atom properties ``vx``, ``vy``, and ``vz`` in Å/fs in place.
    The mass-weighted mean is subtracted using the atom masses. An unrecognized
    distribution leaves the initial velocities zero.
    """

    vel = np.zeros((mol.GetNumAtoms(), 3))

    if d_type == 'gaussian':
        for i, atom in enumerate(mol.GetAtoms()):
            vel[i, 0], vel[i, 1], vel[i, 2] = gaussian_velocity(temp, atom.GetMass())
    elif d_type == 'maxwell':
        for i, atom in enumerate(mol.GetAtoms()):
            vel[i, 0], vel[i, 1], vel[i, 2] = maxwell_velocity(temp, atom.GetMass())

    # Removing translational move
    masses = np.array([
        atom.GetMass() for atom in mol.GetAtoms()
    ])

    v_com = np.average(vel, axis=0, weights=masses)
    vel -= v_com

    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetDoubleProp('vx', vel[i, 0])
        atom.SetDoubleProp('vy', vel[i, 1])
        atom.SetDoubleProp('vz', vel[i, 2])

    return mol


def gaussian_velocity(temp, mass):
    """Draw an isotropic velocity with a folded-normal speed.

    Parameters
    ----------
    temp : float
        Temperature (K).
    mass : float
        Atomic mass (amu).

    Returns
    -------
    numpy.ndarray
        Three velocity components in Å/fs. Zero mass returns three zeros.

    Notes
    -----
    The speed is the absolute value of a normal draw centered at the RMS
    thermal speed, with standard deviation one tenth that speed. The azimuth
    and cosine of the polar angle are drawn uniformly. Uses NumPy's global
    random state. Use ``set_velocity`` for molecular center-of-mass drift
    removal.
    """
    if mass == 0.0:
        return np.zeros(3)

    kbT = const.kB * temp * const.NA * 1e-7

    v0 = np.sqrt(3 * kbT / mass)
    v = abs(np.random.normal(loc=v0, scale=v0/10))

    # Uniform direction on a sphere
    phi = np.random.uniform(0.0, 2.0*np.pi)
    cos_theta = np.random.uniform(-1.0, 1.0)
    sin_theta = np.sqrt(1.0 - cos_theta**2)

    vx = v * sin_theta * np.cos(phi)
    vy = v * sin_theta * np.sin(phi)
    vz = v * cos_theta

    return np.array([vx, vy, vz])


def maxwell_velocity(temp, mass):
    """Draw a velocity vector from the Maxwell–Boltzmann distribution.

    Parameters
    ----------
    temp : float
        Temperature (K).
    mass : float
        Atomic mass (amu).

    Returns
    -------
    numpy.ndarray
        Three velocity components in Å/fs. Zero mass returns three zeros.

    Notes
    -----
    Each Cartesian component is an independent zero-mean normal draw with
    variance proportional to temperature divided by mass. Uses NumPy's global
    random state. Use ``set_velocity`` for molecular center-of-mass drift
    removal.
    """
    if mass == 0.0:
        return np.zeros(3)

    kbT = const.kB * temp * const.NA * 1e-7
    sigma = np.sqrt(kbT / mass)

    return np.random.normal(
        loc=0.0,
        scale=sigma,
        size=3
    )


def mol_mass(mol):
    """Sum atomic masses including explicit linker atoms.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.

    Returns
    -------
    float
        Molecular mass in unified atomic mass units.
    """
    mass = 0
    for atom in mol.GetAtoms():
        mass += atom.GetMass()
    return mass


def mol_density(mol):
    """Calculate mass density from the modeled atoms and stored cell volume.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.

    Returns
    -------
    float
        Density in g/cm³, or NaN when the molecule has no cell.
    """
    if not hasattr(mol, 'cell'):
        return np.nan
    
    vol = mol.cell.volume * const.ang2cm**3
    mass = mol_mass(mol) / const.NA
    density = mass/vol

    return density


# Experimental
def vdw_volume(mol, confId=0, method='grid', radii='rdkit', gridSpacing=0.2):
    """Estimate van der Waals volume by grid or empirical contributions.

    method = 'grid'
        Computation of van der Waals volume by grid-based method implemented in RDKit

    method = 'bondi'
        Computation of van der Waals volume by accumulation of spherical segments
        Bondi, A. "Van der Waals volumes and radii". J. Phys. Chem. 68(3):441–451 (1964)

        V_vdw = sum( (4/3)*pi*(R_i**3) - sum((1/3)*pi*(h_ij**2)*(3R_i - h_ij)) )
        h_ij = (R_j**2 - (R_i - d_ij)**2/(2*d_ij)

        R_i: van der Waals radii of atom i
        R_j: van der Waals radii of neighbor atom j
        d_ij: Distance between atom i and neighbor atom j

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        Target conformer ID. Default is ``0``.
    method : {'grid', 'bondi'}
        Volume calculation selector. Default is ``'grid'``.
    radii : str
        Van der Waals radii selector used by the grid calculation. Default is
        ``'rdkit'``.
    gridSpacing : float
        Grid spacing in angstroms. Default is ``0.2``.

    Returns
    -------
    float
        Estimated molecular volume in Å³.
    """
    if method == 'grid':
        V_vdw = AllChem.ComputeMolVolume(mol, confId=confId, gridSpacing=gridSpacing)
        return V_vdw

    elif method == 'bondi':
        coord = np.array(mol.GetConformer(confId).GetPositions())
        r = []
        for atom in mol.GetAtoms():
            if radii == 'ff':
                r.append(atom.GetDoubleProp('ff_sigma') * 2**(1/6) / 2)
            elif radii == 'rdkit':
                r.append(Chem.PeriodicTable.GetRvdw(Chem.GetPeriodicTable(), atom.GetAtomicNum()))
        r = np.array(r)

        V_vdw = (4/3)*np.pi*(r**3)

        for atom in mol.GetAtoms():
            r1_vdw = r[atom.GetIdx()]

            for na in atom.GetNeighbors():
                r2_vdw = r[na.GetIdx()]
                d = np.sqrt(np.sum((coord[atom.GetIdx()] - coord[na.GetIdx()])**2))
                h = (r2_vdw**2 - (r1_vdw - d)**2)/(2*d)
                if h <= 0: continue
                v_tmp = (1/3)*np.pi*(h**2)*(3*r1_vdw - h)
                V_vdw[atom.GetIdx()] -= v_tmp
        
        return np.sum(V_vdw)
    
    else:
        utils.radon_print('Illegal input of method = %s' % method, level=3)
        return np.nan


# Experimental
# def vdw_volume2(mol, confId=0, radii='rdkit'):
#     """
#     calc.vdw_volume2

#     Computation of van der Waals volume by accumulation of spherical segments
#     Bondi, A. "Van der Waals volumes and radii". J. Phys. Chem. 68(3):441–451 (1964)

#     V_vdw = sum( (4/3)*pi*(R_i**3) - sum((1/3)*pi*(h_ij**2)*(3R_i - h_ij)) )
#     h_ij = (R_j**2 - (R_i - d_ij)**2/(2*d_ij)

#     R_i: van der Waals radii of atom i
#     R_j: van der Waals radii of neighbor atom j
#     d_ij: Distance between atom i and neighbor atom j

#     Args:
#         mol: RDKit mol object

#     Optional args:
#         confId: Target conformer ID

#     Return:
#         vdw volume (angstrome**3, float)
#     """

#     coord = np.array(mol.GetConformer(confId).GetPositions())
#     d_ij = distance_matrix(coord)
#     bmat = Chem.GetAdjacencyMatrix(mol)
#     r = []
#     for atom in mol.GetAtoms():
#         if radii == 'ff':
#             r.append(atom.GetDoubleProp('ff_sigma') * 2**(1/6) / 2)
#         elif radii == 'rdkit':
#             r.append(Chem.PeriodicTable.GetRvdw(Chem.GetPeriodicTable(), atom.GetAtomicNum()))
#     r = np.array(r)

#     V_vdw = (4/3)*np.pi*np.sum(r**3)
#     with np.errstate(divide='ignore', invalid='ignore'):
#         h_ij = np.where(d_ij > 0.0, (r.reshape(-1,1)**2 - (r - d_ij)**2)/(2*d_ij), 0.0)
#     V_cap = (np.pi/3)*np.where((h_ij > 0.0) & (bmat == 1), (h_ij**2)*(3*r - h_ij), 0.0)
#     V_vdw -= np.sum(V_cap)

#     return V_vdw


# Experimental
def fractional_free_volume(mol, confId=0, gridSpacing=0.2, method='grid'):
    """Estimate fractional free volume from the cell and van der Waals volume.

    Computation of fractional free volume
    ffv = (V_cell - 1.3*V_vdw) / V_cell

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        Target conformer ID. Default is ``0``.
    gridSpacing : float
        Grid spacing of molecular volume computation. Default is ``0.2``.
    method : str
        Bondi or grid. Default is ``'grid'``.

    Returns
    -------
    float
        Dimensionless fractional free volume. Returns NaN if no cell is
        assigned.
    """

    if not hasattr(mol, 'cell'):
        utils.radon_print('The cell attribute of the input Mol object is undefined', level=2)
        return np.nan

    #coord = wrap_mol(mol, confId=confId)

    #conf = Chem.rdchem.Conformer(mol.GetNumAtoms())
    #conf.Set3D(True)
    #for i in range(mol.GetNumAtoms()):
    #    conf.SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))
    #conf_id = mol.AddConformer(conf, assignId=True)

    V_vdw = vdw_volume(mol, confId=confId, method=method, gridSpacing=gridSpacing)
    ffv = (mol.cell.volume - 1.3*V_vdw) / mol.cell.volume

    return ffv


def conformation_search(mol, ff=None, nconf=1000, dft_nconf=0, etkdg_ver=2, rmsthresh=0.5, tfdthresh=0.02, clustering='TFD',
        qm_solver='psi4', opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'},
        geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO', log_name='mol', solver='lammps', solver_path=None, work_dir=None, tmp_dir=None,
        etkdg_omp=-1, psi4_omp=-1, psi4_mp=0, omp=1, mpi=-1, gpu=0, mm_mp=0, memory=1000,
        total_charge=None, total_multiplicity=None, **kwargs):
    """Embed, optimize, cluster, and rank conformers.

    Conformation search

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    ff : object
        Force field instance. If None, MMFF94 optimization is carried out by
        RDKit. Default is ``None``.
    nconf : int
        Number of generating conformations. Default is ``1000``.
    dft_nconf : int
        Number of conformations for DFT optimization.
        Default is ``0``.
    etkdg_ver : int
        RDKit ETKDG embedding version selector. Default is ``2``.
    rmsthresh : float
        RMSD threshold in angstroms for RMSD-based conformer clustering.
        Default is ``0.5``.
    tfdthresh : float
        Torsion-fingerprint dissimilarity threshold for TFD clustering. Default
        is ``0.02``.
    clustering : str
        Conformer clustering criterion, such as TFD or RMSD. Default is
        ``'TFD'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    log_name : str
        Base name used for solver log output. Default is ``'mol'``.
    solver : str
        Lammps. Default is ``'lammps'``.
    solver_path : str or None
        File path of solver. Default is ``None``.
    work_dir : str or None
        Path of work directory. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    etkdg_omp : int
        Number of threads of OpenMP in ETKDG of RDkit. Default is ``-1``.
    psi4_omp : int
        Number of threads of OpenMP in Psi4. Default is ``-1``.
    psi4_mp : int
        Number of parallel execution of Psi4 in DFT optimization. Default is
        ``0``.
    omp : int
        Number of threads of OpenMP in LAMMPS. Default is ``1``.
    mpi : int
        Number of MPI process in LAMMPS. Default is ``-1``.
    gpu : int
        Number of GPU in LAMMPS. Default is ``0``.
    mm_mp : int
        Number of parallel execution of LAMMPS or RDKit in MM optimization.
        Default is ``0``.
    memory : int
        Memory limit in megabytes for the solver run. Default is ``1000``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``QMw``.

    Returns
    -------
    mol : rdkit.Chem.Mol
        Molecule containing the retained conformers.
    energies : numpy.ndarray
        Energy data from the selected optimization levels, ordered with the
        returned conformers.
    """

    mol_c = utils.deepcopy_mol(mol)

    if etkdg_ver == 3:
        etkdg = AllChem.ETKDGv3()
    elif etkdg_ver == 2:
        etkdg = AllChem.ETKDGv2()
    elif etkdg_ver == 1:
        etkdg = AllChem.ETKDG()
    else:
        utils.radon_print('Illegal input of etkdg_ver = %s' % clustering, level=3)
        return mol_c, np.array([])

    if etkdg_omp < 0:
        etkdg_omp = utils.cpu_count()
    if psi4_omp < 0:
        psi4_omp = utils.cpu_count()
    if mpi < 0 and omp == 1:
        mpi = utils.cpu_count()
    if mpi == 1 and omp < 0:
        omp = utils.cpu_count()

    if tmp_dir is None: tmp_dir = work_dir

    etkdg.pruneRmsThresh = rmsthresh
    etkdg.numThreads = etkdg_omp
    AllChem.EmbedMultipleConfs(mol_c, nconf, etkdg)
    nconf = mol_c.GetNumConformers()
    utils.radon_print('%i conformers were generated.' % nconf)

    energies = []
    dft_energies = []
    e_res = []
    e_dft_res = []

    # Optimization conformers by MM
    utils.radon_print('Start optimization of %i conformers by MM level.' % nconf, level=1)
    if ff and MD_avail:
        # Using LAMMPS
        ff.ff_assign(mol_c, charge='gasteiger')

        # Parallel execution of psi4 optimizations
        #if mm_mp > 0 and mpi > 0 and nconf > 1:
        #    utils.radon_print('Parallel method: MPMD')
        #    mol_c, energy, _ = md.quick_min_all(mol_c, min_style='cg', tmp_clear=False, solver=solver, solver_path=solver_path,
        #                                        work_dir=tmp_dir, omp=omp, mpi=mpi, gpu=gpu, mp=mm_mp)
        #    for i, e in enumerate(energy):
        #        energies.append((e, i))

        if (mm_mp > 0 or const.mpi4py_avail) and nconf > 1:
            utils.picklable(mol_c)
            c = utils.picklable_const()
            args = [(mol_c, i, solver, solver_path, tmp_dir, omp, mpi, gpu, c) for i in range(nconf)]

            # mpi4py
            if const.mpi4py_avail:
                utils.radon_print('Parallel method: mpi4py')
                with MPIPoolExecutor(max_workers=mm_mp) as executor:
                    results = executor.map(_conf_search_lammps_worker, args)

                    for i, res in enumerate(results):
                        energies.append((res[0], i))
                        coord = res[1]
                        for j, atom in enumerate(mol_c.GetAtoms()):
                            mol_c.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))

            # concurrent.futures
            else:
                utils.radon_print('Parallel method: concurrent.futures.ProcessPoolExecutor')
                with confu.ProcessPoolExecutor(max_workers=mm_mp) as executor:
                    results = executor.map(_conf_search_lammps_worker, args)

                    for i, res in enumerate(results):
                        energies.append((res[0], i))
                        coord = res[1]
                        for j, atom in enumerate(mol_c.GetAtoms()):
                            mol_c.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))

        # Sequential execution of MM optimizations
        else:
            for i in tqdm(range(nconf), desc='[Conformation search]', disable=const.tqdm_disable):
                mol_c, energy, _ = md.quick_min(mol_c, confId=i, min_style='cg', solver=solver,
                                                solver_path=solver_path, work_dir=tmp_dir, omp=omp, mpi=mpi, gpu=gpu)
                energies.append((energy, i))

    else:
        # Using RDKit
        prop = AllChem.MMFFGetMoleculeProperties(mol_c)

        # Parallel execution of RDKit optimizations
        if (mm_mp > 0 or const.mpi4py_avail) and nconf > 1:
            utils.picklable(mol_c)
            c = utils.picklable_const()
            args = [(mol_c, prop, i, c) for i in range(nconf)]

            # mpi4py
            if const.mpi4py_avail:
                utils.radon_print('Parallel method: mpi4py')
                with MPIPoolExecutor(max_workers=mm_mp) as executor:
                    results = executor.map(_conf_search_rdkit_worker, args)

                    for i, res in enumerate(results):
                        energies.append((res[0], i))
                        coord = res[1]
                        for j, atom in enumerate(mol_c.GetAtoms()):
                            mol_c.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))

            # concurrent.futures
            else:
                utils.radon_print('Parallel method: concurrent.futures.ProcessPoolExecutor')
                with confu.ProcessPoolExecutor(max_workers=mm_mp) as executor:
                    results = executor.map(_conf_search_rdkit_worker, args)

                    for i, res in enumerate(results):
                        energies.append((res[0], i))
                        coord = res[1]
                        for j, atom in enumerate(mol_c.GetAtoms()):
                            mol_c.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))

        # Sequential execution of RDKit optimizations
        else:
            for i in tqdm(range(nconf), desc='[Conformation search]', disable=const.tqdm_disable):
                mmff = AllChem.MMFFGetMoleculeForceField(mol_c, prop, confId=i)
                mmff.Minimize()
                energies.append((mmff.CalcEnergy(), i))

    # Sort by MM energy
    energies = np.array(energies)
    energies = energies[np.argsort(energies[:, 0])]
    e_res = energies[:, 0]
    for i in range(nconf):
        mol_c.GetConformer(i).SetId(i+nconf)
    for i, cid in enumerate(energies):
        mol_c.GetConformer(int(cid[1]+nconf)).SetId(i)

    # Clustering by RMS or TFD matrix
    if clustering is not None:
        skip_flag = False
        if clustering == 'RMS':
            rmsmat = AllChem.GetConformerRMSMatrix(mol_c, prealigned=False)
            clusters = Butina.ClusterData(rmsmat, nconf, rmsthresh, isDistData=True, reordering=True)
        elif clustering == 'TFD':
            try:
                tfdmat = TorsionFingerprints.GetTFDMatrix(mol_c)
                clusters = Butina.ClusterData(tfdmat, nconf, tfdthresh, isDistData=True, reordering=True)
            except IndexError:
                utils.radon_print('Skip the clustering.')
                skip_flag = True
        else:
            utils.radon_print('Illegal input of clustering = %s' % clustering, level=3)
            Chem.SanitizeMol(mol_c)
            return mol_c, e_res

        if not skip_flag:
            utils.radon_print('Clusters:%s' % str(clusters))
            idx_list = []
            for cl in clusters:
                cl = list(cl)
                if len(cl) > 1:
                    idx = min(cl)
                    idx_list.append(idx)
                    cl.remove(idx)
                    for conf_id in cl:
                        mol_c.RemoveConformer(conf_id)
                else:
                    idx_list.append(cl[0])
            idx_list.sort()

            e_res_new = np.zeros_like(idx_list, dtype=float)
            utils.radon_print('%i conformers were reduced to %i conformers by clustering.' % (nconf, len(idx_list)))
        
            for cid in idx_list:
                mol_c.GetConformer(cid).SetId(cid+nconf)
            for i, cid in enumerate(idx_list):
                mol_c.GetConformer(cid+nconf).SetId(i)
                e_res_new[i] = e_res[cid]
                utils.radon_print('Changing conformer ID %i -> %i' % (cid, i))
        else:
            e_res_new = e_res[:]
    else:
        e_res_new = e_res[:]

    Chem.SanitizeMol(mol_c)
    nconf_new = mol_c.GetNumConformers()
    re_energy = np.array(e_res_new)

    # DFT optimization of conformers
    if dft_nconf > 0:
        opt_success = 0
        if not qm_avail:
            utils.radon_print('Cannot import psi4_wrapper. You can use psi4_wrapper by "conda install -c psi4 psi4 resp dftd3"', level=3)
            Chem.SanitizeMol(mol_c)
            return mol_c, re_energy

        if type(total_charge) is int:
            kwargs['charge'] = total_charge
        if type(total_multiplicity) is int:
            kwargs['multiplicity'] = total_multiplicity

        if dft_nconf > nconf_new: dft_nconf = nconf_new
        psi4mol = QMw(mol_c, work_dir=work_dir, tmp_dir=tmp_dir, omp=psi4_omp, qm_solver=qm_solver, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen,
                        memory=memory, **kwargs)

        utils.radon_print('Start optimization of %i conformers by DFT level.' % dft_nconf, level=1)

        # Parallel execution of psi4 optimizations
        if (psi4_mp > 0 or const.mpi4py_avail) and dft_nconf > 1:
            utils.picklable(mol_c)
            c = utils.picklable_const()
            args = [(mol_c, i, work_dir, tmp_dir, psi4_omp, qm_solver, opt_method, opt_basis, opt_basis_gen, log_name,
                    geom_iter, geom_conv, geom_algorithm, memory, kwargs, c) for i in range(dft_nconf)]

            # mpi4py
            if const.mpi4py_avail:
                utils.radon_print('Parallel method: mpi4py')
                with MPIPoolExecutor(max_workers=psi4_mp) as executor:
                    results = executor.map(_conf_search_psi4_worker, args)

                    for i, res in enumerate(results):
                        dft_energies.append((res[0], i))
                        coord = res[1]
                        for j, atom in enumerate(psi4mol.mol.GetAtoms()):
                            psi4mol.mol.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))
                        opt_success += 1 if not res[2] else 0

            # concurrent.futures
            else:
                utils.radon_print('Parallel method: concurrent.futures.ProcessPoolExecutor')
                if psi4_mp == 1:
                    for i, arg in enumerate(args):
                        with confu.ProcessPoolExecutor(max_workers=psi4_mp, mp_context=MP.get_context('spawn')) as executor:
                            results = executor.map(_conf_search_psi4_worker, [arg])

                        for res in results:
                            dft_energies.append((res[0], i))
                            coord = res[1]
                            for j, atom in enumerate(psi4mol.mol.GetAtoms()):
                                psi4mol.mol.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))
                            opt_success += 1 if not res[2] else 0

                else:
                    with confu.ProcessPoolExecutor(max_workers=psi4_mp, mp_context=MP.get_context('spawn')) as executor:
                        results = executor.map(_conf_search_psi4_worker, args)

                        for i, res in enumerate(results):
                            dft_energies.append((res[0], i))
                            coord = res[1]
                            for j, atom in enumerate(psi4mol.mol.GetAtoms()):
                                psi4mol.mol.GetConformer(i).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))
                            opt_success += 1 if not res[2] else 0

            utils.restore_picklable(mol_c)

        # Sequential execution of psi4 optimizations
        else:
            for i in tqdm(range(dft_nconf), desc='[DFT optimization]', disable=const.tqdm_disable):
                utils.radon_print('DFT optimization of conformer %i' % i)
                psi4mol.confId = i
                psi4mol.name = '%s_conf_search_%i' % (log_name, i)
                energy, _ = psi4mol.optimize(ignore_conv_error=True, geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
                if not psi4mol.error_flag:
                    opt_success += 1
                dft_energies.append((energy, i))

        if opt_success == 0:
            utils.radon_print('All conformers were failed to optimize geometry. Return the results of the MM optimization.', level=2)
            Chem.SanitizeMol(mol_c)
            return mol_c, re_energy

        # Sort by DFT energy
        utils.radon_print('Conformer IDs were sorted by DFT energy.')
 
        dft_energies = np.array(dft_energies)
        e_dft_res = dft_energies[:, 0]
        dft_energies = dft_energies[np.argsort(dft_energies[:, 0])]
        re_energy = np.full((len(e_res_new), 2), np.nan, dtype=float)

        for i in range(dft_nconf):
            psi4mol.mol.GetConformer(i).SetId(i+nconf_new)
        for i, cid in enumerate(dft_energies):
            psi4mol.mol.GetConformer(int(cid[1]+nconf_new)).SetId(i)
            re_energy[i, 0] = e_dft_res[int(cid[1])]
            re_energy[i, 1] = e_res_new[int(cid[1])]
            utils.radon_print('Changing conformer ID %i -> %i' % (int(cid[1]), i))
        if nconf_new > dft_nconf:
            re_energy[dft_nconf:, 1] = e_res_new[dft_nconf:]

        return_mol = utils.deepcopy_mol(psi4mol.mol)
        del psi4mol
        gc.collect()
        Chem.SanitizeMol(return_mol)
        return return_mol, re_energy

    else:
        Chem.SanitizeMol(mol_c)
        return mol_c, re_energy


def _conf_search_lammps_worker(args):
    """Process a conformer search LAMMPS task in a worker process.

    Parameters
    ----------
    args : tuple
        Packed inputs in order: ``mol``, ``confId``, ``solver``,
        ``solver_path``, ``work_dir``, ``omp``, ``mpi``, ``gpu``, ``c``.

    Returns
    -------
    tuple
        In order: ``energy``, ``coord``.
    """
    mol, confId, solver, solver_path, work_dir, omp, mpi, gpu, c = args
    utils.restore_const(c)

    utils.radon_print('Worker process %i start on %s. PID: %i' % (confId, socket.gethostname(), os.getpid()))

    utils.restore_picklable(mol)
    mol, energy, coord = md.quick_min(mol, confId=confId, min_style='cg', idx=confId, tmp_clear=True,
                        solver=solver, solver_path=solver_path, work_dir=work_dir, omp=omp, mpi=mpi, gpu=gpu)

    gc.collect()

    return energy, coord


def _conf_search_rdkit_worker(args):
    """Process a conformer search rdkit task in a worker process.

    Parameters
    ----------
    args : tuple
        Packed inputs in order: ``mol``, ``prop``, ``confId``, ``c``.

    Returns
    -------
    tuple
        In order: ``energy``, ``coord``.
    """
    mol, prop, confId, c = args
    utils.restore_const(c)

    utils.radon_print('Worker process %i start on %s. PID: %i' % (confId, socket.gethostname(), os.getpid()))
    
    utils.restore_picklable(mol)
    mmff = AllChem.MMFFGetMoleculeForceField(mol, prop, confId=confId)
    mmff.Minimize()
    energy = mmff.CalcEnergy()
    coord = np.array(mmff.Positions())

    gc.collect()

    return energy, coord


def _conf_search_psi4_worker(args):
    """Process a conformer search psi4 task in a worker process.

    Parameters
    ----------
    args : tuple
        Packed inputs in order: ``mol``, ``confId``, ``work_dir``, ``tmp_dir``,
        ``psi4_omp``, ``qm_solver``, ``opt_method``, ``opt_basis``,
        ``opt_basis_gen``, ``log_name``, ``geom_iter``, ``geom_conv``,
        ``geom_algorithm``, ``memory``, ``kwargs``, ``c``.

    Returns
    -------
    tuple
        In order: ``energy``, ``coord``, ``error_flag``.
    """
    mol, confId, work_dir, tmp_dir, psi4_omp, qm_solver, opt_method, opt_basis, opt_basis_gen, log_name, geom_iter, geom_conv, geom_algorithm, memory, kwargs, c = args
    utils.restore_const(c)

    utils.radon_print('Worker process %i start on %s. PID: %i' % (confId, socket.gethostname(), os.getpid()))

    error_flag = False
    utils.restore_picklable(mol)
    psi4mol = QMw(mol, work_dir=work_dir, tmp_dir=tmp_dir, omp=psi4_omp, qm_solver=qm_solver, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen,
                    memory=memory, **kwargs)
    psi4mol.confId = confId
    psi4mol.name = '%s_conf_search_%i' % (log_name, confId)
    utils.radon_print('DFT optimization of conformer %i' % psi4mol.confId)

    energy, coord = psi4mol.optimize(ignore_conv_error=True, geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
    error_flag = psi4mol.error_flag

    del psi4mol
    gc.collect()

    return energy, coord, error_flag


def refractive_index(polarizability, density, mol_weight, ratio=None):
    """Estimate refractive index with the Lorentz–Lorenz relation.

    Parameters
    ----------
    polarizability : float, int, list or numpy.ndarray
        Polarizability in Å³ for one component, or a one-dimensional series
        with one value per component.
    density : float
        Mass density in g/cm³.
    mol_weight : float, int, list or numpy.ndarray
        Molar mass in g/mol for one component, or a one-dimensional series
        in the same order as ``polarizability``.
    ratio : list, numpy.ndarray or None
        One composition weight per component, in the same order as
        ``polarizability`` and ``mol_weight``. Default is ``None``, which
        broadcasts a unit weight to every component.

    Returns
    -------
    float
        Dimensionless refractive index.

    Notes
    -----
    The Lorentz–Lorenz model uses a scalar polarizability for an isotropic
    material. Supply consistent component values, a corresponding bulk
    density, and weights with a nonzero weighted molar mass. Lists of weights
    are divided by their sum. NumPy weight arrays are used directly. A common
    nonzero weight factor cancels in the ratio of weighted polarizability to
    weighted molar mass where these operations are defined.

    The calculation does not explicitly validate matching lengths, negative
    weights, or a zero sum of weights. A zero denominator or a square-root
    argument outside the real domain can produce NaN or infinity.

    Examples
    --------
    >>> round(float(refractive_index(10, 1.0, 100)), 4)
    1.4185
    >>> round(float(refractive_index([10, 12], 1.0, [100, 120], [1, 3])), 4)
    1.4185
    """

    if type(polarizability) is float or type(polarizability) is int:
        polarizability = np.array([polarizability])
    elif type(polarizability) is list:
        polarizability = np.array(polarizability)

    if type(mol_weight) is float or type(mol_weight) is int:
        mol_weight = np.array([mol_weight])
    elif type(mol_weight) is list:
        mol_weight = np.array(mol_weight)

    if ratio is None:
        ratio = np.array([1])
    elif type(ratio) is list:
        ratio = np.array(ratio / np.sum(ratio))

    alpha = polarizability * const.ang2cm**3    # angstrom^3 -> cm^3
    phi = (4*np.pi*density*const.NA/3) * np.sum(alpha*ratio)/np.sum(mol_weight*ratio)   # (g cm^-3) * (mol^-1) * (cm^3) / (g mol^-1)
    ri = np.sqrt((1+2*phi)/(1-phi))

    return ri


def thermal_diffusivity(tc, density, Cp):
    """Calculate thermal diffusivity from conductivity, density, and heat
    capacity.

    Parameters
    ----------
    tc : float
        Thermal conductivity in W/(m K).
    density : float
        Mass density in g/cm³.
    Cp : float
        Isobaric heat capacity in J/(kg K).

    Returns
    -------
    float
        Thermal diffusivity in m²/s.
    """
    td = tc / (density * 1e3 * Cp)
    return td


def set_charge_matrix(mol, ff):
    """Build and store the matrix of scaled pair charge products.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule with a double ``AtomicCharge`` property on each atom, in
        elementary charge units. If ``mol.atoms12`` already exists,
        ``atoms12``, ``atoms13``, and ``atoms14`` must all be available.
    ff : object
        Force-field object with ``param.c_c12``, ``param.c_c13``, and
        ``param.c_c14`` scaling factors for the three special-bond lists.

    Returns
    -------
    numpy.ndarray
        Matrix of squared charge units with shape (n_atoms, n_atoms) in
        RDKit atom order.

    Notes
    -----
    Creates the special-bond lists with ``set_special_bonds`` when
    ``mol.atoms12`` is absent. Stores or overwrites ``mol.charge_matrix``.
    """
    if not hasattr(mol, 'atoms12'): set_special_bonds(mol)
    charge_matrix = np.zeros( (len(mol.GetAtoms()), len(mol.GetAtoms())) )

    for i, p1 in enumerate(mol.GetAtoms()):
        for j, p2 in enumerate(mol.GetAtoms()):
            charge_matrix[i,j] = p1.GetDoubleProp('AtomicCharge') * p2.GetDoubleProp('AtomicCharge')
            
            if p2.GetIdx() in mol.atoms12[p1.GetIdx()]:
                charge_matrix[i,j] *= ff.param.c_c12
            elif p2.GetIdx() in mol.atoms13[p1.GetIdx()]:
                charge_matrix[i,j] *= ff.param.c_c13
            elif p2.GetIdx() in mol.atoms14[p1.GetIdx()]:
                charge_matrix[i,j] *= ff.param.c_c14

    setattr(mol, 'charge_matrix', charge_matrix)

    return charge_matrix


def set_lj_matrix(mol, ff):
    """Mix and store the Lennard-Jones pair coefficients.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule with double ``ff_sigma`` and ``ff_epsilon`` atom properties.
        If ``mol.atoms12`` already exists, ``atoms12``, ``atoms13``, and
        ``atoms14`` must all be available.
    ff : object
        Force-field object with ``param.lj_c12``, ``param.lj_c13``, and
        ``param.lj_c14`` scaling factors for the three special-bond lists.

    Returns
    -------
    tuple of numpy.ndarray
        Epsilon and sigma, in that order, each with shape (n_atoms, n_atoms)
        in RDKit atom order and in the units of the corresponding atom
        property.

    Notes
    -----
    Sigma uses an arithmetic mean and epsilon uses a geometric mean.
    Special-bond scaling is applied to epsilon. Creates the special-bond
    lists with ``set_special_bonds`` when ``mol.atoms12`` is absent. Stores
    or overwrites ``mol.lj_epsilon_matrix`` and ``mol.lj_sigma_matrix``.
    """
    if not hasattr(mol, 'atoms12'): set_special_bonds(mol)
    lj_epsilon_matrix = np.zeros( (len(mol.GetAtoms()), len(mol.GetAtoms())) )
    lj_sigma_matrix = np.zeros( (len(mol.GetAtoms()), len(mol.GetAtoms())) )

    for i, p1 in enumerate(mol.GetAtoms()):
        for j, p2 in enumerate(mol.GetAtoms()):
            lj_sigma_matrix[i,j] = (p1.GetDoubleProp('ff_sigma') + p2.GetDoubleProp('ff_sigma')) / 2
            lj_epsilon_matrix[i,j] = sqrt(p1.GetDoubleProp('ff_epsilon') * p2.GetDoubleProp('ff_epsilon'))

            if p2.GetIdx() in mol.atoms12[p1.GetIdx()]:
                lj_epsilon_matrix[i,j] *= ff.param.lj_c12
            elif p2.GetIdx() in mol.atoms13[p1.GetIdx()]:
                lj_epsilon_matrix[i,j] *= ff.param.lj_c13
            elif p2.GetIdx() in mol.atoms14[p1.GetIdx()]:
                lj_epsilon_matrix[i,j] *= ff.param.lj_c14

    setattr(mol, 'lj_epsilon_matrix', lj_epsilon_matrix)
    setattr(mol, 'lj_sigma_matrix', lj_sigma_matrix)

    return lj_epsilon_matrix, lj_sigma_matrix


def set_charge_lj_matrix(mol, ff):
    """Build and store charge-product and Lennard-Jones pair matrices.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule with double ``AtomicCharge``, ``ff_sigma``, and ``ff_epsilon``
        atom properties. If ``mol.atoms12`` already exists, ``atoms12``,
        ``atoms13``, and ``atoms14`` must all be available.
    ff : object
        Force-field object with ``param.c_c12``, ``param.c_c13``,
        ``param.c_c14``, ``param.lj_c12``, ``param.lj_c13``, and
        ``param.lj_c14`` scaling factors.

    Returns
    -------
    tuple of numpy.ndarray
        Charge products, epsilon, and sigma in that order. Each matrix has
        shape (n_atoms, n_atoms) in RDKit atom order.

    Notes
    -----
    Mixes sigma arithmetically and epsilon geometrically. Special-bond
    scaling is applied to charge products and epsilon. Creates the
    special-bond lists with ``set_special_bonds`` when ``mol.atoms12`` is
    absent. Stores or overwrites ``mol.charge_matrix``,
    ``mol.lj_epsilon_matrix``, and ``mol.lj_sigma_matrix``.
    """
    if not hasattr(mol, 'atoms12'): set_special_bonds(mol)
    charge_matrix = np.zeros( (len(mol.GetAtoms()), len(mol.GetAtoms())) )
    lj_epsilon_matrix = np.zeros( (len(mol.GetAtoms()), len(mol.GetAtoms())) )
    lj_sigma_matrix = np.zeros( (len(mol.GetAtoms()), len(mol.GetAtoms())) )

    for i, p1 in enumerate(mol.GetAtoms()):
        for j, p2 in enumerate(mol.GetAtoms()):
            charge_matrix[i,j] = p1.GetDoubleProp('AtomicCharge') * p2.GetDoubleProp('AtomicCharge')
            lj_sigma_matrix[i,j] = (p1.GetDoubleProp('ff_sigma') + p2.GetDoubleProp('ff_sigma')) / 2
            lj_epsilon_matrix[i,j] = sqrt(p1.GetDoubleProp('ff_epsilon') * p2.GetDoubleProp('ff_epsilon'))

            if p2.GetIdx() in mol.atoms12[p1.GetIdx()]:
                charge_matrix[i,j] *= ff.param.c_c12
                lj_epsilon_matrix[i,j] *= ff.param.lj_c12
            elif p2.GetIdx() in mol.atoms13[p1.GetIdx()]:
                charge_matrix[i,j] *= ff.param.c_c13
                lj_epsilon_matrix[i,j] *= ff.param.lj_c13
            elif p2.GetIdx() in mol.atoms14[p1.GetIdx()]:
                charge_matrix[i,j] *= ff.param.c_c14
                lj_epsilon_matrix[i,j] *= ff.param.lj_c14

    setattr(mol, 'charge_matrix', charge_matrix)
    setattr(mol, 'lj_epsilon_matrix', lj_epsilon_matrix)
    setattr(mol, 'lj_sigma_matrix', lj_sigma_matrix)

    return charge_matrix, lj_epsilon_matrix, lj_sigma_matrix


def set_special_bonds(mol):
    """Populate the molecule's special-bond neighbor lists.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule with RDKit bond connectivity. The routine creates or
        overwrites ``atoms12``, ``atoms13``, and ``atoms14`` in place.

    Returns
    -------
    bool
        True after populating the lists.

    Notes
    -----
    The lists are indexed in RDKit atom order and contain
    unique zero-based atom indices at shortest bond
    distances of one, two, and three, respectively.
    The originating atom is excluded.
    """
    setattr(mol, 'atoms12', [])
    setattr(mol, 'atoms13', [])
    setattr(mol, 'atoms14', [])

    for p in mol.GetAtoms():
        atoms12 = []
        atoms13 = []
        atoms14 = []

        for pb in p.GetNeighbors():
            atoms12.append(pb.GetIdx())

        for pb in p.GetNeighbors():
            for pbb in pb.GetNeighbors():
                idx = pbb.GetIdx()

                if idx == p.GetIdx():
                    continue
                if idx in atoms12 or idx in atoms13:
                    continue

                atoms13.append(idx)

        for pb in p.GetNeighbors():
            for pbb in pb.GetNeighbors():
                for pbbb in pbb.GetNeighbors():
                    idx = pbbb.GetIdx()

                    if idx == p.GetIdx():
                        continue
                    if idx in atoms12 or idx in atoms13:
                        continue
                    if idx in atoms14:
                        continue

                    atoms14.append(idx)

        mol.atoms12.append(atoms12)
        mol.atoms13.append(atoms13)
        mol.atoms14.append(atoms14)

    return True


def energy_mm(mol, diele=1.0, coord=None, confId=0, **kwargs):
    """Evaluate molecular mechanics energy components at supplied coordinates.

    Calculate energy by molecular mechanics

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit Mol object (requiring force field assignment and 3D position).
    diele : float
        Dielectric constants. Default is ``1.0``.
    coord : array_like or None
        Atomic coordinates (ndarray (size(n, 3)), angstrom). Default is
        ``None``.
    confId : int
        Target conformer ID. Default is ``0``.
    **kwargs : dict
        Read here: ``bond`` (default ``True``), ``angle`` (default ``True``),
        ``dihedral`` (default ``True``), ``improper`` (default ``True``),
        ``coulomb`` (default ``True``), ``lj`` (default ``True``).

    Returns
    -------
    tuple
        Total, bond, angle, dihedral, improper, Coulomb, and Lennard-Jones
        energies, in that order.
    """

    calc_bond = kwargs.get('bond', True)
    calc_angle = kwargs.get('angle', True)
    calc_dihedral = kwargs.get('dihedral', True)
    calc_improper = kwargs.get('improper', True)
    calc_coulomb = kwargs.get('coulomb', True)
    calc_lj = kwargs.get('lj', True)

    energy_bond = 0.0
    energy_angle = 0.0
    energy_dihedral = 0.0
    energy_improper = 0.0
    energy_coulomb = 0.0
    energy_lj = 0.0
        
    if coord is None: coord = mol.GetConformer(confId).GetPositions()
    dist_matrix = distance_matrix(coord)

    for i, p in enumerate(mol.GetAtoms()):
        p.SetDoubleProp('x', coord[i, 0])
        p.SetDoubleProp('y', coord[i, 1])
        p.SetDoubleProp('z', coord[i, 2])
    
    if calc_bond:
        for b in mol.GetBonds():
            length = dist_matrix[b.GetBeginAtom().GetIdx(), b.GetEndAtom().GetIdx()]
            energy_bond += b.GetDoubleProp('ff_k')*( (length - b.GetDoubleProp('ff_r0'))**2 )
            
    if calc_angle:
        for ang in mol.angles.values():
            theta = angle(mol.GetAtomWithIdx(ang.a), mol.GetAtomWithIdx(ang.b), mol.GetAtomWithIdx(ang.c), rad=True)
            energy_angle += ang.ff.k*( (theta - ang.ff.theta0_rad)**2 )
            
    if calc_dihedral:
        for dih in mol.dihedrals.values():
            phi = dihedral(mol.GetAtomWithIdx(dih.a), mol.GetAtomWithIdx(dih.b), mol.GetAtomWithIdx(dih.c), mol.GetAtomWithIdx(dih.d), rad=True)
            energy_dihedral += np.sum(dih.ff.k*(1.0 + np.cos(dih.ff.n*phi - dih.ff.d0_rad)))
                
    if calc_improper:
        for imp in mol.impropers.values():
            phi = dihedral(mol.GetAtomWithIdx(imp.a), mol.GetAtomWithIdx(imp.b), mol.GetAtomWithIdx(imp.c), mol.GetAtomWithIdx(imp.d), rad=True)
            energy_improper += imp.ff.k*(1.0 + imp.ff.d0*cos(imp.ff.n*phi))
    
    if calc_coulomb:
        energy_coulomb = np.sum( np.divide(mol.charge_matrix, dist_matrix, out=np.zeros_like(mol.charge_matrix), where=dist_matrix!=0) ) / 2
        energy_coulomb = energy_coulomb / diele * const.bohr2ang * const.au2kcal

    if calc_lj:
        sigma_div = np.divide(mol.lj_sigma_matrix, dist_matrix, out=np.zeros_like(mol.lj_sigma_matrix), where=dist_matrix!=0)
        energy_lj = np.sum( 4*mol.lj_epsilon_matrix*(sigma_div**12 - sigma_div**6) ) / 2
    
    energy = energy_bond + energy_angle + energy_dihedral + energy_improper + energy_coulomb + energy_lj
    
    return energy, energy_bond, energy_angle, energy_dihedral, energy_improper, energy_coulomb, energy_lj

