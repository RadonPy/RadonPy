#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# ff.ff_class module
# ******************************************************************************

"""Represent bonded force-field terms and their serialized coefficients."""
import numpy as np

__version__ = '1.0b1'


class Angle_harmonic():
    """Store the harmonic angle parameters.

    Parameters
    ----------
    ff_type : str or None
        Force-field type identifier. Default is ``None``.
    k : float or None
        Harmonic angle force constant. Default is ``None``.
    theta0 : float or None
        Equilibrium angle in degrees. Default is ``None``.
    """
    def __init__(self, ff_type=None, k=None, theta0=None):
        """Initialize Angle_harmonic. See the class docstring for parameters."""
        self.type = str(ff_type)
        self.k = float(k)
        self.theta0 = float(theta0)
        self.theta0_rad = float(theta0*(np.pi/180))
    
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
    
    
class Dihedral_fourier():
    """Store the coefficients and multiplicities of a Fourier torsion.

    Parameters
    ----------
    ff_type : str or None
        Force-field type identifier. Default is ``None``.
    k : sequence of float
        One amplitude per Fourier term. Default is ``[]``.
    d0 : sequence of float
        Phase angles in degrees. Default is ``[]``.
    m : int or None
        Number of Fourier terms. Default is ``None``.
    n : sequence of int
        Periodicity of each term. Default is ``[]``.
    """
    def __init__(self, ff_type=None, k=[], d0=[], m=None, n=[]):
        """Initialize Dihedral_fourier. See the class docstring for parameters."""
        self.type = str(ff_type)
        self.k = np.array(k, dtype=float)
        self.d0 = np.array(d0, dtype=float)
        self.d0_rad = np.array(d0, dtype=float)*(np.pi/180)
        self.m = int(m)
        self.n = np.array(n, dtype=int)
    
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


class Dihedral_harmonic():
    """Store the harmonic torsion coefficients.

    Parameters
    ----------
    ff_type : str or None
        Force-field type identifier. Default is ``None``.
    k : float or None
        Torsion amplitude. Default is ``None``.
    d0 : int or None
        Sign factor of the harmonic term. Default is ``None``.
    n : int or None
        Periodicity. Default is ``None``.
    """
    def __init__(self, ff_type=None, k=None, d0=None, n=None):
        """Initialize Dihedral_harmonic. See the class docstring for parameters."""
        self.type = str(ff_type)
        self.k = float(k)
        self.d0 = int(d0)
        self.n = int(n)
    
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
            'd0': int(self.d0),
            'n': int(self.n),
        }
        return dic

class Improper_cvff():
    """Store CVFF improper-torsion coefficients.

    Parameters
    ----------
    ff_type : str or None
        Force-field type identifier. Default is ``None``.
    k : float or None
        Improper energy amplitude. Default is ``None``.
    d0 : int
        Sign factor of the improper term. Default is ``-1``.
    n : int or None
        Periodicity. Default is ``None``.
    """
    def __init__(self, ff_type=None, k=None, d0=-1, n=None):
        """Initialize Improper_cvff. See the class docstring for parameters."""
        self.type = str(ff_type)
        self.k = float(k)
        self.d0 = int(d0)
        self.n = int(n)
    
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
            'd0': int(self.d0),
            'n': int(self.n),
        }
        return dic


class Improper_umbrella():
    """Store umbrella improper-torsion coefficients.

    Parameters
    ----------
    ff_type : str or None
        Force-field type identifier. Default is ``None``.
    k : float or None
        Umbrella force constant. Default is ``None``.
    x0 : float or None
        Reference angle in degrees. Default is ``None``.
    """
    def __init__(self, ff_type=None, k=None, x0=None):
        """Initialize Improper_umbrella. See the class docstring for parameters."""
        self.type = str(ff_type)
        self.k = float(k)
        self.x0 = float(x0)
    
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
            'x0': float(self.x0),
        }
        return dic

class CMAP_24():
    """Store the coefficient grid for a coupled-torsion CMAP term.

    Parameters
    ----------
    ff_type : str or None
        Force-field type identifier. Default is ``None``.
    prm : sequence of float
        Flattened CMAP energy grid. Default is ``[]``.
    """
    def __init__(self, ff_type=None, prm=[]):
        """Initialize CMAP_24. See the class docstring for parameters."""
        self.type = str(ff_type)
        self.prm = np.array(prm, dtype=float)
    
    def to_dict(self):
        """Serialize the stored fields to a dictionary.

        Returns
        -------
        dict
            Stored fields ``ff_type``, ``prm``.
        """
        dic = {
            'ff_type': str(self.type),
            'prm': [float(x) for x in self.prm],
        }
        return dic

