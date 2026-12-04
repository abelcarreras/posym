Molecular Orbital Symmetry
===========================

The :class:`~posym.SymmetryGaussianLinear` class determines the symmetry
representation of a function expressed in a Gaussian basis set: a molecular
orbital, an electronic density, or an operator given by its matrix in the basis.

Basic Usage
-----------

.. code-block:: python

   from posym import SymmetryGaussianLinear

   # orbital is a BasisFunction representing a molecular orbital
   sym_orb = SymmetryGaussianLinear('C2v', orbital)

   print('Symmetry:', sym_orb)

How It Works
------------

The symmetry determination is based on the overlap between the function
and its image under each symmetry operation. For a function :math:`\psi`
and a symmetry operation :math:`\hat{R}`:

.. math::

   \chi_{\psi}(R) =
   \frac{\langle \psi | \hat{R} \psi \rangle}
        {\langle \psi | \psi \rangle}

The set of these overlaps forms the character vector for the function in the symmetry
operations basis, which is then transformed into the irreducible representation basis of
the point group. See :ref:`transform-matrices` for further details.

PoSym needs a geometry to place the symmetry elements. It infers one from the
function itself: each distinct centre of the primitive Gaussians is treated as an
atom, and centres with the same set of exponents get the same label. By default the
symmetry centre is the average of these centres, and the orientation is optimized as
for a molecule (see :doc:`molecular_geometry`). The centre is reported in Ångström.

Example: Water in a Minimal Basis
---------------------------------

This example uses the STO-3G basis and the restricted Hartree-Fock orbitals of water
from the script ``examples/wf_single_determinant.py`` in the repository. The basis is
a dictionary in the format used by PyQchem, converted with
:func:`~posym.tools.get_basis_set`. The coordinates are in Bohr, so the
conversion from Ångström is turned off with ``use_angstrom=False``:

.. code-block:: python

   import numpy as np
   from posym import SymmetryGaussianLinear
   from posym.tools import get_basis_set, build_orbital

   basis = {'name': 'STO-3G',
            'primitive_type': 'gaussian',
            'atoms': [{'symbol': 'O',
                       'shells': [{'shell_type': 's',
                                   'p_exponents': [130.70932, 23.808861, 6.4436083],
                                   'con_coefficients': [0.154328969, 0.535328136, 0.444634536],
                                   'p_con_coefficients': [0.0, 0.0, 0.0]},
                                  {'shell_type': 'sp',
                                   'p_exponents': [5.0331513, 1.1695961, 0.380389],
                                   'con_coefficients': [-0.0999672287, 0.399512825, 0.700115461],
                                   'p_con_coefficients': [0.155916268, 0.607683714, 0.391957386]}]},
                      {'symbol': 'H',
                       'shells': [{'shell_type': 's',
                                   'p_exponents': [3.42525091, 0.62391373, 0.1688554],
                                   'con_coefficients': [0.154328971, 0.535328142, 0.444634542],
                                   'p_con_coefficients': [0.0, 0.0, 0.0]}]},
                      {'symbol': 'H',
                       'shells': [{'shell_type': 's',
                                   'p_exponents': [3.42525091, 0.62391373, 0.1688554],
                                   'con_coefficients': [0.154328971, 0.535328142, 0.444634542],
                                   'p_con_coefficients': [0.0, 0.0, 0.0]}]}]}

   # O, H, H in Bohr
   coordinates_bohr = [[ 0.00000, 0.0000000, -0.0808819],
                       [-1.43262, 0.0000000, -1.2823700],
                       [ 1.43262, 0.0000000, -1.2823700]]

   # one row per molecular orbital, one column per basis function:
   # O 1s, O 2s, O 2px, O 2py, O 2pz, H 1s, H 1s
   mo_coefficients = [[ 0.994216442,  0.025846814, 0.000000000,  0.000000000, -0.004164076, -0.005583712, -0.005583712],
                      [ 0.233766661, -0.844456594, 0.000000000,  0.000000000,  0.122829781, -0.155593214, -0.155593214],
                      [ 0.000000000,  0.000000000, 0.612692349,  0.000000000,  0.000000000, -0.449221684,  0.449221684],
                      [-0.104033343,  0.538153649, 0.000000000,  0.000000000,  0.755880259, -0.295107107, -0.295107107],
                      [ 0.000000000,  0.000000000, 0.000000000, -1.000000000,  0.000000000,  0.000000000,  0.000000000],
                      [-0.125818566,  0.820120983, 0.000000000,  0.000000000, -0.763538862, -0.769155124, -0.769155124],
                      [ 0.000000000,  0.000000000, 0.959800163,  0.000000000,  0.000000000,  0.814629717, -0.814629717]]

   basis_set = get_basis_set(coordinates_bohr, basis, use_angstrom=False)
   orbitals = [build_orbital(basis_set, coefficients) for coefficients in mo_coefficients]

   for i, orbital in enumerate(orbitals):
       print('Orbital {}: {}'.format(i + 1, SymmetryGaussianLinear('c2v', orbital)))

Output::

   Orbital 1: A1
   Orbital 2: A1
   Orbital 3: B2
   Orbital 4: A1
   Orbital 5: B1
   Orbital 6: A1
   Orbital 7: B2

The five occupied orbitals give the ground configuration
(1a\ :sub:`1`)\ :sup:`2` (2a\ :sub:`1`)\ :sup:`2` (1b\ :sub:`2`)\ :sup:`2`
(3a\ :sub:`1`)\ :sup:`2` (1b\ :sub:`1`)\ :sup:`2`. Which of the two orbitals that
are antisymmetric under C\ :sub:`2` is called B\ :sub:`1` or B\ :sub:`2` depends on
the orientation PoSym finds for the symmetry elements (see :ref:`units-conventions`).

Electronic Densities
--------------------

:func:`~posym.tools.build_density` builds the function
:math:`\rho(\mathbf{r}) = \sum_{ij} D_{ij} \phi_i(\mathbf{r}) \phi_j(\mathbf{r})`
from a matrix :math:`\mathbf{D}` in the basis. For a closed-shell determinant the
density matrix is :math:`D_{ij} = 2 \sum_{k\,\text{occ}} C_{ki} C_{kj}`:

.. code-block:: python

   from posym.tools import build_density

   occupied = np.array(mo_coefficients)[:5]  # occupied orbitals
   density_matrix = 2 * occupied.T @ occupied

   density = build_density(basis_set, density_matrix)
   print('Electrons: {:.4f}'.format(density.integrate))

   sym_density = SymmetryGaussianLinear('c2v', density)
   print('Density:', sym_density)
   print('CSM: {:.4f}'.format(sym_density.measure))
   print('Self-similarity: {:.4f}'.format(sym_density.self_similarity))

Output::

   Electrons: 10.0000
   Density: A1
   CSM: 0.0000
   Self-similarity: 79.4122

The density of a molecule is totally symmetric when the molecule has the symmetry of
the group, so its CSM measures how far the electronic structure is from that
symmetry. :attr:`~posym.SymmetryGaussianLinear.self_similarity` is
:math:`\langle \rho | \rho \rangle = \int \rho(\mathbf{r})^2 \, d\mathbf{r}`, the
value by which the overlaps are divided. :func:`~posym.tools.get_self_similarity`
computes the same integral from the density matrix, using four-centre integrals.
It is much slower and requires ``sympy``.

Operators
---------

An operator :math:`\hat{O}` given by its matrix in the basis,
:math:`O_{ij} = \langle \phi_i | \hat{O} | \phi_j \rangle`, is analysed in the same
way: the function :math:`\sum_{ij} O_{ij} \phi_i \phi_j` built by
:func:`~posym.tools.build_density` has the symmetry of the operator. For example, the
matrix of the y component of the dipole moment operator of water in this basis:

.. code-block:: python

   dipole_y = [[0.,     0.,     0., 0.0508, 0., 0.,     0.    ],
               [0.,     0.,     0., 0.6412, 0., 0.,     0.    ],
               [0.,     0.,     0., 0.,     0., 0.,     0.    ],
               [0.0508, 0.6412, 0., 0.,     0., 0.2918, 0.2918],
               [0.,     0.,     0., 0.,     0., 0.,     0.    ],
               [0.,     0.,     0., 0.2918, 0., 0.,     0.    ],
               [0.,     0.,     0., 0.2918, 0., 0.,     0.    ]]

   sym_dipole_y = SymmetryGaussianLinear('c2v', build_density(basis_set, dipole_y))
   print('Dipole y:', sym_dipole_y)

Output::

   Dipole y: B1

The y axis is perpendicular to the molecular plane, so this operator has the same
symmetry as the out-of-plane orbital 1b\ :sub:`1`. The script
``examples/wf_single_determinant.py`` also analyses the x and z components and the
Fock matrix.

Using the Frame of the Molecule
-------------------------------

Each call to :class:`~posym.SymmetryGaussianLinear` finds its own centre and
orientation. For a density, the products of Gaussians on different atoms add centres
between the atoms, so the default centre is not the molecular one:

.. code-block:: python

   from posym import SymmetryMolecule

   BOHR_TO_ANGSTROM = 1 / 1.8897259886
   symbols = ['O', 'H', 'H']

   geometry = SymmetryMolecule('c2v', np.array(coordinates_bohr) * BOHR_TO_ANGSTROM, symbols)
   print('Molecule centre (Angstrom):', np.round(geometry.center, 4))
   print('Density centre (Angstrom): ', np.round(sym_density.center, 4))

Output::

   Molecule centre (Angstrom): [ 0.      0.     -0.4667]
   Density centre (Angstrom):  [ 0.      0.     -0.2907]

For a symmetric molecule this does not change the result. For a distorted one, or to
compare several functions, pass the centre and the orientation of the geometry. Build
the :class:`~posym.SymmetryMolecule` from coordinates in Ångström, because
``center`` is in Ångström for this class:

.. code-block:: python

   sym_density = SymmetryGaussianLinear('c2v', density,
                                        orientation_angles=geometry.orientation_angles,
                                        center=geometry.center)

The same applies to the orbitals. See :ref:`units-conventions`.

Useful applications
-------------------

The symmetry of all the molecular orbitals of a calculation:

.. code-block:: python

   mo_symmetries = [SymmetryGaussianLinear('c2v', mo,
                                           orientation_angles=geometry.orientation_angles,
                                           center=geometry.center)
                    for mo in orbitals]

   for i, sym in enumerate(mo_symmetries):
       print(f'MO {i+1}: {sym}')

The product of occupied orbital symmetries gives the total electronic
state symmetry (for non-degenerate wave functions):

.. code-block:: python

   # doubly occupied orbitals: multiply each orbital twice
   wf_sym = mo_symmetries[0] * mo_symmetries[0]
   for sym in mo_symmetries[1:5]:
       wf_sym = wf_sym * sym * sym

   print('Ground state:', wf_sym)  # A1

:doc:`wave_function_symmetry` computes the symmetry of the wave function directly,
from the determinant of the orbital overlaps.
