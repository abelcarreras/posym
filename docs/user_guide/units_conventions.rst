.. _units-conventions:

Units and Conventions
=====================

This page collects the conventions that apply across PoSym: length units, the
orientation of the symmetry elements, the symmetry centre, the input format of
normal modes, and how to read the results.

Length Units
------------

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Unit
   * - ``coordinates`` of :class:`~posym.SymmetryMolecule`,
       :class:`~posym.SymmetryNormalModes`,
       :class:`~posym.SymmetryNormalModesProjection`,
       :class:`~posym.SymmetryAtomDisplacements` and
       :class:`~posym.SymmetryAdaptedCoordinates`
     - Any unit. The results do not depend on it (see below).
   * - ``center`` argument of the classes above that accept one
       (the first three)
     - The unit of ``coordinates``.
   * - ``center`` of :class:`~posym.basis.PrimitiveGaussian` and
       :class:`~posym.basis.BasisFunction`
     - Bohr. Exponents (``alpha``) are in Bohr\ :sup:`-2`.
   * - ``coordinates`` of :func:`~posym.tools.get_basis_set`
     - Ångström by default, Bohr with ``use_angstrom=False``.
   * - ``center`` argument of :class:`~posym.SymmetryGaussianLinear`,
       :class:`~posym.SymmetrySingleDeterminant` and
       :class:`~posym.SymmetryMultiDeterminant`
     - Ångström. PoSym converts it to Bohr before moving the functions.
   * - :attr:`~posym.SymmetryMolecule.center` returned by those three classes
     - Ångström.

The CSM and the irreducible representation decomposition of a geometry are built
from overlaps divided by :math:`\langle \mathbf{P} | \mathbf{P} \rangle`, so they do
not depend on the length unit:

.. code-block:: python

   import numpy as np
   from posym import SymmetryMolecule

   ANGSTROM_TO_BOHR = 1.8897259886

   # slightly distorted water molecule, in Angstrom
   coordinates = np.array([[ 0.0000, 0.0000,  0.1173],
                           [ 0.7572, 0.0000, -0.4692],
                           [-0.9000, 0.1000, -0.3500]])
   symbols = ['O', 'H', 'H']

   sym_angstrom = SymmetryMolecule('c2v', coordinates, symbols)
   sym_bohr = SymmetryMolecule('c2v', coordinates * ANGSTROM_TO_BOHR, symbols)

   print('CSM (Angstrom): {:.4f}'.format(sym_angstrom.measure))
   print('CSM (Bohr):     {:.4f}'.format(sym_bohr.measure))

Output::

   CSM (Angstrom): 0.0492
   CSM (Bohr):     0.0492

Functions in a Gaussian basis are different: the exponents fix the length scale,
so the centres of the Gaussian functions must be in Bohr. See
:doc:`basis_functions` and :doc:`orbital_symmetry`.

Orientation of the Symmetry Elements
------------------------------------

Each point group is defined in a reference frame, with its main rotation axis
along z, as in the character tables. PoSym does not move the molecule. It rotates
the symmetry elements of the group to find the orientation that gives the
highest symmetry.

``orientation_angles`` are three angles in degrees that define a rotation in
SciPy's ``'zyx'`` convention:
``scipy.spatial.transform.Rotation.from_euler('zyx', angles, degrees=True)``.
The first angle is a rotation about z, the second about y and the third about x.
This rotation takes the reference symmetry elements to their positions around
the molecule. Its inverse brings the molecule into the reference frame:

.. code-block:: python

   from scipy.spatial.transform import Rotation

   water = np.array([[ 0.0000, 0.0000,  0.1173],
                     [ 0.7572, 0.0000, -0.4692],
                     [-0.7572, 0.0000, -0.4692]])

   # the same molecule in an arbitrary orientation
   tilted = Rotation.from_euler('xyz', [30, 50, 70], degrees=True).apply(water)

   sym = SymmetryMolecule('c2v', tilted, symbols)

   rotation = Rotation.from_euler('zyx', sym.orientation_angles, degrees=True)
   aligned = rotation.inv().apply(tilted - sym.center)
   print(np.round(aligned, 4))

Output::

   [[ 0.      0.     -0.391 ]
    [-0.     -0.7572  0.1955]
    [-0.      0.7572  0.1955]]

In the aligned coordinates the C\ :sub:`2` axis of water is the z axis, as in the
C\ :sub:`2v` character table, and the molecule lies in the yz plane.

.. warning::

   The :attr:`~posym.SymmetryMolecule.opt_coordinates` property applies this
   rotation in the opposite direction (``rotation.apply`` instead of
   ``rotation.inv().apply``). Its result is aligned with the reference frame only
   when the rotation is its own inverse, for example a half-turn. Use the recipe
   above instead.

Labels that depend on the orientation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In some groups the assignment of the axes is a convention, and several
orientations of the symmetry elements are equally good. In C\ :sub:`2v`, for
example, the molecular plane of water can be matched with either
:math:`\sigma_v(xz)` or :math:`\sigma_v'(yz)`. The two choices swap the labels
B\ :sub:`1` and B\ :sub:`2`, and PoSym can return either one, depending on how the
input molecule is oriented. With the water orbitals of :doc:`orbital_symmetry`, the
in-plane orbital 1b\ :sub:`2` is reported as B\ :sub:`2` for the input geometry and
as B\ :sub:`1` after rotating the molecule by 30° about z.

To compare labels between calculations, fix the orientation: pass the same
``orientation_angles`` to every object, or check which symmetry elements contain the
molecular plane with :meth:`~posym.SymmetryMolecule.get_oriented_operations` (see
:doc:`molecular_geometry`).

The Symmetry Centre
-------------------

All symmetry elements pass through the symmetry centre. By default it is the
unweighted average of the atomic positions, not the centre of mass. Pass
``center=[x, y, z]`` to use another point, for example a metal atom.

For functions in a Gaussian basis, PoSym infers a geometry from the distinct
centres of the primitive Gaussians, in Ångström, and the default centre is their
average:

- For an orbital, these are the atomic positions, so the default centre is the
  same as for the molecule.
- For a density or an operator built with :func:`~posym.tools.build_density`, each
  product of two Gaussians on different atoms is a Gaussian centred between them.
  These extra centres change the average, so the default centre is in general not
  the molecular one. For water in the example of :doc:`orbital_symmetry` it is
  about 0.18 Å away.

For distorted molecules, or whenever several objects should be compared, set the
centre and the orientation explicitly, as described next.

Analysing Several Objects in One Frame
--------------------------------------

The geometry, normal modes, orbitals and densities of a molecule are each
oriented independently by default. To analyse them with the same symmetry elements,
compute the orientation and the centre once, from the geometry, and pass them to the
other classes:

.. code-block:: python

   from posym import SymmetryNormalModes

   # water geometry and normal modes from the Normal Modes page
   coordinates = [[ 0.0,    0.0, -0.0809],
                  [-1.4326, 0.0, -1.2824],
                  [ 1.4326, 0.0, -1.2824]]

   modes = [[[0.,    0., -0.075], [-0.381, -0.,  0.593], [0.381, -0.,  0.593]],
            [[-0.,  -0.,  0.044], [-0.613, -0., -0.35 ], [0.613,  0., -0.35 ]],
            [[-0.073, -0., -0.],  [ 0.583,  0.,  0.397], [0.583,  0., -0.397]]]

   geometry = SymmetryMolecule('c2v', coordinates, symbols)

   sym_modes = SymmetryNormalModes('c2v', coordinates, modes, symbols,
                                   orientation_angles=geometry.orientation_angles,
                                   center=geometry.center)

   for i in range(sym_modes.get_number_of_modes()):
       print('Mode {}: {}'.format(i + 1, sym_modes.get_state_mode(i)))

Output::

   Mode 1: A1
   Mode 2: A1
   Mode 3: B2

For :class:`~posym.SymmetryGaussianLinear`, :class:`~posym.SymmetrySingleDeterminant`
and :class:`~posym.SymmetryMultiDeterminant`, ``center`` must be in Ångström, so
build the :class:`~posym.SymmetryMolecule` from coordinates in Ångström. The
script ``examples/orbitals_pyscf.py`` in the repository shows this for orbitals
and densities computed with PySCF.

Normal Modes
------------

``modes`` is a list with one entry per mode. Each entry is a list of N
displacement vectors, one per atom, in the same atom order as ``coordinates``.

- :class:`~posym.SymmetryNormalModes` gives the same irreducible representations
  whatever the normalisation of the modes, and for Cartesian or mass-weighted
  displacements: symmetry-equivalent atoms have the same mass. For distorted
  structures the fractional coefficients can change slightly with the
  mass-weighting.
- :class:`~posym.SymmetryNormalModesProjection` needs an orthonormal set of modes
  (unit norm and mutually orthogonal), such as mass-weighted normal coordinates.
  It assumes this without checking it. With modes multiplied by 2, for example, the
  result for water becomes ``12.27 A1 - 3.76 A2 - 3.76 B1 - 3.76 B2`` instead of
  ``A1``. The example script ``examples/normal_modes_proj.py`` converts the Q-Chem
  modes to mass-weighted coordinates before the analysis.

Reading the Results
-------------------

Irreducible representation coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Printing a symmetry object shows its coefficients :math:`c_i` in the basis of the
irreducible representations of the group, for example ``0.5 A1 + 0.25 E``. The
weight of each irreducible representation is :math:`d_i c_i`, where :math:`d_i` is
its dimension (1 for A and B, 2 for E, 3 for T, ...). The weights add up to
:func:`posym.algebra.norm`, which is 1 for a geometry, a single mode or a single
function, because their overlaps are normalised. In ``0.5 A1 + 0.25 E`` the object
is half A\ :sub:`1` and half E.

- A component of a degenerate set has a fractional coefficient: one mode of an
  E pair is ``0.5 E``, and the pair together is ``E``.
- Small coefficients, positive or negative, come from numerical noise or from a
  small distortion. Large negative coefficients point to inconsistent input, such
  as non-orthonormal modes in :class:`~posym.SymmetryNormalModesProjection` or
  amplitudes that are not normalised in :class:`~posym.SymmetryMultiDeterminant`.

The continuous symmetry measure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :attr:`~posym.SymmetryObject.measure` property is computed from the
coefficient of the totally symmetric representation, :math:`c_1`:

.. math::

   S = 100 \left( 1 - \frac{c_1}{\sum_i d_i c_i} \right)

``S = 0`` means that the object is totally symmetric. ``S = 100`` means that it has
no totally symmetric component. For a geometry or an electronic density,
:math:`S` measures how far the object is from having the symmetry of the group.
For an object that is not totally symmetric by nature, such as an orbital of
B\ :sub:`1` symmetry or an excited state, :math:`S = 100` is the expected value and
does not indicate a distortion. Use the coefficient of the expected irreducible
representation instead.
