Molecular Geometry
===================

The :class:`~posym.SymmetryMolecule` class computes the symmetry representation
of a molecular geometry with respect to a given point group.

Basic Usage
-----------

.. code-block:: python

   from posym import SymmetryMolecule

   coordinates = [[0.0, 0.0, 0.0],
                  [0.5541, 0.7996, 0.4965],
                  [0.6833, -0.8134, -0.2536],
                  [-0.7782, -0.3735, 0.6692],
                  [-0.4593, 0.3874, -0.9121]]

   symbols = ['C', 'H', 'H', 'H', 'H']

   sym = SymmetryMolecule(group='Td', coordinates=coordinates, symbols=symbols)

Continuous Symmetry Measure (CSM)
---------------------------------

The CSM quantifies the distance from a given geometry to the nearest
structure with perfect symmetry. It is returned by the :attr:`~posym.SymmetryObject.measure`
property:

.. math::

   S(G) = 100 \times \left(1 - \frac{1}{N_G} \sum_{g \in G} \frac{ \langle \mathbf{P} | g \mathbf{P} \rangle }{ \langle \mathbf{P} | \mathbf{P} \rangle } \right)

where :math:`\mathbf{P}` is the atomic position vector, :math:`G` is the
point group, and :math:`N_G` is the group order.

.. code-block:: python

   print('CSM (Td):', sym.measure)

Orientation
-----------

The orientation of the group's symmetry elements relative to the molecule is
optimized to maximize the symmetry overlap. The molecule itself is not moved.
The optimal angles can be inspected:

.. code-block:: python

   angles = sym.orientation_angles  # rotations about z, y and x, in degrees

The three angles, in degrees, define a rotation in SciPy's ``'zyx'`` convention
(``scipy.spatial.transform.Rotation.from_euler('zyx', angles, degrees=True)``):
the first angle is a rotation about z, the second about y and the third about x.
You can pass the same angles as ``orientation_angles`` to other PoSym classes, so
that different objects (geometry, normal modes, orbitals) are analysed with the
same orientation of the symmetry elements.

.. note::

   The API reference labels these angles ``[pitch, yaw, roll]``. The order actually
   used is z, y, x, as described here.

The optimization uses a two-step procedure:
 1. Pre-scan over a uniform distribution of angles (Fibonacci sphere)
 2. Refined conjugate-gradient minimization from the best guess

The orientations found are cached for the rest of the session (see
:doc:`configuration`). :ref:`units-conventions` shows how to use the angles to
bring the molecule into the reference frame of the group.

Fixing the Centre and the Orientation
-------------------------------------

By default the symmetry centre is the average of the atomic positions, and the
orientation is optimized. Both can be given instead:

- ``center=[x, y, z]``: the point through which all symmetry elements pass, in the
  same unit as ``coordinates``.
- ``orientation_angles=[a, b, c]``: the Euler angles described above. No
  optimization is done.

.. code-block:: python

   fixed = SymmetryMolecule(group='Td', coordinates=coordinates, symbols=symbols,
                            center=[0.0, 0.0, 0.0],  # the carbon atom
                            orientation_angles=sym.orientation_angles)

   print('CSM (Td, fixed frame): {:.4f}'.format(fixed.measure))

Passing the angles and the centre of one object to others analyses them with the
same symmetry elements. See :ref:`units-conventions`.

Measures and Coordinates
------------------------

:attr:`~posym.SymmetryMolecule.measure_pos` computes the CSM directly from the
coordinates and the permutations, instead of from the irreducible representation
decomposition. For a geometry both give the same value:

.. code-block:: python

   print('measure:     {:.6f}'.format(sym.measure))
   print('measure_pos: {:.6f}'.format(sym.measure_pos))

The :attr:`~posym.SymmetryMolecule.symmetrized_coordinates` property returns
coordinates averaged over all symmetry operations, i.e. the closest perfectly
symmetric structure:

.. code-block:: python

   coords = sym.symmetrized_coordinates

The symmetrized coordinates are in the frame of the input coordinates, but are
centred: the symmetry centre is at the origin. Add
:attr:`~posym.SymmetryMolecule.center` to place them on the input structure:

.. code-block:: python

   import numpy as np

   on_input = np.array(sym.symmetrized_coordinates) + sym.center

Do not use :attr:`~posym.SymmetryMolecule.opt_coordinates` to align a molecule:
it applies the rotation in the wrong direction (see :ref:`limitations`).

Inspecting the Symmetry Elements
--------------------------------

:meth:`~posym.SymmetryMolecule.get_oriented_operations` returns the symmetry
operations of the group, rotated to the optimal orientation, with the atomic
permutation found for each one. Rotations and reflections have an ``axis``: the
rotation axis, or the normal to the mirror plane.

.. code-block:: python

   for op in sym.get_oriented_operations():
       axis = np.round(op.axis, 3) if hasattr(op, 'axis') else ''
       print(op.label, axis, op.permutation)

``op.permutation[i]`` is the index of the atom that the operation moves onto the
position of atom ``i``.

:meth:`~posym.SymmetryMolecule.print_operations_info` prints the same information
in more detail, including the order and exponent of rotations, the orbits of the
permutation and the 3×3 matrix of each operation:

.. code-block:: python

   sym.print_operations_info()

Manual Permutations
-------------------

The ``permutation_set`` argument replaces the automatic permutation search. It is a
list with one permutation for each generator of the group, in the order of
:attr:`PointGroup(group).generators <posym.pointgroup.PointGroup.generators>`. Each permutation
follows the convention above: entry ``i`` is the index of the atom that the
generator moves onto the position of atom ``i``. Give ``orientation_angles`` as
well, so that the permutations refer to a known orientation of the symmetry
elements. PoSym builds the permutations of the other operations from those of
the generators.

The example below is ``examples/operations_info.py`` from the repository: four H
atoms on a square, in ``C4``, whose only generator is a C\ :sub:`4` rotation about z
(counterclockwise, seen from +z):

.. code-block:: python

   from posym import PointGroup

   print([op.label for op in PointGroup('C4').generators])  # ['C4']

   square = [[-0.5, -0.5, 0.0],
             [ 0.5, -0.5, 0.0],
             [-0.5,  0.5, 0.0],
             [ 0.5,  0.5, 0.0]]

   # C4 moves atom 2 onto atom 0, atom 0 onto atom 1, atom 3 onto atom 2
   # and atom 1 onto atom 3
   sym_square = SymmetryMolecule(group='C4', coordinates=square, symbols=['H'] * 4,
                                 orientation_angles=[0.0, 0.0, 0.0],
                                 permutation_set=[[2, 0, 3, 1]])

   print('CSM (C4): {:.4f}'.format(sym_square.measure))  # 0.0000

PoSym checks only the number of permutations and their length. It does not check
that they are consistent with the group: a wrong permutation gives a wrong CSM
without any error.

Coherence Warnings
------------------

With the default ``'hungarian'`` algorithm, the permutation of each generator is
found independently and is not checked against the group. After the calculation,
PoSym builds the symmetrized structure from the permutations and checks that it is
symmetric. If it is not, it emits an ``IncoherenceWarning``::

   IncoherenceWarning: Fail to symmetrize structure. CSM may be incorrect

The results may still be correct, but should be checked. Try the ``'exact'``
algorithm (for small molecules) or a smaller ``label_tolerance`` (see
:ref:`permutation-algorithms`). To make the warning an error, so that a script
stops instead of continuing with a doubtful CSM, use Python's :mod:`warnings`
module:

.. code-block:: python

   import warnings
   from posym.errors import IncoherenceWarning

   warnings.simplefilter('error', IncoherenceWarning)

Configuration
-------------

The :class:`~posym.config.Configuration` singleton controls the permutation
algorithm and the orientation optimization:

.. code-block:: python

   from posym.config import Configuration
   config = Configuration()
   config.algorithm = 'exact'        # brute-force permutation
   config.scan_steps = 5             # finer pre-scan: 5° step instead of the default 10°
   config.fast_optimization = False  # full optimization

Set the fields before creating the symmetry objects they should affect. See
:doc:`configuration` for all the fields and their defaults, and
:ref:`permutation-algorithms` for the algorithm options.
