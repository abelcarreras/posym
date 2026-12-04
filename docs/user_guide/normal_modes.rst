Normal Modes
============

The :class:`~posym.SymmetryNormalModes` class determines the symmetry representation of vibrational normal modes.

Basic Usage
-----------

.. code-block:: python

   from posym import SymmetryNormalModes

   coordinates = [[0.0, 0.0, -0.0809],
                  [-1.4326, 0.0, -1.2824],
                  [1.4326, 0.0, -1.2824]]

   symbols = ['O', 'H', 'H']

   modes = [[[0., 0., -0.075],
             [-0.381, -0., 0.593],
             [0.381, -0., 0.593]],

            [[-0., -0., 0.044],
             [-0.613, -0., -0.35],
             [0.613, 0., -0.35]],

            [[-0.073, -0., -0.],
             [0.583, 0., 0.397],
             [0.583, 0., -0.397]]]

   sm = SymmetryNormalModes(group='c2v', coordinates=coordinates,
                            modes=modes, symbols=symbols)

   for i in range(sm.get_number_of_modes()):
       print(f'Mode {i+1}: {sm.get_state_mode(i)}')

   print('Total:', sm)

Output::

   Mode 1: A1
   Mode 2: A1
   Mode 3: B2
   Total: 2 A1 + B2

:meth:`~posym.SymmetryNormalModes.get_state_mode` returns the symmetry representation of
each mode as a :class:`~posym.SymmetryObject`. ``modes`` is a list with one entry per
mode, each a list of N displacement vectors (one per atom).

.. note::

   Each component of a degenerate set is reported with a fractional coefficient.
   For example, each mode of an E pair appears as ``0.5 E``. The two components
   together give ``E``.

Normal Modes Projection
-----------------------

:class:`~posym.SymmetryNormalModesProjection` analyses the *subspace* spanned by the
modes instead of the modes themselves. It uses the projector onto that subspace,
:math:`P = \sum_k |m_k\rangle\langle m_k|`, and measures how well each symmetry
operation preserves it. A subspace that is invariant under the group is totally
symmetric (CSM = 0), whatever the irreducible representation of its modes. This class
therefore tells you *how symmetric* a set of modes is. Use
:class:`~posym.SymmetryNormalModes` to find *which* irreducible representation the
modes belong to.

.. code-block:: python

   from posym import SymmetryNormalModesProjection

   sm_proj = SymmetryNormalModesProjection(group='c2v', coordinates=coordinates,
                                           modes=modes, symbols=symbols)

   for i in range(sm_proj.get_number_of_modes()):
       print(f'Mode {i+1}: {sm_proj.get_state_mode_proj(i)}')

   print('Total:', sm_proj)

Each normal mode of water spans a one-dimensional invariant subspace, so every
projection, and the total, is ``A1``.

:meth:`~posym.SymmetryNormalModesProjection.get_state_mode_proj` returns the projection
of a single mode as a :class:`~posym.SymmetryObject`. The object itself represents the
projection onto all the modes passed to the class, and its
:attr:`~posym.SymmetryObject.measure` is the CSM of that subspace.

.. important::

   The projection assumes that the modes are orthonormal (unit norm and mutually
   orthogonal), as mass-weighted normal coordinates are. It does not check this, and
   other modes give meaningless results. :class:`~posym.SymmetryNormalModes` does
   not have this requirement. See :ref:`units-conventions`.

Degenerate modes
~~~~~~~~~~~~~~~~

The projection is most useful for degenerate modes. In a C3v molecule a single
component of an E pair is not symmetric on its own, but the pair spans an
invariant subspace. The example below uses 1,1,1-trichloroethane, whose data file is
included in the source repository. Run it from the repository root:

.. code-block:: python

   import json
   from posym import SymmetryNormalModes, SymmetryNormalModesProjection

   with open('test/molecules/c3v_1-1-1-Trichloroethan.json') as f:
       data = json.load(f)

   tce_coordinates = data['coordinates']
   tce_symbols = data['symbols']
   tce_modes = [m['displacement'] for m in data['modes']]

   sm_tce = SymmetryNormalModes(group='c3v', coordinates=tce_coordinates,
                                modes=tce_modes, symbols=tce_symbols)
   print(sm_tce.get_state_mode(0), '|', sm_tce.get_state_mode(1))  # 0.5 E | 0.5 E

   # one component of the E pair at 252.5 cm-1
   single = SymmetryNormalModesProjection(group='c3v', coordinates=tce_coordinates,
                                          modes=tce_modes[0:1], symbols=tce_symbols,
                                          orientation_angles=sm_tce.orientation_angles)
   print(single, single.measure)  # 0.5 A1 + 0.25 E, CSM ~ 50

   # both components of the pair
   pair = SymmetryNormalModesProjection(group='c3v', coordinates=tce_coordinates,
                                        modes=tce_modes[0:2], symbols=tce_symbols,
                                        orientation_angles=sm_tce.orientation_angles)
   print(pair, pair.measure)  # A1, CSM ~ 0

Passing ``orientation_angles=sm_tce.orientation_angles`` makes every analysis use the
same orientation of the symmetry elements.

Vibrational Representation from the Geometry
--------------------------------------------

:class:`~posym.SymmetryAtomDisplacements` computes the vibrational representation
:math:`\Gamma_{\text{vib}}` from the geometry alone, without needing normal modes. It
builds :math:`\Gamma_{3N}`, the representation of all 3N Cartesian atomic
displacements, and removes the translations and rotations:

.. math::

   \Gamma_{\text{vib}} = \Gamma_{3N} - \Gamma_{\text{trans}} - \Gamma_{\text{rot}}

The result should match the total symmetry of the normal modes:

.. code-block:: python

   from posym import SymmetryAtomDisplacements

   gamma_vib = SymmetryAtomDisplacements(group='c2v',
                                         coordinates=coordinates,
                                         symbols=symbols)

   print('Gamma_vib:', gamma_vib)  # 2 A1 + B2, same as the SymmetryNormalModes total

.. note::

   The API reference for this class still describes the result as
   :math:`\Gamma_{3N}`. The object it returns is :math:`\Gamma_{\text{vib}}`, as
   described here.
