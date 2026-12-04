Symmetry-Adapted Coordinates
=============================

The :class:`~posym.SymmetryAdaptedCoordinates` class generates
symmetry-adapted linear combinations (SALCs) of atomic displacements
from a molecular geometry.

.. warning::

   This class currently works only for the groups ``C1``, ``Cs`` and ``Ci``.

   - Non-Abelian groups raise ``Exception('Not implemented for non-Abelian groups')``.
   - Abelian groups that contain a proper rotation (``C2``, ``C2v``, ``C2h``, ``D2``,
     ``D2h``, ...) currently fail with a ``ValueError`` (known issue).

Basic Usage
-----------

The example uses the molecular plane of water as the mirror plane (group ``Cs``):

.. code-block:: python

   from posym import SymmetryAdaptedCoordinates

   coordinates = [[0.0, 0.0, -0.0809],
                  [-1.4326, 0.0, -1.2824],
                  [1.4326, 0.0, -1.2824]]

   symbols = ['O', 'H', 'H']

   sac = SymmetryAdaptedCoordinates(group='cs',
                                    coordinates=coordinates,
                                    symbols=symbols,
                                    orientation_angles=[0, 0, 90])

   for i in range(sac.get_number_of_modes()):
       print(f'SALC {i+1}: {sac.get_state_mode(i)}')

   salcs = sac.get_symmetry_adapted_coordinates()

This gives 3N = 9 SALCs: six of symmetry A' (displacements in the molecular plane)
and three of symmetry A'' (displacements perpendicular to it).

The ``Cs`` mirror plane is defined with its normal along z. The angles
``[0, 0, 90]`` rotate it by 90° about x, so that the mirror becomes the molecular
(xz) plane. Without ``orientation_angles``, the orientation search can pick
the other mirror plane of water, which gives five A' and four A'' SALCs instead.

:meth:`~posym.SymmetryAdaptedCoordinates.get_symmetry_adapted_coordinates` returns a
list with one entry per SALC, in the same order as
:meth:`~posym.SymmetryAdaptedCoordinates.get_state_mode`. Each entry is a normalized
list of N displacement vectors, one per atom.

How It Works
------------

SALCs are generated using projection operators built from the characters
stored in the group's transformation matrix:

.. math::

   \hat{P}^{\Gamma} = \sum_{R \in G} \chi^{\Gamma}(R) \hat{R}

where :math:`\chi^{\Gamma}(R)` is the character of the irreducible
representation :math:`\Gamma` under operation :math:`R`. Applying the projection
operators to the Cartesian displacements of each atom yields the symmetry-adapted
coordinates. Only the linearly independent projections are kept.
