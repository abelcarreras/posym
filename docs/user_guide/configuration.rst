.. _configuration:

Configuration
=============

:class:`~posym.config.Configuration` holds the global settings of PoSym. It is a
singleton: every call to ``Configuration()`` returns the same object, so a setting
changed anywhere applies to the whole Python session.

.. code-block:: python

   from posym.config import Configuration

   config = Configuration()
   print(config is Configuration())  # True: there is only one configuration

   config.algorithm = 'exact'
   config.label_tolerance = 0.1

Set the fields before creating the symmetry objects that should use them. The
orientation and the atomic permutations are computed when an object is created.

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Field
     - Default
     - Effect
   * - ``algorithm``
     - ``'hungarian'``
     - How the atomic permutations of the symmetry operations are found.
       ``'hungarian'`` is fast and approximate, ``'exact'`` is a brute-force search
       whose cost grows factorially with the number of atoms. Any other value raises
       an exception. See :ref:`permutation-algorithms`.
   * - ``label_tolerance``
     - ``1.0``
     - Relative, dimensionless threshold used to split the atoms of each element
       into groups that cannot be exchanged by a symmetry operation. ``1.0``
       disables the splitting. Smaller values split more, which makes the
       permutation search faster but can separate atoms that should be equivalent.
       See :ref:`permutation-algorithms`.
   * - ``scan_steps``
     - ``10``
     - Angular step, in degrees, of the pre-scan of orientations that precedes the
       orientation optimisation. Smaller values give a finer and slower scan: 10°
       tests about 3,700 orientations, 5° about 30,000, and 20° fewer than 500.
   * - ``fast_optimization``
     - ``True``
     - If ``True``, the orientation optimisation uses one operation of each class.
       This is faster and works well for structures close to the symmetry of the
       group. If ``False``, it averages over all the operations of each class,
       which is slower but more robust for strongly distorted structures.

.. note::

   The API reference (generated from the source code) describes ``scan_steps`` as a
   number of steps and ``label_tolerance`` as a distance in Ångström. The
   descriptions on this page match what the code does.

There is no function to restore the defaults. Set the fields back to the values in
the table:

.. code-block:: python

   config.algorithm = 'hungarian'
   config.label_tolerance = 1.0
   config.scan_steps = 10
   config.fast_optimization = True

The Orientation Cache
---------------------

PoSym keeps the orientations it has optimised in a dictionary,
``posym.cache_orientation``. The key is built from the centred coordinates rounded
to two decimals, the atomic symbols and the point group. When an object is
created for a structure that is already in the cache, PoSym reuses the stored
angles and skips the optimisation.

Two consequences follow:

- Changing ``scan_steps``, ``fast_optimization``, ``algorithm`` or
  ``label_tolerance`` does not change the orientation of a structure that has
  already been analysed in the session. Clear the cache to optimise it again with
  the new settings.
- Structures whose centred coordinates agree to two decimals share the same entry.

.. code-block:: python

   import posym
   from posym import SymmetryMolecule

   coordinates = [[ 0.0000, 0.0000,  0.1173],
                  [ 0.7572, 0.0000, -0.4692],
                  [-0.9000, 0.1000, -0.3500]]
   symbols = ['O', 'H', 'H']

   config.scan_steps = 5
   posym.cache_orientation.clear()  # forget the orientations found so far
   sym = SymmetryMolecule('c2v', coordinates, symbols)

   config.scan_steps = 10

Passing ``orientation_angles`` explicitly bypasses both the optimisation and the
cache.

.. warning::

   For structures with more than 333 atoms (1,000 coordinates), NumPy abbreviates
   the coordinate array when the cache key is built. Two large structures with the
   same symbols and group that differ only in the middle of the atom list then share
   a cache entry, and the second one silently gets the orientation of the first.
   When analysing several large structures in one session, call
   ``posym.cache_orientation.clear()`` before each new structure, or pass
   ``orientation_angles``.
