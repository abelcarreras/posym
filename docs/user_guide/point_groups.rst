Point Groups
============

The :class:`~posym.pointgroup.PointGroup` class provides access to point group
character tables and symmetry operations.

Creating a Point Group
----------------------

.. code-block:: python

   from posym import PointGroup

   pg = PointGroup(group='Td')
   print(pg)

Labels are **case-insensitive**: ``'Td'``, ``'td'``, and ``'TD'`` are all
equivalent.

Supported Groups
----------------

The following point groups are available:

- **Special groups:** ``Cs``, ``Ci``, ``T``, ``Td``, ``Th``, ``O``, ``Oh``,
  ``I``, ``Ih``
- **Generic groups:**

  - ``C{n}`` for 1 ≤ n ≤ 10
  - ``C{n}v``, ``C{n}h``, ``D{n}``, ``D{n}h``, ``D{n}d`` for 2 ≤ n ≤ 10
  - ``S{n}`` for even n with 4 ≤ n ≤ 20 (``S2`` is ``Ci``)

For generic groups, the character tables are generated programmatically.

.. warning::

   Linear groups (C∞v, D∞h) are not supported. Labels outside these ranges either
   raise an exception or, for groups that need a rotation of order larger than 10
   (for example ``C11`` or ``D12h``), stop the Python interpreter. See
   :ref:`limitations`.

Group Properties
----------------

.. code-block:: python

   pg = PointGroup('Oh')

   pg.order           # 48 — group order
   pg.n_ir            # 10 — number of irreducible representations
   pg.is_abelian      # False
   pg.ir_labels       # Index(['A1g', 'A2g', 'Eg', 'T1g', 'T2g', 'A1u', ...])
   pg.op_labels       # Index(['E', 'C3', 'C2', 'C4', "C2'", 'i', 'S6', 'sh', 'S4', 'sd'])
   pg.ir_degeneracies # [1 1 2 3 3 1 1 2 3 3]

``ir_labels`` and ``op_labels`` are :class:`pandas.Index` objects. Use ``list(...)``
if you need a plain list.

Operations
----------

The group contains symmetry operations represented as 3x3 transformation
matrices:

.. code-block:: python

   # Class representatives
   for op in pg.operations:
       print(op.label, type(op).__name__)
       print(op.matrix_representation)

   # Order and axis are defined only for proper and improper rotations
   for op in pg.operations:
       if hasattr(op, 'order'):
           print(op.label, op.order, op.axis)

   # All operations (including all members of each class)
   all_ops = pg.all_operations

   # Generator operations
   for gen in pg.generators:
       print(gen.label, gen.matrix_representation)


Transform Matrices
------------------

PoSym uses a transformation matrix M, defined for each symmetry group, to convert between the operator basis
and the irreducible representation basis (see :ref:`transform-matrices` for further details).
These are accessible via:

.. code-block:: python

   M = pg.trans_matrix           # IR → Op
   M_inv = pg.trans_matrix_inv   # Op → IR
