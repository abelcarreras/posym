Irreducible Representation Decomposition
========================================

The core mathematical operation in PoSym is the decomposition of an
arbitrary vector of symmetry operation characters into the irreducible
representation (IR) basis of a point group.

Character Tables
----------------

For a point group :math:`G` with irreducible representations
:math:`\Gamma_1, \Gamma_2, \ldots, \Gamma_r` and operation classes
:math:`C_1, C_2, \ldots, C_k`, PoSym stores the character table as a matrix
:math:`M` whose rows are the operation classes and whose columns are the
irreducible representations:

.. math::

   M_{ji} = \chi^{\Gamma_i}(C_j)

where :math:`\chi^{\Gamma_i}(C_j)` is the character of irreducible
representation :math:`\Gamma_i` under operation class :math:`C_j`. This is the
layout of :attr:`~posym.pointgroup.PointGroup.trans_matrix`. The matrix is square,
because the number of classes equals the number of irreducible representations
(:math:`k = r`).

.. _transform-matrices:

Transformation Between Bases
----------------------------

PoSym uses two reference bases:

**Operator basis**: A vector of operation overlaps :math:`\vec{s} = (s_1, s_2, \ldots, s_k)`
where :math:`s_j` is the overlap under operation class :math:`C_j`, averaged over
the operations in that class
(:meth:`~posym.SymmetryObject.get_reduced_op_representation`).

**IR basis**: A vector of IR coefficients :math:`\vec{c} = (c_1, c_2, \ldots, c_r)`
where :math:`c_i` is the contribution of :math:`\Gamma_i`.

The transformation is:

.. math::

   \vec{s} = M \cdot \vec{c} \quad \text{(IR → Op)}

.. math::

   \vec{c} = M^{-1} \cdot \vec{s} \quad \text{(Op → IR)}

These correspond to :attr:`~posym.pointgroup.PointGroup.trans_matrix` and
:attr:`~posym.pointgroup.PointGroup.trans_matrix_inv`.

Relation to the reduction formula
---------------------------------

Written out, the inverse transformation is

.. math::

   c_i = \frac{\sum_j g_j \, \chi^{\Gamma_i}(C_j) \, s_j}
              {\sum_j g_j \, \chi^{\Gamma_i}(C_j)^2}

where :math:`g_j` is the number of operations in class :math:`C_j`. For groups
whose irreducible characters are real, the denominator equals the group order
:math:`h`, which gives the usual reduction formula
:math:`c_i = \frac{1}{h} \sum_j g_j \chi^{\Gamma_i}(C_j) s_j`.

In the cyclic-type groups (``C{n}``, ``C{n}h``, ``S{n}``), PoSym combines each pair of
complex-conjugate irreducible representations into a single real, two-dimensional
``E`` representation. For these ``E`` representations the denominator is
:math:`2h`, and :math:`M^{-1}` applies it automatically.

