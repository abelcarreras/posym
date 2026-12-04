.. _permutation-algorithms:

Permutation Algorithms
======================

When computing symmetry overlaps for molecular geometries, PoSym must
determine how atoms permute under each symmetry operation. This is the
permutation assignment problem.

The Problem
-----------

Given a set of atoms with coordinates :math:`\{\mathbf{r}_i\}` and
symbols :math:`\{s_i\}`, and a symmetry operation :math:`\hat{R}`
(rotation, reflection, etc.), we need to find the permutation :math:`\pi`
that maps each atom to its image under :math:`\hat{R}`:

.. math::

   \langle \mathbf{P} | \hat{R} \mathbf{P} \rangle =
   \sum_i \langle \mathbf{r}_i | \hat{R} \mathbf{r}_{\pi(i)} \rangle

The permutation must be consistent with the group multiplication table:
the permutation for each operation must satisfy the same relations as
the corresponding 3x3 matrices.

Hungarian Algorithm (Default)
-----------------------------

The default method uses the Hungarian algorithm (linear sum assignment)
via :func:`~posym.permutation.hungarian.get_permutation_hungarian`:

.. code-block:: python

   from posym.config import Configuration

   Configuration().algorithm = 'hungarian'

This is fast but approximate. For each generator operation, the algorithm:

1. Computes the cost matrix :math:`C_{ij} = -\langle \mathbf{r}_i | \hat{R} \mathbf{r}_j \rangle`
2. Solves the assignment problem to minimize :math:`\sum_i C_{i, \pi(i)}`
3. Restricts permutations to atoms with the same label

The permutations of the other operations are then obtained by composing the
generator permutations. The Hungarian step does not check that the resulting
permutations are consistent with the group. If the symmetrized structure built
from them is not symmetric, PoSym emits an ``IncoherenceWarning`` ("Fail to
symmetrize structure. CSM may be incorrect"). In that case, try the exact algorithm
or a smaller ``label_tolerance``.

The Hungarian algorithm is :math:`\mathcal{O}(n^3)` in the number of
atoms, making it suitable for large systems.

Exact Algorithm
---------------

For cases where the Hungarian approximation is insufficient:

.. code-block:: python

   Configuration().algorithm = 'exact'

The exact method enumerates all valid permutation assignments for the
group generators that satisfy:

- Atom labels must match after permutation
- Orbit structures from generator permutations must be compatible
- The composed permutations (corresponding to non-generator operations)
  must respect the group's multiplication table

For each valid permutation set, the full symmetry measure is computed
and the set maximizing the totally symmetric character is selected.

For each generator, the exact method goes through all :math:`n!` permutations of
the :math:`n` atoms, keeps those that pass the label and orbit checks, and then
evaluates every combination over the generators. The cost therefore grows
factorially with the number of atoms, so use it only for small molecules. A
smaller ``label_tolerance`` (below) reduces the number of combinations that are
evaluated, but not the :math:`n!` loop over permutations.

Label Tolerance
---------------

Before assigning permutations, PoSym can split each element symbol into finer
labels for atoms that cannot be equivalent. Only atoms with the same label are
allowed to exchange places, which reduces the permutation search. The split
uses the eigen-decomposition of the matrix of dot products of the centred
atomic coordinates.

The :attr:`~posym.config.Configuration.label_tolerance` parameter is a
**relative, dimensionless** threshold: a fraction of the trace of that matrix. It
does not depend on the units of the coordinates.

.. code-block:: python

   Configuration().label_tolerance = 0.01

- ``1.0`` (default): no splitting. All atoms of the same element can be permuted.
- Smaller values split more. For 1,1,1-trichloroethane (``Cl3C-CH3``), ``0.01``
  separates the two carbon atoms, while the three Cl atoms and the three H atoms
  each keep a common label.
- Too small a value can separate atoms that should be equivalent. In the same
  molecule with random distortions of about 0.05 Å, ``0.01`` already gives the
  three Cl atoms different labels, while ``0.1`` keeps them together.
