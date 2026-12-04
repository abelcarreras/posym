.. _limitations:

Known Limitations
=================

This page lists what the current version of PoSym does not support, and the
known issues that can give errors or wrong results without an error. The other
pages of this guide link here where relevant.

Point Groups
------------

- Generic groups are available only in these ranges: ``C{n}`` for 1 ≤ n ≤ 10;
  ``C{n}v``, ``C{n}h``, ``D{n}``, ``D{n}h`` and ``D{n}d`` for 2 ≤ n ≤ 10; and
  ``S{n}`` for even n with 4 ≤ n ≤ 20. See :doc:`point_groups`.
- A group that needs a proper rotation of order larger than 10 (for example
  ``C11`` or ``D12h``) prints ``ko 11`` (the order) and calls ``exit()``. A script
  stops there with exit status 0, as if it had finished normally. Other labels
  outside the ranges (``S3``, ``C1v``, ``D1``, ``C1h``, ...) raise an exception.
- Linear groups (C\ :sub:`∞v`, D\ :sub:`∞h`) are not supported. A common
  alternative is to analyse linear molecules in a subgroup, such as C\ :sub:`2v`
  for C\ :sub:`∞v` and D\ :sub:`2h` for D\ :sub:`∞h`.

Geometry and Orientation
------------------------

- :attr:`~posym.SymmetryMolecule.opt_coordinates` rotates the molecule in the
  wrong direction. Its result is aligned with the reference frame only when the
  optimal rotation is its own inverse. :ref:`units-conventions` shows how to align
  the coordinates.
- With the default ``'hungarian'`` algorithm, the atomic permutations are not
  checked against the group. When the symmetrized structure built from them is not
  symmetric, PoSym emits an ``IncoherenceWarning`` and the CSM may be wrong. See
  :doc:`molecular_geometry`.
- For each generator of the group, the ``'exact'`` algorithm goes through all
  n! permutations of the n atoms, whatever their labels. Its cost grows
  factorially, so it is practical only for small molecules. See
  :ref:`permutation-algorithms`.
- The orientation cache can give the wrong orientation to structures with more
  than 333 atoms analysed in the same session. See :doc:`configuration`.
- In groups where the choice of axes is a convention, such as C\ :sub:`2v`, labels
  such as B\ :sub:`1` and B\ :sub:`2` can swap depending on the orientation of the
  input molecule. See :ref:`units-conventions`.

Normal Modes and Displacements
------------------------------

- :class:`~posym.SymmetryNormalModesProjection` assumes that the modes are
  orthonormal and does not check it. Other modes give meaningless results.
- :class:`~posym.SymmetryAdaptedCoordinates` works only for the groups ``C1``,
  ``Cs`` and ``Ci``. Non-Abelian groups raise an exception, and Abelian groups with
  a proper rotation (``C2``, ``C2v``, ``D2h``, ...) fail with a ``ValueError``.
  See :doc:`symmetry_adapted`.

Functions, Orbitals and Wave Functions
--------------------------------------

- A function whose Gaussians all sit on a single centre, such as one atomic orbital
  or the orbitals of an isolated atom, cannot be analysed:
  :class:`~posym.SymmetryGaussianLinear` raises
  ``Exception('No permutation has been defined in', ...)``.
- :class:`~posym.SymmetrySingleDeterminant` needs at least one orbital. With both
  orbital lists empty it fails with a NumPy ``AxisError``.
- :class:`~posym.SymmetryMultiDeterminant` takes a single list of orbitals for both
  spins, so it supports only restricted orbitals (the same spatial orbitals for
  alpha and beta electrons).
- :class:`~posym.SymmetryMultiDeterminant` does not check its input. Each
  occupation vector must have one entry per orbital; with a shorter vector, the
  orbitals beyond its end are treated as occupied. All configurations must have the
  same number of alpha electrons and the same number of beta electrons. The result
  is not normalised, so the amplitudes should satisfy
  :math:`\sum_I c_I^2 = 1`. See :doc:`wave_function_symmetry`.
- Densities and operators built with :func:`~posym.tools.build_density` contain one
  product for each pair of basis functions, so their analysis becomes slow for large
  basis sets. :func:`~posym.tools.get_self_similarity` computes four-centre integrals
  in Python and is slower still. It also requires ``sympy``.

Interfaces to Electronic Structure Programs
-------------------------------------------

- :func:`~posym.tools.get_basis_set_pyscf` supports s, p and d shells only, and
  builds every d shell as five spherical functions in PySCF's order. It does not
  support Cartesian basis sets (``cart=True``) or generally contracted shells
  (several contracted functions sharing the same exponents). In those cases the
  basis functions do not match the molecular orbital coefficients. Check that
  ``len(basis_set) == mol.nao``.
- :func:`~posym.tools.get_basis_set` supports the shell types ``s``, ``sp``, ``p``,
  ``d``, ``f`` (Cartesian) and ``d_``, ``f_`` (spherical). Other shells raise an
  exception. Its coordinates are in Ångström unless ``use_angstrom=False`` is
  passed. See :doc:`external_tools`.
