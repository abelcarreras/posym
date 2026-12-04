Wave Function Symmetry
=======================

PoSym supports symmetry determination for both single-determinant and
multi-configurational wave functions.

The examples on this page continue the water example of :doc:`orbital_symmetry`:
``orbitals`` is the list of the seven STO-3G molecular orbitals built there, of which
the first five are occupied in the ground state. The script
``examples/wf_multi_determinant.py`` in the repository shows a larger example: a
configuration interaction wave function of methane in ``Td``.

Single-Determinant Wave Functions
---------------------------------

:class:`~posym.SymmetrySingleDeterminant` computes the symmetry of a
Slater determinant from its occupied orbitals, one list for each spin. Each orbital
is a :class:`~posym.basis.BasisFunction`, for example built with
:func:`~posym.tools.build_orbital`:

.. code-block:: python

   from posym import SymmetrySingleDeterminant

   occupied = orbitals[:5]

   ground = SymmetrySingleDeterminant('c2v',
                                      alpha_orbitals=occupied,
                                      beta_orbitals=occupied)
   print('Ground state:', ground)

   # one beta electron promoted from orbital 5 (1b1) to orbital 6 (4a1)
   excited = SymmetrySingleDeterminant('c2v',
                                       alpha_orbitals=occupied,
                                       beta_orbitals=orbitals[:4] + [orbitals[5]])
   print('Excited determinant:', excited)

Output::

   Ground state: A1
   Excited determinant: B1

The symmetry is computed via the determinant of the orbital overlap
matrices under each symmetry operation:

.. math::

   \det \left[ \langle \phi_i | \hat{R} \phi_j \rangle \right]

for the alpha and beta spin blocks separately, then multiplied. The orbitals should
be normalised, as the orbitals of an SCF calculation are. Either spin list can be
empty, but not both (see :ref:`limitations`).

Multi-Determinant Wave Functions
--------------------------------

:class:`~posym.SymmetryMultiDeterminant` handles CI-type wave functions defined as
linear combinations of Slater determinants,
:math:`\Psi = \sum_I c_I D_I`. All the determinants are built from one list of
orbitals, which is used for both spins (restricted orbitals). Each configuration is a
dictionary with the amplitude :math:`c_I` and the occupation of every orbital for
each spin. The example combines the two determinants of the 1b\ :sub:`1` →
4a\ :sub:`1` excitation:

.. code-block:: python

   import numpy as np
   from posym import SymmetryMultiDeterminant
   import posym.algebra as al

   c = 1 / np.sqrt(2)

   configurations = [
       {'amplitude': c,
        'occupations': {'alpha': [1, 1, 1, 1, 0, 1, 0],
                        'beta':  [1, 1, 1, 1, 1, 0, 0]}},
       {'amplitude': -c,
        'occupations': {'alpha': [1, 1, 1, 1, 1, 0, 0],
                        'beta':  [1, 1, 1, 1, 0, 1, 0]}},
   ]

   wf_ci = SymmetryMultiDeterminant('c2v',
                                    orbitals=orbitals,
                                    configurations=configurations)

   print('CI state:', wf_ci)
   print('Norm: {:.4f}'.format(al.norm(wf_ci)))

Output::

   CI state: B1
   Norm: 1.0000

The input is not checked, so it must follow these rules:

- Each occupation vector has one entry (1 or 0) for each orbital in ``orbitals``, in
  the same order. If a vector is shorter, the orbitals beyond its end are treated as
  occupied.
- All configurations have the same number of alpha electrons and the same number of
  beta electrons.
- The amplitudes are normalised, :math:`\sum_I c_I^2 = 1`. The result is not
  normalised by PoSym: with all the amplitudes above multiplied by 3, the state is
  reported as ``9 B1``. :func:`posym.algebra.norm` returns this total weight, so use
  it to check the normalisation.

The overlap between two Slater determinants is computed as:

.. math::

   \langle D_I | \hat{R} D_J \rangle =
   \det \mathbf{S}_{IJ}^\alpha \times \det \mathbf{S}_{IJ}^\beta

where :math:`\mathbf{S}_{IJ}^\alpha` is the sub-matrix of the orbital
overlap matrix, :math:`S_{ij} = \langle \phi_i | \hat{R} \phi_j \rangle`, selected by
the occupation patterns of determinants :math:`I` and :math:`J`. The overlap of the
wave function is the sum over all pairs of determinants:

.. math::

   \langle \Psi | \hat{R} \Psi \rangle =
   \sum_{IJ} c_I c_J \langle D_I | \hat{R} D_J \rangle

Symmetry Centre and Orientation
-------------------------------

As for orbitals, the centre and the orientation are found from the Gaussian centres of
the orbitals, and ``center`` is in Ångström. The methane example passes
``center=[0, 0, 0]``, which puts the symmetry centre on the carbon atom at the origin.
To use the frame of the molecular geometry, pass ``orientation_angles`` and
``center`` from a :class:`~posym.SymmetryMolecule` built with coordinates in Ångström
(see :ref:`units-conventions`).
