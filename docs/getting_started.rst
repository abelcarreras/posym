Getting Started
===============

Installation
------------

PoSym can be installed directly from PyPI:

.. code-block:: bash

   pip install posym

Or from source:

.. code-block:: bash

   git clone https://github.com/abelcarreras/posym
   cd posym
   pip install -e .

Pre-built Wheels and Compilation
--------------------------------

PoSym includes C extensions for Gaussian integrals and permutation algorithms.
``pip`` installs a pre-built wheel when one exists for your platform and Python
version. At the time of writing (version 1.3.2), wheels are published on PyPI for
CPython 3.8 to 3.11 on:

- Linux, x86_64 and i686 (glibc and musl)
- macOS, x86_64 and universal2 (arm64 only for Python 3.8)
- Windows, 32 and 64 bit

The current list is on the `PyPI files page <https://pypi.org/project/posym/#files>`_.
For other combinations, notably Python 3.12 or later and Linux on ARM (aarch64),
``pip`` builds PoSym from source. This needs:

- a C compiler, together with the Python development headers
- a command named ``gcc`` on the ``PATH``: the build script runs ``gcc`` to decide
  whether to compile with OpenMP, and the installation fails if the command is not
  found

The integrals are parallelized with OpenMP when ``gcc`` is the GNU compiler. When
``gcc`` is Apple's clang, as on a default macOS installation, OpenMP is disabled
and the integrals run on a single thread.

Dependencies
------------

Required (installed automatically by ``pip``):

- numpy
- scipy
- pandas

Optional, needed only for specific features:

- sympy: :func:`posym.tools.get_self_similarity`
- PySCF or PyQchem: interfaces to electronic structure calculations
  (see :doc:`user_guide/external_tools`)
- matplotlib: plotting in some examples

Quick Example
-------------

Here is a minimal example creating symmetry objects and performing
direct products:

.. code-block:: python

   from posym import PointGroup, SymmetryObject

   pg = PointGroup(group='Td')
   print(pg)

   a1 = SymmetryObject.from_label(group='Td', rep='A1')
   t1 = SymmetryObject.from_label(group='Td', rep='T1')
   e = SymmetryObject.from_label(group='Td', rep='E')

   print('t1 * t1:', t1 * t1)
   print('t1 * e:', t1 * e)

For a more thorough introduction, see the :doc:`user_guide/index`.

Troubleshooting
---------------

``ModuleNotFoundError: No module named 'posym.permutation.permutations'`` (or ``posym.integrals``)
   Python is importing a copy of the source code whose C extensions have not been
   compiled. This happens when Python runs from the root of a cloned repository: the
   local ``posym`` folder takes precedence over the installed package. Run Python
   from another folder, or compile the extensions in place with ``pip install -e .``.

The program stops after printing ``ko 11`` (or another number)
   The point group needs a rotation of order larger than 10, which is not supported.
   See :ref:`limitations`.

``IncoherenceWarning: Fail to symmetrize structure. CSM may be incorrect``
   The atomic permutations found for the symmetry operations are not consistent with
   the group. See the coherence warnings section of :doc:`user_guide/molecular_geometry`.

``DeprecationWarning: initialize with SymmetryObject.from_label(irrep) instead``
   Create symmetry objects from labels with
   ``SymmetryObject.from_label(group, label)`` instead of
   ``SymmetryObject(group, rep=label)``.

Orbital symmetries are wrong with a PySCF basis
   Check that ``len(get_basis_set_pyscf(mol)) == mol.nao``. Cartesian and generally
   contracted basis sets are not supported, and shells beyond d raise an exception
   (see :ref:`limitations`).
