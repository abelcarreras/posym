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

.. note::

   PoSym includes C extensions for Gaussian integrals and permutation
   algorithms. ``pip`` installs a pre-built wheel when one exists for your
   platform and Python version. Otherwise it compiles the extensions during
   installation, which requires a C compiler.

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
