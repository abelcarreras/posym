Development
===========

This page describes how to work on PoSym itself: building it from source, running
the tests and building this documentation.

Building from Source
--------------------

.. code-block:: bash

   git clone https://github.com/abelcarreras/posym
   cd posym
   pip install -e .

The editable installation compiles the C extensions (``c/integrals.c`` and
``c/permutations.c``) and places them inside the ``posym`` folder, so changes to the
Python code take effect without reinstalling. Changes to the C code need
``pip install -e .`` again. The compilation needs a C compiler and a ``gcc``
command; see :doc:`getting_started`.

The version number is ``__version__`` in ``posym/__init__.py``.

Running the Tests
-----------------

The tests use ``pytest`` and run against the installed package. Run them from the
``test`` folder, as the continuous integration does:

.. code-block:: bash

   pip install pytest
   cd test
   pytest

The molecular structures used by the tests are in ``test/molecules``.

Code Style
----------

The continuous integration runs ``flake8``. It fails on syntax errors and undefined
names, and reports other style issues as warnings:

.. code-block:: bash

   pip install flake8
   flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
   flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

Building the Documentation
--------------------------

The documentation uses Sphinx. Install the extra ``docs`` dependencies and build the
HTML pages:

.. code-block:: bash

   pip install -e ".[docs]"
   cd docs
   make html

The pages are written to ``docs/_build/html``. Without ``make``, run
``sphinx-build -b html docs docs/_build/html`` from the repository root.

- The example notebooks are rendered with ``nbsphinx``, which also needs
  `pandoc <https://pandoc.org>`_ installed on the system.
- The notebooks are not executed during the build (``nbsphinx_execute = 'never'``
  in ``docs/conf.py``): the pages show the outputs stored in the notebook files.
- The API reference is generated from the docstrings. The C extensions are mocked
  (``autodoc_mock_imports``), so the documentation builds without compiling them.
- Read the Docs builds the documentation with the configuration in
  ``.readthedocs.yaml``.

Continuous Integration
----------------------

The workflow in ``.github/workflows/python-publish.yml`` runs ``flake8`` and the
tests on Python 3.11 to 3.13 for every push and pull request. On the ``master``
branch it then builds the wheels with ``cibuildwheel`` (CPython 3.8 to 3.11 on Linux,
Windows and macOS) and the source distribution, and uploads them to PyPI.
