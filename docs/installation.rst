Installation
************

Requirements
============

The package supports all actively maintained Python versions (currently 3.11 to 3.15).
The required dependencies are installed automatically:

    * ``numpy``
    * ``scipy``
    * ``scikit-learn``
    * ``pandas``
    * ``joblib``
    * ``minisom``

Some functionalities rely on optional dependencies, which can be installed as extras:

    * ``visualization``: ``matplotlib`` and ``seaborn`` for the plotting functions,
    * ``deep``: ``tensorflow`` for the ``DEAGO`` oversampler (note that ``tensorflow`` does not provide packages for every supported Python version),
    * ``all``: all of the above.

For out of box imbalanced datasets to experiment with, consider installing the ``common_datasets`` package.

Install from PyPI
=================

.. code-block:: bash

    > pip install smote-variants

or, with optional dependencies:

.. code-block:: bash

    > pip install "smote-variants[all]"

Install from GitHub
===================

.. code-block:: bash

    > pip install git+https://github.com/analyticalmindsltd/smote_variants.git

Development installation
========================

The development dependencies are specified as dependency groups (PEP 735) in ``pyproject.toml``:

.. code-block:: bash

    > git clone https://github.com/analyticalmindsltd/smote_variants.git
    > cd smote_variants
    > pip install -e ".[all]" --group dev
    > pre-commit install

Running the tests (in parallel) and the checks:

.. code-block:: bash

    > pytest -n auto
    > ruff check . && ruff format --check .
    > mypy
