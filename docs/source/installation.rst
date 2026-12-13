Installation Guide
==================

This guide explains how to install the ``hmp`` package.

We recommend using a virtual environment to manage dependencies.
See the `official Python venv guide <https://docs.python.org/3/tutorial/venv.html>`_
for instructions, or use
`Anaconda <https://www.anaconda.com/products/distribution>`_
to create a conda environment.


Step 1: Install Python
----------------------

Install `Python <https://www.python.org/>`_ if it is not already installed.


Step 2: Install pip
-------------------

If pip is not installed, follow the
`pip installation guide <https://pip.pypa.io/en/stable/installation/>`_.


Step 3: Install HMP
-------------------

**Stable release**

To install the specified HMP release using pip, run:

.. code-block:: bash

   pip install hmp==1.0.0-b5


**Development version (unstable)**

If you want to use the development version, clone the repository using Git:

.. code-block:: bash

   git clone https://github.com/gweindel/hmp.git
   cd hmp
   git switch devel

Then install the package in editable mode:

.. code-block:: bash

   pip install -e .

.. warning::

   The development branch is unstable and may contain bugs or
   experimental features not present in the released versions.

   The documentation is built for the latest release and may not
   accurately reflect changes introduced in the development branch.


Step 4: Verify Installation
---------------------------

To verify that ``hmp`` has been successfully installed, open a Python
console and run:

.. code-block:: python

   import hmp

If no error occurs, the package has been successfully imported.
