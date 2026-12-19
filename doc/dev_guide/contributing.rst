.. _contributing:

============
Contributing
============

pyxem is a community maintained project. We welcome contributions in the form of bug
reports, documentation, code, feature requests, and more. These guidelines provide
resources on how best to contribute.

For new users, checking out the `GitHub guides <https://guides.github.com>`_ are
recommended.

Questions, comments, and feedback
=================================

Have any questions, comments, suggestions for improvements, or any other
inquiries regarding the project? Feel free to
`ask a question <https://github.com/pyxem/pyxem/discussions>`_,
`open an issue <https://github.com/pyxem/pyxem/issues>`_ or
`make a pull request <https://github.com/pyxem/pyxem/pulls>`_ in our GitHub
repository.

.. _setting-up-a-development-installation:

First Time Contributing
=======================

One of the best things that first time contributors can do is help to improve our
documentation, our `demos <https://github.com/pyxem/pyxem-demos>`_ or report a bug.

If you have a workflow that you don't see covered in the demos feel free to submit an
`issue <https://github.com/pyxem/pyxem-demos/issues>`_ and someone can help you with the
process of adding to the demos.

Setting up a development installation
=====================================

You need a `fork <https://docs.github.com/en/get-started/quickstart/contributing-to-projects#about-forking>`_ of the
`repository <https://github.com/pyxem/pyxem>`_ in order to make changes to pyxem.

Make a local copy of your forked repository and change directories::

    git clone https://github.com/your-username/pyxem.git
    cd pyxem

Set the ``upstream`` remote to the main pyxem repository::

    git remote add upstream https://github.com/pyxem/pyxem.git

We recommend installing in a `conda environment
<https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html>`_
with the `Miniconda distribution <https://docs.conda.io/en/latest/miniconda.html>`_::

   conda create --name pyxem
   conda activate pyxem

Then, install the development, test, and documentation dependencies while making the
development version available globally (in the ``conda`` environment)::

   pip install --editable '.[dev,tests,doc]'

The ``dev``, ``tests``, and ``doc`` extras are separate and can also be installed
independently when only a subset is needed.

Code style
==========

The code making up pyxem is formatted closely following the `Style Guide for Python Code
<https://www.python.org/dev/peps/pep-0008/>`_ with `The Black Code style
<https://black.readthedocs.io/en/stable/the_black_code_style/index.html>`_. Note that
``black`` won't format `docstrings <https://www.python.org/dev/peps/pep-0257/>`_.

Package imports should be structured into three blocks with blank lines between
them (descending order): standard library (like ``os`` and ``typing``), third
party packages (like ``numpy`` and ``hyperspy``) and finally pyxem imports.

Making changes
==============

Create a new feature branch::

    git checkout main -b your-awesome-feature-name

When you've made some changes you can view them with::

    git status

Add and commit your created, modified or deleted files::

   git add my-file-or-directory
   git commit -s -m "An explanatory commit message"

The ``-s`` makes sure that you sign your commit with your `GitHub-registered email
<https://github.com/settings/emails>`_ as the author. You can set this up following
`this GitHub guide <https://help.github.com/en/github/setting-up-and-managing-your-github-user-account/setting-your-commit-email-address>`_.

Keeping your branch up-to-date
==============================

Switch to the ``main`` branch::

   git checkout main

Fetch changes and update ``main``::

   git pull upstream main --tags

Update your feature branch::

   git checkout your-awesome-feature-name
   git merge main

Sharing your changes
====================

Update your remote branch::

   git push -u origin your-awesome-feature-name

You can then make a `pull request
<https://guides.github.com/activities/forking/#making-a-pull-request>`_ to pyxem's
``main`` branch. Good job!

AI-assisted contributions
=========================

pyxem welcomes contributions produced with the help of AI assistants. We ask
contributors to review, understand, and take full responsibility for the changes
they submit; all contributions must meet the same quality bar.

For background on reviewer effort and practices that keep AI-assisted contributions
reviewable, see HyperSpy's `Coding with AI assistants
<https://hyperspy.org/hyperspy-doc/current/dev_guide/coding_with_ai.html>`_,
particularly its discussions of effort asymmetry and review-efficient pull requests.
These are recommended practices, not additional pyxem policy requirements.

pyxem's `AI policy <https://github.com/pyxem/pyxem/blob/main/AI-POLICY.md>`_
applies to all AI-assisted contributions. Every AI-assisted commit must carry the
trailer ``Assisted-by: <tool>:<model>``, naming the tool used directly rather than
a wrapper. Do not add ``Co-authored-by:`` trailers for AI tools; they are reserved
for human co-authors. Disable your tool's automatic co-author injection before
committing.

Install the hooks before your first commit::

   pre-commit install

The commit-msg hook and pull-request CI check screen for prohibited AI co-author
trailers. Declare AI assistance in the pull-request template, and review and
understand every submitted line regardless of whether AI tools were used.


Deprecations
============
We attempt to adhere to semantic versioning as best we can. This means that as little,
ideally no, functionality should break between minor releases. Deprecation warnings
are raised whenever possible and feasible for functions/methods/properties/arguments,
so that users get a heads-up one (minor) release before something is removed or changes,
with a possible alternative to be used.

Use ``deprecated`` for functions and methods, and ``deprecated_argument`` for
arguments, imported from ``pyxem.utils._deprecated``. Place the appropriate
decorator directly above the function or method::

    from pyxem.utils._deprecated import deprecated, deprecated_argument

    @deprecated(since="0.8", removal="0.9", alternative="bar")
    def foo(n):
        """Some docstring."""
        return n + 1

    @deprecated_argument(
        name="old", since="0.8", removal="0.9", alternative="new"
    )
    def bar(self, **kwargs):
        return kwargs

These helpers emit ``VisibleDeprecationWarning``; ``deprecated`` also adds
deprecation information to the docstring.

Running and writing tests
=========================

All functionality in pyxem is tested via the `pytest <https://docs.pytest.org>`_
framework. Most tests reside in ``pyxem/tests``, with data-loader tests in
``pyxem/data/test``. Tests are short methods that call functions in pyxem and compare
resulting output values with known answers. Install the test dependencies::

   pip install --editable '.[tests]'

Run the full suite from the project root::

   pytest --cov=pyxem --pyargs pyxem

Using ``--pyargs pyxem`` includes both test locations. Tests marked as slow are
skipped unless you add ``--runslow``. CI runs the full suite with::

   pytest --cov=pyxem --runslow --pyargs pyxem --durations=50 --timeout=360

The ``--cov`` flag makes `coverage.py <https://coverage.readthedocs.io/en/latest/>`_
print a nice report in the terminal. For an even nicer presentation, you can use
``coverage.py`` directly::

   coverage html

Then, you can open the created ``htmlcov/index.html`` in the browser and inspect
the coverage in more detail.

Docstring examples are tested
`with pytest <https://docs.pytest.org/en/stable/doctest.html>`_ as well::

   pytest --doctest-modules --doctest-continue-on-failure --ignore-glob=pyxem/tests --ignore-glob=pyxem/data pyxem

The root ``pytest.ini`` contains additional module exclusions, and CI marks this
doctest step as ``continue-on-error``.


Building and writing documentation
==================================

We use `Sphinx <https://www.sphinx-doc.org/en/master/>`_ for documenting functionality.
Install necessary dependencies to build the documentation::

   pip install --editable '.[doc]'

Full tutorial documentation uses the external ``pyxem-demos`` repository. From the
project root, clone or update the demos and build the documentation::

   cd doc
   make demos
   make html

``make demos`` requires network access and clones or pulls ``pyxem-demos`` into
``doc/tutorials/pyxem-demos``. It is separate from ``make html`` and is not required
for builds that do not include tutorials.

If the build is successful, the documentation will be available in the
``doc/_build/html`` directory. You can open the created ``index.html`` in the browser
and inspect the documentation in more detail.

The documentation's HTML pages are built in the ``doc/_build/html`` directory from files
in the `reStructuredText (reST)
<https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`_ plaintext
markup language. They should be accessible in the browser by typing
``file:///your-absolute/path/to/pyxem/doc/_build/html/index.html`` in the address bar.

Tips for writing Jupyter notebooks that are meant to be converted to reST text files by
`nbsphinx <https://nbsphinx.readthedocs.io/en/latest/>`_:

- Use ``_ = ax[0].imshow(...)`` to disable Matplotlib output if a Matplotlib
  command is the last line in a cell.
- Refer to our API reference with this general markdown syntax:
  :code:`:meth:`~.signals.Diffraction2D.get_azimuthal_integral1d`` which will be
  displayed as :meth:`~.signals.Diffraction2D.get_azimuthal_integral1d` or
  :code:`:meth:`pyxem.signals.Diffraction2D.get_azimuthal_integral1d`` to have the full
  path: :meth:`pyxem.signals.Diffraction2D.get_azimuthal_integral1d`
- Reference external APIs via standard markdown like :code:`:class:`hyperspy.api.signals.Signal2D``,
  which will be displayed as :class:`hyperspy.api.signals.Signal2D`.
- The Sphinx gallery thumbnail used for a notebook is set by adding the
  ``nbsphinx-thumbnail`` tag to a code cell with an image output. The notebook
  must be added to the gallery in the README.rst to be included in the
  documentation pages.

Switching between Documentation Versions
----------------------------------------

To make switching between documentation versions easier, we have a version switcher
in the documentation. This switcher is located in the ``doc/_static/switcher.json`` file
or at https://pyxem.org/dev/_static/switcher.json.  Because the switcher
points to the latest version of the documentation, any update to the documentation will
be retroactively applied to all previous versions which have the switcher enabled.

To update the switcher, you will need to update the ``doc/_static/switcher.json`` file
with the new version number. This will ensure that the version switcher in the
documentation is up to date.

Continuous integration (CI)
===========================

We use `GitHub Actions <https://github.com/pyxem/pyxem/actions>`_ to ensure that pyxem
can be installed on Windows, macOS and Linux (Ubuntu). After a successful installation,
the CI server runs the tests. After the tests return no errors, code coverage is
reported to `Codecov <https://app.codecov.io/gh/pyxem/pyxem>`_.

Making a release
================

Follow `RELEASE.rst <https://github.com/pyxem/pyxem/blob/main/RELEASE.rst>`_ for
release preparation, tagging, publishing, and post-release steps.

The version and credits are maintained in ``pyxem/release_info.py`` and
``.zenodo.json``. Create a tagged GitHub release targeting ``main``; the PyPI
workflow runs when a release is published or manually dispatched, not from a tag
push alone. After the documentation is public, update
``doc/_static/switcher.json`` with the new version.
