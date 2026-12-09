# Build and check the RadonPy documentation

Use Python 3.12 for the docs environment. From the repository root on Linux or
WSL, set up an isolated environment outside the checkout.

```sh
python3.12 -m venv "$HOME/.venvs/radonpy-docs"
source "$HOME/.venvs/radonpy-docs/bin/activate"
python -m pip install -r docs/requirements.txt
python -m pip check
```

On Windows, use `py -3.12 -m venv "$env:LOCALAPPDATA/radonpy-docs"` and
activate it with `& "$env:LOCALAPPDATA/radonpy-docs/Scripts/Activate.ps1"`.
The docs requirements are separate from the scientific simulation environment.

## Build and review

Run the same checks as the docs workflow from the repository root.

```sh
python -m unittest discover -s tools/docs -v
python -m unittest discover -s tools/docstrings -v
python tools/docs/check_docs.py --out-dir docs/_build/qa --clean
python tools/docs/check_guides.py --html docs/_build/html
python tools/docs/check_tutorials.py --html docs/_build/html
python -m http.server 8000 --directory docs/_build/html
```

Open [the local site](http://127.0.0.1:8000/) while the server is running.
Stop the server with Ctrl+C. For day-to-day edits, omit `--clean` to reuse
generated files. Clean mode removes only the configured generated AutoAPI
sources and HTML. Keep generated files out of version control.

Edit API prose in the source docstrings. AutoAPI reads the package source
without importing it. Napoleon renders NumPy-style docstrings and MyST
renders the guide pages. The QA command runs the Phase 1 audit, static
numpydoc checks, a strict Sphinx build, and inventory and local link checks.
Use each tool's `--help` for standalone commands. Check warning locations
against the defining docstrings. Keep RadonPy cross-references strict and
use text for external types when the build has no offline inventory.

The lint command scans all package source files. Required checks cover
missing docstrings, parameter declarations, and required return and yield
documentation. Constructor parameter findings are accepted only when the
Phase 1 audit confirms the class documents them. The CSV retains deferred
editorial findings and local definitions outside the API inventory.

## Update dependencies

In a fresh Python 3.12 environment, install `docs/requirements.in` and
run `python -m pip freeze`. Update the pins in `docs/requirements.txt`,
retaining platform markers for platform-specific packages. Recreate a second
environment from those pins, run `pip check`, and rerun the clean QA command.

The Read the Docs example is kept under `docs/` for a later deployment phase.

## Maintain the User Guide and examples

Edit the MyST pages under `docs/source/` and add entries to the appropriate
toctree. Link to the defining API with a fully qualified Python domain role.
Record engine scope, protocol settings and validation evidence under
`docs/phase3_1/`. Keep historical resources and their links intact.

For executable examples, use a Python 3.9-compatible script as the source
of the calculation. A companion notebook should call the same function
with the same settings. Include the script with `literalinclude` and link
both formats with the download role. Register the example in
`EXAMPLE_MATRIX.csv` and extend `tools/docs/check_guides.py` when adding a new
example. Clear notebook outputs before saving. Run the examples separately
from the docs build in a RadonPy runtime environment, writing to a dedicated
output directory. The docs workflow validates the sources and rendered
navigation without starting Python kernels or scientific engines.

## Maintain the tutorial catalog

Keep the page, Python script and notebook under the same tutorial stem. Share
calculations between the script and notebook. Validate installation-free CLI
help and both dry-run modes, then run feasible science smoke checks separately
in a runtime environment outside the checkout. Update the stage-specific
`docs/phase3_2/TUTORIAL_MATRIX.csv` and sanitized evidence together, and keep
the matching status notes on the page and notebook. The tutorial QA checks
those notes, required downloads, Python 3.9 syntax and the reference manifest.
Full-length production and reference results are Phase 5 work.
