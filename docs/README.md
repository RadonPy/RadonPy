# Build and maintain the RadonPy documentation

From the repository root, set up a Python 3.12 environment outside the checkout.

```sh
python3.12 -m venv "$HOME/.venvs/radonpy-docs"
source "$HOME/.venvs/radonpy-docs/bin/activate"
python -m pip install -r docs/requirements.txt
python -m pip check
```

On Windows, use `py -3.12 -m venv "$env:LOCALAPPDATA/radonpy-docs"` and activate it with
`& "$env:LOCALAPPDATA/radonpy-docs/Scripts/Activate.ps1"`. The documentation
environment uses the pinned dependencies in this directory. Use a separate
RadonPy runtime for example calculations and notebook kernels.

## Build and review

Run the checks used by the documentation workflow.

```sh
python -m unittest discover -s tools/docs -v
python -m unittest discover -s tools/docstrings -v
python tools/docs/check_docs.py --out-dir docs/_build/qa --clean
python tools/docs/check_guides.py --html docs/_build/html
python tools/docs/check_tutorials.py --html docs/_build/html
python -m http.server --bind 127.0.0.1 8000 --directory docs/_build/html
```

Open [the local preview](http://127.0.0.1:8000/) and stop the server with Ctrl+C.
The HTML and QA reports stay under `docs/_build/`. Clean mode removes generated
AutoAPI sources and the HTML output before rebuilding. For an incremental build,
omit `--clean`. Keep generated output outside version control.

Edit API documentation in the source docstrings. AutoAPI reads the source
statically, Napoleon renders NumPy-style docstrings and MyST renders the guide
pages. `check_docs.py` runs the Docstring audit, required numpydoc checks, the
guarded strict build, API inventory and local link checks. The ordinary audit
runs without a local review ledger. For an optional supplemental audit, pass
an explicit `--review` CSV to `tools/docstrings/audit_docstrings.py`. The
historical source-snapshot checks `check_source_integrity.py` and
`verify_docstring_only.py` take explicit inputs and are outside regular
acceptance.

When adding an API, review the expected counts and the public inventory from a
clean build. When adding an executable example or tutorial, register it in the
[QA tables](qa/README.md) and update the corresponding checker catalog. Use a
Python 3.9-compatible script, share its execution path with the notebook, link
both downloads and clear saved notebook output. Keep the tutorial page,
notebook and CLI validation states synchronized. Run help, dry runs and scoped
calculation tests separately. See the [artifact contract](qa/artifact_contract.md)
for evidence and reference datasets. Maintainers retain detailed development
records locally. The public QA tables provide the inputs for a clean checkout.

## Update dependencies

Resolve `docs/requirements.in` in a fresh Python 3.12 environment and use
`python -m pip freeze` to review pins for `docs/requirements.txt`. Preserve any
platform markers. Reinstall from the proposed lock in a second environment,
run `pip check` and repeat the clean documentation checks before merging.

## Read the Docs

The [root configuration](../.readthedocs.yaml) selects Ubuntu 24.04, Python 3.12
and the pinned docs requirements. Read the Docs performs a strict Sphinx HTML
build. GitHub Actions runs the full guarded QA. A local equivalent of the
standard HTML build is:

```sh
python -m sphinx -b html -E -a -n -W --keep-going docs/source docs/_build/rtd-local-html
```

After approving the branch for publication, a maintainer can connect the
Read the Docs Community GitHub App to the approved repository, import the
project, and point `latest` at the development branch containing the root
configuration. Review the first build against its Git commit and verify
navigation, API links, downloads and search. Once the public URL is verified,
update the root README and confirm that a subsequent approved push builds
automatically. Reserve `stable` for a release with matching source, docs and
distribution. See the [configuration reference](https://docs.readthedocs.com/platform/stable/config-file/v2.html),
[project tutorial](https://docs.readthedocs.com/platform/stable/tutorial/) and
[version guide](https://docs.readthedocs.com/platform/stable/versions.html).
