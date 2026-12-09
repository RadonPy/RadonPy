"""Configure documentation from the source tree without importing RadonPy."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_release():
    path = ROOT / "radonpy" / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise RuntimeError(f"Cannot read the package version from {path}")


project = "RadonPy"
author = "RadonPy developers"
copyright = "2026, The RadonPy developers"
release = version = read_release()
language = "en"
root_doc = "index"

extensions = [
    "myst_parser",
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_preprocess_types = True

# Render external types and informal type labels without an online inventory.
napoleon_type_aliases = {
    name: f":literal:`{name}`"
    for name in (
        "NTChemw", "NWChemw", "array_like", "callable", "cvff", "fourier",
        "harmonic", "iterable", "iterator", "lj", "mdtraj.Trajectory",
        "numpy.generic", "numpy.ndarray", "pandas.DataFrame", "pandas.Series",
        "path-like", "rdkit.Chem.Atom", "rdkit.Chem.Bond", "rdkit.Chem.BondType",
        "rdkit.Chem.Mol", "sequence", "subprocess.CompletedProcess", "umbrella",
        "False", "list[str]", "amber", "dreiding", "dreiding_ut", "gaff", "gaff2",
        "gaff2_mod", "glycam", "tip3p", "tip4p", "tip5p",
    )
}
napoleon_type_aliases.update({
    label: f":py:class:`{label} <{target}>`"
    for label, target in {
        "Dynamics": "radonpy.sim.md.Dynamics",
        "MD": "radonpy.sim.md.MD",
        "Minimize": "radonpy.sim.md.Minimize",
        "Psi4w": "radonpy.sim.psi4_wrapper.Psi4w",
        "gromacs.Analyze": "radonpy.sim.gromacs.Analyze",
        "gromacs.Gromacs": "radonpy.sim.gromacs.Gromacs",
        "lammps.Analyze": "radonpy.sim.lammps.Analyze",
        "lammps.LAMMPS": "radonpy.sim.lammps.LAMMPS",
    }.items()
})

html_theme = "sphinx_rtd_theme"
html_title = f"RadonPy {release} documentation"
autoapi_dirs = [str(ROOT / "radonpy")]
autoapi_file_patterns = ["*.py"]
autoapi_root = "autoapi"
autoapi_add_toctree_entry = True
autoapi_keep_files = True
autoapi_python_class_content = "class"
autoapi_member_order = "bysource"
autoapi_own_page_level = "module"
autoapi_options = ["members", "show-inheritance", "show-module-summary"]
nitpicky = True


def mark_experimental(app, what, name, obj, options, lines):
    if what in {"module", "package"} and (name == "radonpy.dev" or name.startswith("radonpy.dev.")):
        lines.extend(["", ".. warning::", "", "   This module is experimental and may change.", ""])


def setup(app):
    from autoapi._mapper import Mapper

    # AutoAPI 3.9.0 leaves a hidden placeholder for the duplicate local
    # `leap` import in glycam. The defining module is already documented.
    create_class = Mapper.create_class

    def create_with_resolved_alias(mapper, data, options=None):
        if (data.get("type") == "placeholder" and data.get("hide")
                and data.get("full_name") == "radonpy.ff.glycam.leap"
                and data.get("original_path") == "radonpy.ff.leap"):
            return iter(())
        return create_class(mapper, data, options=options)

    def restore_mapper(*args):
        if Mapper.create_class is create_with_resolved_alias:
            Mapper.create_class = create_class

    def prepare_mapper(_app):
        Mapper.create_class = create_with_resolved_alias

    app.connect("builder-inited", prepare_mapper, priority=400)
    app.connect("builder-inited", restore_mapper, priority=600)
    app.connect("build-finished", restore_mapper)
    app.connect("autodoc-process-docstring", mark_experimental)
