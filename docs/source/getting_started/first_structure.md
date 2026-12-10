# First polymer structure

Build a polyethylene cell without an external engine. The example takes `*CC*`, caps both ends with `*C`, builds a chain with DP 6 and assigns GAFF2 parameters and Gasteiger charges. It packs four copies at an initial density of 0.035 g/cm³. The low packing density leaves room for molecular placement and reserves box length for the short MD example. Seed 2026 controls the Python and NumPy random streams used by the script. The chosen chain has no stereocenter. The example explicitly loads RDKit's stereochemistry submodule for earlier RadonPy's internal linker checks. The current development version (after 1.0b2.post1) explicitly imports the required submodule.

- {download}`Python script <../../examples/getting_started/first_structure.py>`
- {download}`Jupyter Notebook <../../examples/getting_started/first_structure.ipynb>`

Install the [structure environment](../installation.md). Put both downloads in a fresh directory. Run the command from that directory, or open the notebook with the RadonPy kernel started there and run the cell. If Psi4 is installed in the same environment, its initialization can add a `timer.dat` file in the current directory. The example does not need Psi4.

```bash
python first_structure.py --output-dir runs
```

```{literalinclude} ../../examples/getting_started/first_structure.py
:language: python
```

The script prints the path of a new `polyethylene.json` file and reloads it. It checks the capped chains and their atom counts, force-field parameters, finite coordinates and box dimensions. The resulting density describes an initial configuration. Use [the short MD example](first_md_lammps.md) or read [simulation cell preparation](../user_guide/simulation_cells.md) before designing a study.

The script and notebook were tested on WSL2 Ubuntu 26.04.1 with Python 3.14.7 and RDKit 2026.09.3, with both MD executables set to unavailable paths.
