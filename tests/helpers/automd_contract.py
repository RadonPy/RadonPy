"""Minimum evidence produced by the original AutoMD scripts."""
import csv
import hashlib
import json
import math
import re
from pathlib import PurePosixPath

STAGES = ("0_qm", "1_eq", "2_rst_eq", "3_tc", "4_tg", "5_sp", "6_ef_dp")
GROMACS_EXCLUSIONS = {"3_tc", "6_ef_dp"}
EQ_ANALYSIS = ("analyze/eq_prop_data.csv", "analyze/eq_conv_data.csv")
RESULTS = "analyze/results.csv"
INPUT = "analyze/input_data.csv"
TC_COMPONENTS = tuple(f"TC_{name}" for name in ("ke", "pe", "pair", "bond", "angle", "dihed", "improper", "kspace", "fix"))
SP_COMPONENTS = ("sp_ced", "sp_total", "sp_vdw", "sp_ele", "sp_ele_short", "sp_ele_long")
SP_FRAME_COLUMNS = ("E_vdwl", "E_coul", "E_long", "Volume")
TOKEN = re.compile(r"[A-Za-z0-9_-]+")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"Invalid relative artifact path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid relative artifact path: {value!r}")
    return path


def safe_path(root, name):
    path = root/relative(name)
    parents = [root/part for part in path.relative_to(root).parents]
    if not path.resolve().is_relative_to(root.resolve()) or any(p.is_symlink() for p in [path, *parents]):
        raise ValueError(f"Artifact resolves outside run or is a symlink: {name}")
    return path


def signatures(root, patterns):
    saved = {}
    for pattern in patterns:
        for path in sorted(root.glob(str(relative(pattern)))):
            name = path.relative_to(root).as_posix()
            safe_path(root, name)
            if path.is_file() and path.stat().st_size:
                saved[name] = file_fingerprint(path)
    return saved


def file_fingerprint(path):
    stat = path.stat()
    return {"sha256": sha256(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def content(record):
    return record["sha256"], record["bytes"]


def same_content(left, right):
    return left.keys() == right.keys() and all(content(left[k]) == content(right[k]) for k in left)


def select(saved, pattern):
    depth = len(relative(pattern).parts)
    return {name: meta for name, meta in saved.items()
            if ("**" in pattern or len(PurePosixPath(name).parts) == depth)
            and PurePosixPath(name).match(pattern)}


def require(saved, patterns, before=None):
    result = {}
    for pattern in patterns:
        matched = select(saved, pattern)
        if not matched:
            raise ValueError(f"Missing nonempty artifact: {pattern}")
        if before is not None and not any(k not in before or content(meta) != content(before[k])
                                         for k, meta in matched.items()):
            raise ValueError(f"No fresh content for artifact: {pattern}")
        result.update(matched)
    return result


def csv_result(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or len(rows) != 1 or None in rows[0]:
        raise ValueError(f"Expected one unambiguous data row in {path.name}")
    return rows[0]


def flag(row, key):
    value = (row or {}).get(key)
    if not isinstance(value, str) or value.lower() not in ("true", "false"):
        raise ValueError(f"Missing or invalid Boolean {key}")
    return value.lower() == "true"


def finite(row, keys):
    for key in keys:
        try:
            valid = math.isfinite(float(row[key]))
        except (KeyError, ValueError, TypeError):
            valid = False
        if not valid:
            raise ValueError(f"Missing or non-finite quantity: {key}")


def qm_ids(env):
    return env["RadonPy_Monomer_ID"].split(","), [env[key] for key in ("RadonPy_TER_ID", "RadonPy_TER_ID2") if key in env]


def qm_templates(env):
    monomers, termini = qm_ids(env)
    return [f"monomer_{name}" for name in monomers] + [f"ter_{name}" for name in termini]


def template_files(env):
    return [f"analyze/{name}{ext}" for name in qm_templates(env) for ext in ((".json", ".pickle", "_data.csv")
            if name.startswith("monomer_") else (".json", ".pickle"))]


def field_settings(env):
    ghz = round(float(env.get("RadonPy_EFDP_Freq", "1e10"))/1e9, 2)
    axes = env.get("RadonPy_EFDP_EField_Axis", "z").split(",")
    if not math.isfinite(ghz) or ghz <= 0 or len(set(axes)) != len(axes) or any(axis not in "xyz" or len(axis) != 1 for axis in axes):
        raise ValueError("Frequency must be finite and positive; axes must be unique x, y or z")
    return ghz, axes


def ef_quantities(env):
    ghz, axes = field_settings(env)
    return [f"ef_dp_{key}_{int(ghz)}GHz_{axis}" for axis in axes for key in
            ("efield", "dynamic_dielectric_constant", "dielectric_loss", "loss_tangent")]


def equilibrium_files(index, backend):
    prefix = f"eq{index}"
    common = [f"analyze/{prefix}_last.json", f"{prefix}_last.data", f"{prefix}.xtc"]
    if backend == "gromacs":
        return [*common, f"{prefix}.log.gmx.json", f"{prefix}.data.json"]
    return [*common, f"{prefix}.log", f"{prefix}.dump", f"{prefix}.data"]


def minimum_contract(profile, checkpoint_index="N"):
    env, backend = profile["environment"], profile["backend"]
    gx = backend == "gromacs"
    eq = equilibrium_files(checkpoint_index, backend)
    qm_artifacts = template_files(env)
    monomers, termini = qm_ids(env)
    qm_artifacts += [f"monomer{i}_psi4.log" for i in range(1, len(monomers)+1)]
    qm_artifacts += [f"monomer{i}_psi4_polar_*.log" for i in range(1, len(monomers)+1)]
    if env.get("RadonPy_Charge", "RESP") == "RESP":
        qm_artifacts += [f"monomer{i}_psi4_resp.log" for i in range(1, len(monomers)+1)]
        qm_artifacts += [f"ter{i}_psi4_resp.log" for i in range(1, len(termini)+1)]
    qm_keys = ["qm_total_energy", "qm_polarizability", "mol_weight", "vdw_volume"]
    if env.get("RadonPy_Do_TDDFT", "False") == "True":
        qm_keys += [f"qm_polarizability_sos_{wave}" for wave in (486, 589, 656)]
        qm_artifacts += [f"monomer{i}_psi4_tddft.log" for i in range(1, len(monomers)+1)]
    contracts = {
        "0_qm": (qm_artifacts, qm_keys),
        "1_eq": ([INPUT, RESULTS, "eq1.pdb", *EQ_ANALYSIS, *eq], ["density"]),
        "2_rst_eq": ([RESULTS, *EQ_ANALYSIS], ["density"]),
        "3_tc": (["nemd_TC-MP_x.in", "nemd_TC-MP_x.log", "slabtemp_x.profile", "heatflux_left_x.profile",
                  "heatflux_right_x.profile", "analyze/tc_prop_data.csv", "analyze/tc_conv_data.csv"],
                 ["thermal_conductivity", *TC_COMPONENTS]),
        "4_tg": (["md_tg/tg.log"+(".gmx.json" if gx else ""), "analyze/tg.png"], ["tg"]),
        "5_sp": ([f"sp_calc/sp_rerun_{checkpoint_index}.log"+(".gmx.json" if gx else "")], list(SP_COMPONENTS)),
    }
    if gx:
        for stage in GROMACS_EXCLUSIONS:
            contracts[stage] = ([], [])
    else:
        ghz, axes = field_settings(env)
        ef = [f"ef_{axis}_tuning{ext}" for axis in axes for ext in (".log", "_last.data")]
        ef += [f"ef_{ghz}GHz_*EF_{axis}{ext}" for axis in axes for ext in (".log", "_last.data")]
        contracts["6_ef_dp"] = (ef, ef_quantities(env))
    return contracts


def effective_contract(profile, stage, index="N"):
    artifacts, quantities = minimum_contract(profile, index)[stage]
    return (list(dict.fromkeys([*artifacts, *profile.get("artifacts", {}).get(stage, [])])),
            list(dict.fromkeys([*quantities, *profile.get("quantities", {}).get(stage, [])])))


def native_log(path, *, required_columns=(), minimum_frames=1):
    """Require nonempty, finite thermo blocks and valid completion evidence."""
    required = {"Step", *required_columns}

    # GROMACS
    if path.name.endswith(".gmx.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(payload, dict):
            raise ValueError(f"Invalid GROMACS payload: {path.name}")

        if not path.name.startswith("sp_rerun_") and (
            payload.get("schema") != 1
            or payload.get("engine") != "gromacs"
        ):
            raise ValueError(
                f"Missing native GROMACS identity in {path.name}"
            )

        frames = payload.get("frames")

        if not isinstance(frames, list) or len(frames) < minimum_frames:
            raise ValueError(
                f"No complete GROMACS frames in {path.name}"
            )

        for i, frame in enumerate(frames):
            if not isinstance(frame, dict) or not required <= frame.keys():
                raise ValueError(
                    f"Missing GROMACS columns in {path.name}, frame {i}"
                )

            steps = frame["Step"]

            if not isinstance(steps, list) or not steps:
                raise ValueError(
                    f"Empty GROMACS frame {i} in {path.name}"
                )

            for key, values in frame.items():
                if not isinstance(values, list) or len(values) != len(steps):
                    raise ValueError(
                        f"Invalid column length: "
                        f"{path.name}, frame {i}, {key}"
                    )

                try:
                    valid = all(
                        type(v) in (int, float) and math.isfinite(v)
                        for v in values
                    )
                except (TypeError, ValueError, OverflowError):
                    valid = False

                if not valid:
                    raise ValueError(
                        f"Non-finite or non-numeric value: "
                        f"{path.name}, frame {i}, {key}"
                    )

        return frames

    # LAMMPS
    columns = None
    rows = 0
    complete = 0
    last_line = ""

    with path.open(encoding="utf-8", errors="replace") as stream:
        for lineno, line in enumerate(stream, 1):
            text = line.strip()

            if not text:
                continue

            last_line = text

            if text.startswith(("ERROR:", "ERROR ")):
                raise ValueError(
                    f"LAMMPS error in {path.name}:{lineno}"
                )

            fields = text.split()

            # Start of a thermo block
            if fields[0] == "Step":
                if columns is not None or len(set(fields)) != len(fields):
                    raise ValueError(
                        f"Invalid thermo header in {path.name}:{lineno}"
                    )

                columns = fields
                rows = 0

            # End of a thermo block
            elif text.startswith("Loop time of "):
                if columns is None or rows == 0:
                    raise ValueError(
                        f"Empty or unmatched thermo block "
                        f"in {path.name}:{lineno}"
                    )

                if required <= set(columns):
                    complete += 1

                columns = None

            # Thermo data
            elif columns is not None:
                if (
                    text.startswith("WARNING:")
                    or text == "No /omp style for force computation currently active"
                ):
                    continue

                try:
                    values = [float(v) for v in fields]
                except (ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"Malformed thermo row in {path.name}:{lineno}"
                    ) from exc

                if (
                    len(values) != len(columns)
                    or not all(map(math.isfinite, values))
                ):
                    raise ValueError(
                        f"Invalid thermo row in {path.name}:{lineno}"
                    )

                rows += 1

    if columns is not None or complete < minimum_frames:
        raise ValueError(
            f"No complete LAMMPS run in {path.name}"
        )

    if not (
        last_line.startswith("Total wall time:")
        or last_line == "quit"
    ):
        raise ValueError(
            f"Missing LAMMPS completion marker in {path.name}"
        )

    return None


def molecules(path, charges=False):
    from radonpy.core.utils import JSONToMol_dict
    from rdkit.Chem import rdMolInterchange  # Load the RDKit JSON extension explicitly.

    def invalid_number(value):
        raise ValueError(f"Non-finite number {value} in {path.name}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_number)
        mol = JSONToMol_dict(data)
    except (RuntimeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid molecule JSON: {path.name}") from exc
    if mol is None or not mol.GetNumAtoms() or not mol.GetNumConformers():
        raise ValueError(f"Invalid molecule: {path.name}")
    if not all(math.isfinite(coord) for pos in mol.GetConformer().GetPositions() for coord in pos):
        raise ValueError(f"Non-finite coordinates in {path.name}")
    if charges and any(not atom.HasProp("AtomicCharge") or not math.isfinite(atom.GetDoubleProp("AtomicCharge"))
                       for atom in mol.GetAtoms()):
        raise ValueError(f"Missing or invalid charge in {path.name}")
    return mol


def checkpoint(root, backend):
    indices = [int(m[1]) for p in root.glob("eq*_last.data")
               if (m := re.fullmatch(r"eq(\d+)_last\.data", p.name))]
    if not indices or max(indices) < 3:
        raise ValueError("Equilibration did not produce an eqN checkpoint")
    index = max(indices)
    paths = [*equilibrium_files(index, backend), "eq1.pdb", RESULTS]
    saved = require(signatures(root, paths), paths)
    prefix = f"eq{index}.log"
    native_log(root/(prefix+".gmx.json" if backend == "gromacs" else prefix),
               required_columns=("Temp", "Density"))
    mol = molecules(root/f"analyze/eq{index}_last.json")
    return index, saved, mol
