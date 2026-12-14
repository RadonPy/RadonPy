"""Resolve and probe the exact executables used by original AutoMD stages."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys


class EnvironmentError(ValueError):
    def __init__(self, reason, probes):
        super().__init__(reason)
        self.probes = probes


def environment_plan(profile):
    names = {"LAMMPS_EXEC": "lmp_mpi", "MPI": "mpirun"}
    if profile["backend"] == "gromacs":
        names["GROMACS_EXEC"] = "gmx"
    return {key: {"requested": os.environ.get(key, default) if key != "MPI" else default,
                  "resolve_at_execution": True} for key, default in names.items()}


def require_environment(profile, env, *, probe=subprocess.run):
    """Normalize PATH (stage cwd changes) and resolve engines into the shared env."""
    path = env.get("PATH", os.defpath)
    if any(not Path(item).is_absolute() for item in path.split(os.pathsep)):
        raise EnvironmentError("PATH entries must be absolute for isolated stage directories", [])
    env["PATH"] = path
    probes = []
    identity = {}

    def lookup(name):
        found = shutil.which(name, path=path)
        if not found:
            raise EnvironmentError(f"Missing executable: {name}", probes)
        # Keep the invoked absolute path. A symlink may select a program mode.
        return str(Path(found).absolute())

    def check(name, argv, resolved=None):
        info = {"name": name, "command": argv, "timeout": 20}
        probes.append(info)
        try:
            result = probe(argv, env=env, capture_output=True, text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            info.update(error=str(exc), exit_code=124 if isinstance(exc, subprocess.TimeoutExpired) else 2,
                        stdout=str(getattr(exc, "stdout", "") or ""), stderr=str(getattr(exc, "stderr", "") or ""))
            raise EnvironmentError(f"{name} probe failed: {exc}", probes) from exc
        info.update(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
        banner = (result.stdout+result.stderr).strip()
        if result.returncode or not banner:
            raise EnvironmentError(f"{name} probe did not succeed", probes)
        if resolved:
            try:
                with Path(resolved).open("rb") as stream:
                    wrapper = stream.read(2) == b"#!"
                    stream.seek(0)
                    executable_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError as exc:
                raise EnvironmentError(f"Cannot fingerprint {name}: {exc}", probes) from exc
            identity[name] = {"path": resolved, "realpath": str(Path(resolved).resolve()),
                              "banner": banner, "wrapper": wrapper,
                              "sha256": executable_hash,
                              "underlying_binary": None if wrapper else str(Path(resolved).resolve())}
        else:
            identity[name] = banner
        return banner

    lmp = env["LAMMPS_EXEC"] = lookup(env.get("LAMMPS_EXEC", "lmp_mpi"))
    mpi = lookup("mpirun")  # const.mpi_cmd invokes this name on PATH.
    if env.get("MPI_EXEC") and Path(lookup(env["MPI_EXEC"])).resolve() != Path(mpi).resolve():
        raise EnvironmentError("MPI_EXEC differs from the mpirun used by RadonPy", probes)
    gmx = None
    if profile["backend"] == "gromacs":
        gmx = env["GROMACS_EXEC"] = lookup(env.get("GROMACS_EXEC", "gmx"))
    check("python", [sys.executable, "--version"], sys.executable)
    check("rdkit", [sys.executable, "-c", "import rdkit; print(rdkit.__version__)"])
    check("psi4", [sys.executable, "-c", "import psi4; print(psi4.__version__)"])
    check("mpi", [mpi, "--version"], mpi)
    resources = profile["resources"]
    banner = check("lammps", [mpi, "-n", "1", lmp, "-h"], lmp)
    if "LAMMPS" not in banner and "Large-scale Atomic/Molecular" not in banner:
        raise EnvironmentError("LAMMPS probe did not identify LAMMPS", probes)
    gmx_banner = check("gromacs", [gmx, "--version"], gmx) if gmx else ""
    if gmx and ("GROMACS" not in gmx_banner or resources["RadonPy_MPI"] > 1 and "thread_mpi" in gmx_banner):
        raise EnvironmentError("GROMACS identity or external MPI capability is incompatible", probes)
    if max(resources["RadonPy_GPU"], resources["RadonPy_Conf_MM_GPU"]):
        gpu = check("gpu", [lookup("nvidia-smi"), "-L"])
        device_count = sum(line.startswith("GPU ") for line in gpu.splitlines())
        if (device_count < max(resources["RadonPy_GPU"], resources["RadonPy_Conf_MM_GPU"])
                or "CUDA" not in banner or gmx and resources["RadonPy_GPU"] and "CUDA" not in gmx_banner):
            raise EnvironmentError("Requested CUDA devices or engine support unavailable", probes)
    return {"identity": identity, "probes": probes,
            "environment": {key: env[key] for key in ("PATH", "LAMMPS_EXEC", "GROMACS_EXEC", "MPI_EXEC") if key in env},
            "resources": resources}


def verify_engine_identity(profile, versions):
    identity = versions.get("identity", {})
    keys = {"python", "rdkit", "psi4", "mpi", "lammps"}
    if profile["backend"] == "gromacs":
        keys.add("gromacs")
    if max(profile["resources"]["RadonPy_GPU"], profile["resources"]["RadonPy_Conf_MM_GPU"]):
        keys.add("gpu")
    if not keys <= identity.keys() or versions.get("resources") != profile["resources"]:
        raise ValueError("Missing engine identity or mismatched resources")
    for name in keys:
        value = identity[name]
        if name in ("rdkit", "psi4", "gpu"):
            valid = isinstance(value, str) and bool(value.strip())
        else:
            digest = value.get("sha256", "") if isinstance(value, dict) else ""
            valid = (isinstance(value, dict) and Path(value.get("path", "")).is_absolute() and bool(value.get("banner"))
                     and isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest))
        if not valid:
            raise ValueError(f"Invalid engine identity: {name}")
    return identity
