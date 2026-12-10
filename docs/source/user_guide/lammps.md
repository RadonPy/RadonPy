# LAMMPS

LAMMPS is the standard backend. The version policy starts at 3 Mar 2020. For new research environments, build the recommended 30 Sep 2026 release from source to control the enabled packages and compiler, MPI and accelerators.

## CPU build

From the official release source directory, a CPU/MPI starting configuration is:

```bash
cmake -S cmake -B build-radonpy -D BUILD_MPI=on \
  -D PKG_MOLECULE=on -D PKG_EXTRA-MOLECULE=on -D PKG_KSPACE=on \
  -D PKG_RIGID=on -D PKG_OPENMP=on -D PKG_TALLY=on
cmake --build build-radonpy --parallel
./build-radonpy/lmp -h
```

Inspect the actual binary for enabled styles. MOLECULE covers harmonic bonds and related molecular styles, EXTRA-MOLECULE supplies Fourier dihedrals, KSPACE supplies PPPM, and RIGID supplies SHAKE. TALLY is needed for the LAMMPS solubility-parameter workflow. Other force fields and presets may require more packages. This is a reference CMake configuration. The smoke test uses an existing build, reported separately. Build options and commands are documented in the [LAMMPS CMake guide](https://docs.lammps.org/Build_cmake.html) and [package and style list](https://docs.lammps.org/Packages_details.html).

## Select and verify a binary

Set `LAMMPS_EXEC` before importing RadonPy. Its default is `lmp_mpi`. You can also pass `solver_path`. Run the selected binary with `-h` to check the version, MPI and packages, then follow the [first LAMMPS run](../getting_started/first_md_lammps.md). Choose a single-rank executable first. `omp` requests threads, `mpi` requests ranks (`0` bypasses the MPI launcher for a normal CPU run), and `gpu` requests GPUs. The default `const.mpi_cmd` template is `mpirun -n %i`. Use a launcher compatible with the library used for the build. Paths passed through the wrapper should avoid shell-sensitive characters and spaces.

GPU and KOKKOS are separate LAMMPS packages. Build and validate CPU first, then select GPU hardware and an appropriate package. `RadonPy_LAMMPS_KOKKOS` accepts `auto`, `on` and `off`. With no explicit setting, the wrapper can fall back to GPU-capable KOKKOS when a GPU is requested and the GPU package is unavailable. With `auto` and GPUs requested, the wrapper can select KOKKOS when it is available. Check actual CUDA and threading support for the selected binary. Leave package checks enabled when using a new configuration. [LAMMPS accelerator build options](https://docs.lammps.org/Build_extras.html)
