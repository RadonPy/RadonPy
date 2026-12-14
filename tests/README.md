# Running Regression and Integration Tests

Activate the RadonPy test environment on Linux or WSL and run the following commands from the root of the working tree. Specify the LAMMPS and GROMACS executables using `LAMMPS_EXEC` and `GROMACS_EXEC`, respectively. If these variables are not set, `lmp` and `gmx` on the PATH are used.

```bash
export MPLBACKEND=Agg OMP_NUM_THREADS=1
python -m compileall -q radonpy tests
python -m pytest tests --collect-only -q --strict-markers
python -m pytest tests --strict-markers -m 'not engines and not qm and not gpu and not workflow and not slow and not packaging'
python -m pytest tests --strict-markers -m 'not engines and not qm and not gpu and not workflow and slow and not packaging'
python -m pytest tests --strict-markers --require-engines -m 'engines and not qm and not gpu and not workflow and not slow'
python -m pytest tests --strict-markers --require-engines -m 'engines and not qm and not gpu and not workflow and slow'
python -m pytest tests --strict-markers --require-engines --require-gpu -m 'gpu and not workflow'
python -m pytest tests --strict-markers -m packaging
python tests/run_regression_mutations.py test-results/local-mutations
```

- `--require-engines` causes tests to fail if the required simulation engines cannot be found. `--require-gpu` causes tests to fail if an NVIDIA device or the required capabilities of the selected engine are unavailable. Without these options, the affected tests are skipped.
- If a separate KOKKOS OpenMP CPU build of LAMMPS is available, specify it using `LAMMPS_KOKKOS_OMP_EXEC`. A double-precision build of GROMACS can be specified using `GROMACS_DOUBLE_EXEC`.
- On WSL systems where launching LAMMPS directly hangs, create an executable wrapper at a path containing no spaces, using `exec timeout -k 5 120 mpirun -np 1 /usr/local/bin/lmp "$@"`, and set `LAMMPS_EXEC` to the wrapper path. With this configuration, the tests do not launch an additional external MPI process. Start the wrapper with `#!/usr/bin/env bash` and grant it execute permission.
- Packaging tests build wheels and source distributions (sdists) from a temporary copy in an isolated build environment. Network access may be required to obtain build dependencies.
- Known XFAIL cases for the solubility parameter can be examined separately using `python -m pytest tests/test_sp_analysis.py --runxfail -k 'rejects_invalid_physical or legacy_positional or fractional_count'`. For normal regression testing, omit `--runxfail` so that known limitations are recorded as XFAIL.

## Unified Test Runner (Phase 4.1)

The maximum test level is cumulative. L1/L2 cover regression tests that do not invoke actual simulation engines, L3 covers unit and integration tests using simulation engines, L4 covers tutorial workflows that run actual simulations and pass artifacts between stages, and L5 covers release verification using the original AutoMD scripts. Packaging, mutation testing, and documentation checks have separate execution paths.

```bash
python tests/run_tests.py
python tests/run_tests.py --max-level 2 --skip-slow
python tests/run_tests.py --max-level 2 --include-slow
python tests/run_tests.py --max-level 3 --skip-slow
python tests/run_tests.py --max-level 4 --skip-slow
python tests/run_tests.py --max-level 5 --skip-levels 4 5 --skip-slow
python tests/run_tests.py --max-level 4 --include-slow
python tests/run_tests.py --max-level 3 --include-slow --include-gpu
python tests/run_tests.py --max-level 4 --skip-slow --plan
```

`--plan` displays the test selection expressions and the commands to be executed. L3/L4 use `--require-engines` and `--require-qm` for the applicable dependencies, and `--require-gpu` when GPU tests are selected. Selected L4 tests still use actual simulation engines even if L3 is excluded. Each execution creates a new directory containing `selection_summary.json`, pytest logs, and JUnit XML files. The `SELECTED_TESTS_PASS` status applies only to the selected set of tests.

Individual engine test suites and independent verification gates can be run directly using the following markers and commands.

```bash
python -m pytest -c tests/pytest.ini tests --strict-markers --require-engines -m 'engines and not qm and not gpu and not workflow and slow'
python -m pytest -c tests/pytest.ini tests --strict-markers --require-qm -m 'qm and not workflow and not gpu'
python -m pytest -c tests/pytest.ini tests --strict-markers --require-engines --require-qm -m 'workflow and not gpu'
python -m pytest -c tests/pytest.ini tests --strict-markers -m packaging
python tests/run_regression_mutations.py test-results/local-mutations
python tools/docs/check_docs.py --out-dir docs/_build/qa --clean
```

## L5 AutoMD Release Verification

The example polyethylene (PE) profile can be used to inspect the execution order of the seven original AutoMD scripts, their environment variables, and the required artifacts. The operator must prepare and approve the execution profile after reviewing the materials covered by previous releases, computational resources, and timeouts. The paths to approved configuration files shown below are placeholders.

```bash
python tests/run_automd_release.py --config tests/release_profiles/pe_lammps.json \
  --output-dir test-results/release-plan-unique-id --plan
python tests/run_automd_release.py --config /path/to/approved-release-profile.json \
  --output-dir test-results/release-unique-id --execute
python tests/run_tests.py --max-level 5 --include-slow --execute-release \
  --release-config /path/to/approved-release-profile.json \
  --output-dir test-results/release-check-unique-id
```

Executing the dedicated release runner requires `--execute`, an approved configuration, and a new output directory. When using the unified runner, specify `--execute-release`, `--release-config`, and `--output-dir`. The SP script uses a fixed number of 16 MPI ranks. For GROMACS profiles, the TC and EF stages are marked as `NOT_APPLICABLE_BACKEND`. Plan-only runs, synthetic tests, and runs that do not select L5 are recorded as `RELEASE_AUTOMD_NOT_PASSED`.

## Timeouts and Reproducing Known Issues

`--timeout-l2`, `--timeout-l3`, and `--timeout-l4` accept positive integer values in seconds. The default timeout is 1800 seconds for each level. With `--include-slow`, the defaults for L3 and L4 increase to 7200 and 14400 seconds, respectively. Explicitly specified values take precedence. L5 uses the stage-specific timeouts defined in the profile. The planning and execution JSON files record the effective values, elapsed execution times, exit codes, and reasons for tests not being run.

```bash
python tests/run_tests.py --max-level 4 --include-slow --timeout-l3 10800 --timeout-l4 28800 --plan
python tests/repro_known_issues.py
python tests/run_regression_mutations.py test-results/local-no-psi4-mutations --without-psi4
```

The explicit reproduction command reports the reproduction status of `KI-DYNAMICS-NONE`. Normal tests verify both explicitly specified time steps and time steps inherited from the parent MD object. `KI-AMBER-TERMINAL-CHARGE` is marked as a strict XFAIL for a specific loader argument error; a successful test after the issue is fixed is reported as XPASS.

## Required L5 Evidence and Resuming a Run

The `artifacts` and `quantities` entries in a profile specify additional checks. The built-in required artifacts, analysis quantities, and engine names are listed by `--plan`. The default LAMMPS executable is `lmp_mpi`, consistent with RadonPy itself. `LAMMPS_EXEC` and `GROMACS_EXEC` are resolved against the PATH, and the absolute paths verified during preflight checks are passed to the original scripts. MPI uses `mpirun` on the PATH; an `MPI_EXEC` value that resolves to a different executable is rejected.

Immediately after stage 1 passes, the files required to resume the run are copied independently to `checkpoints/after_stage_1/<DBID>` and finalized after verification. `--resume-from <parent-run>` restores a copy into a separate, new output directory, requiring the same profile, original scripts, source code, engine fingerprints, and DBID/UUID. Stage 2 distinguishes between `NOT_REQUIRED`, `REANALYSIS_ONLY`, and `ADDITIONAL_MD`, as appropriate. Parent runs created using the older format do not contain the snapshot required for resuming a run, so a different parent run is required.

For manually executed calculations, `--verify-manual` uses schema 2. At the top level, specify `source`, `scripts`, `profile`, `versions`, `dbid`, `synthetic: false`, and an ordered list of `stages`. For each execution, record `command`, `engine_identity`, `resources`, `started`, `finished`, `exit_code`, `status`, `snapshot`, `stdout`, `stderr`, `log_sha256`, `artifact_sha256`, and the `lineage` linking to the preceding execution. Log and snapshot paths must be relative to the evidence JSON file. Preserve file timestamps so that the timing of regenerated analysis output can be verified. This verification compares the operator's records with the actual artifacts; it does not authenticate the person who created those records.

On Linux/WSL, dedicated process groups are terminated in the event of a timeout or interruption. When L5 is interrupted through the unified runner, the runner sends SIGTERM to L5 and waits for its independent stage process groups to terminate and for intermediate results to be saved. This mechanism cannot guarantee termination if the runner itself receives SIGKILL or if MPI moves child processes into a separate session. On Windows, process-tree termination is limited to the target PID. Jobs submitted to an HPC scheduler must be managed by the operator.
