# 回帰・統合テストの実行方法

WSL の `rnpy314` を有効にし、作業ツリーのルートから実行します。LAMMPS、GROMACS の実行ファイルは `LAMMPS_EXEC` と `GROMACS_EXEC` で指定します。指定がなければ PATH 上の `lmp` と `gmx` を使用します。

```bash
export MPLBACKEND=Agg OMP_NUM_THREADS=1
python -m compileall -q radonpy tests
python -m pytest tests --collect-only -q --strict-markers
python -m pytest tests --strict-markers -m 'not engines and not slow and not packaging'
python -m pytest tests --strict-markers -m 'not engines and slow and not packaging'
python -m pytest tests --strict-markers --require-engines -m 'engines and not gpu and not slow'
python -m pytest tests --strict-markers --require-engines -m 'engines and not gpu and slow'
python -m pytest tests --strict-markers --require-engines --require-gpu -m 'gpu'
python -m pytest tests --strict-markers -m packaging
python tests/run_regression_mutations.py test-results/local-mutations
```

- `--require-engines` はエンジンが見つからない場合をエラーにします。`--require-gpu` は NVIDIA デバイスや、選択したエンジンに必要な機能が見つからない場合をエラーにします。オプションを外すと該当ケースをスキップします。
- KOKKOS の OpenMP CPU 用ビルドを別に用意している場合は `LAMMPS_KOKKOS_OMP_EXEC`、GROMACS の倍精度版は `GROMACS_DOUBLE_EXEC` で指定できます。
- LAMMPS の直接起動がハングする WSL 環境では、空白を含まないパスに `exec timeout -k 5 120 mpirun -np 1 /usr/local/bin/lmp "$@"` を用いた実行可能なラッパーを置き、`LAMMPS_EXEC` に指定できます。この構成ではテストから外部 MPI を二重に起動しません。今回使用したタイムアウト付き手順は `test-results/remaining/run.sh` に記録しています。
- 配布テストは一時コピーで wheel / sdist を作り、隔離ビルド環境で実行します。ビルド依存の取得にネットワークを使う場合があります。
- R05 の再現は `python -m pytest tests/test_sp_analysis.py --runxfail -k 'rejects_invalid_physical or legacy_positional or fractional_count'` で個別に確認できます。現行仕様の診断は `TEST_REPORT.md` と `test-results/remaining/case_matrix.csv` に記載しています。
