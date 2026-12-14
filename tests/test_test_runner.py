import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from tests import run_tests
from tests.helpers import process_control


@pytest.mark.parametrize("argv,levels,slow,gpu", [
    ([], [2], False, False),
    (["--max-level", "3"], [2, 3], False, False),
    (["--max-level", "4", "--include-slow", "--include-gpu"], [2, 3, 4], True, True),
    (["--max-level", "5", "--skip-levels", "4", "5", "--skip-levels", "3"], [2], False, False),
    (["--max-level", "5", "--skip-levels", "3", "5"], [2, 4], False, False),
])
def test_selection(argv, levels, slow, gpu):
    options = run_tests.parser().parse_args(argv)
    selected, _, expressions = run_tests.make_selection(options)
    assert selected == levels
    assert all("not packaging" in expr for expr in expressions.values())
    assert all(("not slow" in expr) != slow for expr in expressions.values())
    assert all(("not gpu" in expressions[level]) != gpu for level in levels if level > 2)


@pytest.mark.parametrize("argv", [
    ["--max-level", "6"], ["--skip-levels", "2"], ["--skip-slow", "--include-slow"],
    ["--max-level", "5"], ["--execute-release"], ["--max-level", "5", "--skip-levels", "5", "--execute-release"],
    ["--timeout-l2", "0"], ["--timeout-l3", "-5"], ["--timeout-l4", "bad"],
])
def test_invalid_options_do_not_launch(argv):
    with pytest.raises(SystemExit, match="2"):
        run_tests.main(argv, run=lambda *args, **kwargs: pytest.fail("unexpected launch"))


def test_plan_with_release_does_not_launch(tmp_path):
    out = tmp_path/"plan"
    assert run_tests.main(["--max-level", "5", "--plan", "--output-dir", str(out)],
                          run=lambda *args, **kwargs: pytest.fail("unexpected launch")) == 0
    data = json.loads((out/"selection_summary.json").read_text())
    assert data["results"]["L5"] == "NOT_RUN" and data["release"] == run_tests.RELEASE
    assert data["commands"]["L5"][-1] == "--plan"


@pytest.mark.parametrize("failure,expected", [("none", 0), ("pytest", 1), ("collection", 2),
                                             ("timeout", 124), ("empty", 5), ("dependency", 1)])
def test_pytest_outcomes_and_fresh_evidence(tmp_path, failure, expected):
    out = tmp_path/"new"

    def process(cmd, **kwargs):
        path = Path(next(arg for arg in cmd if arg.startswith("--junitxml=")).split("=", 1)[1])
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        rc = {"pytest": 1, "collection": 2, "dependency": 1}.get(failure, 0)
        tree = ElementTree.Element("testsuite")
        if failure not in ("empty", "collection"):
            test = ElementTree.SubElement(tree, "testcase")
            if failure == "pytest":
                ElementTree.SubElement(test, "failure")
            if failure == "dependency":
                ElementTree.SubElement(test, "error")
        ElementTree.ElementTree(tree).write(path)
        return subprocess.CompletedProcess(cmd, rc)

    assert run_tests.main(["--output-dir", str(out)], run=process) == expected
    data = json.loads((out/"selection_summary.json").read_text())
    assert data["release"] == run_tests.RELEASE and data["results"]["L5"] == "NOT_RUN"
    with pytest.raises(SystemExit, match="2"):
        run_tests.main(["--output-dir", str(out)], run=process)


def test_authorized_release_forwards_config_and_failure(tmp_path):
    config = json.loads((run_tests.ROOT/"tests/release_profiles/pe_lammps.json").read_text())
    config["profiles"][0]["approved"] = True
    path = tmp_path/"approved.json"
    path.write_text(json.dumps(config))
    out = tmp_path/"run"
    called = []

    def process(cmd, **kwargs):
        called.append(cmd)
        if cmd[-1] == "--execute":
            assert str(path) in cmd
            return subprocess.CompletedProcess(cmd, 7)
        xml = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--junitxml="))
        Path(xml).write_text("<testsuite><testcase/></testsuite>")
        return subprocess.CompletedProcess(cmd, 0)

    assert run_tests.main(["--max-level", "5", "--skip-levels", "3", "4",
                           "--release-config", str(path), "--output-dir", str(out), "--execute-release"],
                          run=process) == 7
    assert len(called) == 2 and called[-1][-1] == "--execute"


@pytest.mark.parametrize("options,expected", [
    ([], {"L2": 1800, "L3": 1800, "L4": 1800}),
    (["--include-slow"], {"L2": 1800, "L3": 7200, "L4": 14400}),
    (["--include-slow", "--timeout-l2", "100", "--timeout-l3", "10800",
      "--timeout-l4", "28800"], {"L2": 100, "L3": 10800, "L4": 28800}),
    (["--skip-levels", "3", "--timeout-l3", "600", "--timeout-l4", "222"],
     {"L2": 1800, "L4": 222}),
])
def test_timeouts_in_plan_and_child_launch(tmp_path, options, expected):
    planned = tmp_path/"plan"
    real = tmp_path/"run"
    args = ["--max-level", "4", *options]
    assert run_tests.main([*args, "--plan", "--output-dir", str(planned)],
                          run=lambda *a, **kw: pytest.fail("plan launched pytest")) == 0
    data = json.loads((planned/"selection_summary.json").read_text())
    assert data["timeouts"]["effective"] == expected
    calls = {}

    def local(cmd, **kw):
        xml = Path(next(a for a in cmd if a.startswith("--junitxml=")).split("=", 1)[1])
        calls[xml.stem] = kw["timeout"]
        xml.write_text("<testsuite><testcase/></testsuite>")
        return subprocess.CompletedProcess(cmd, 0)

    assert run_tests.main([*args, "--output-dir", str(real)], run=local) == 0
    assert calls == expected
    results = json.loads((real/"selection_summary.json").read_text())["results"]
    assert all(results[level]["elapsed"] >= 0 for level in calls)


@pytest.mark.parametrize("case,code,reason", [
    ("missing", 2, "MISSING"), ("invalid", 2, "INVALID"), ("xpass", 1, "VALID"),
])
def test_missing_or_corrupt_junit_and_strict_xpass(tmp_path, case, code, reason):
    out = tmp_path/"run"

    def local(cmd, **kw):
        xml = Path(next(a for a in cmd if a.startswith("--junitxml=")).split("=", 1)[1])
        if case != "missing":
            xml.write_text("broken xml" if case == "invalid" else
                           '<testsuite><testcase><failure message="[XPASS(strict)] fixed"/></testcase></testsuite>')
        return subprocess.CompletedProcess(cmd, 0)

    assert run_tests.main(["--output-dir", str(out)], run=local) == code
    verdict = json.loads((out/"selection_summary.json").read_text())["results"]["L2"]
    assert verdict["junit"] == reason
    if case == "xpass":
        assert verdict["xpassed"] == 1


def test_windows_cleanup_is_scoped_to_the_launched_pid(monkeypatch):
    calls = []
    monkeypatch.setattr(process_control, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(process_control.subprocess, "run", lambda argv, **kw: (
        calls.append(argv) or subprocess.CompletedProcess(argv, 0)))
    child = SimpleNamespace(pid=872, poll=lambda: None, wait=lambda timeout: calls.append(("wait", timeout)))
    process_control._terminate(child, 1, False)
    assert calls == [["taskkill", "/T", "/F", "/PID", "872"], ("wait", 5)]


DUMMY = """
import os, pathlib, signal, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
me = os.getpid()
start = pathlib.Path(f'/proc/{me}/stat').read_text().split(') ', 1)[1].split()[19]
(root / sys.argv[2]).write_text(f'{me} {start}')
if sys.argv[2] == 'child':
    subprocess.Popen([sys.executable, __file__, str(root), 'grandchild'])
print('dummy started', flush=True)
time.sleep(90)
"""


def read_pid(path, deadline):
    while time.monotonic() < deadline:
        if path.exists() and (fields := path.read_text().split()) and len(fields) == 2:
            return int(fields[0]), fields[1]
        time.sleep(.03)
    pytest.fail(f"no PID written to {path}")


def alive(pid, start):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != "Z" and fields[19] == start


def gone(pids):
    deadline = time.monotonic()+3
    while time.monotonic() < deadline and any(alive(*p) for p in pids):
        time.sleep(.03)
    assert not any(alive(*p) for p in pids)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc process-group evidence")
@pytest.mark.parametrize("scenario,expected", [("timeout", 124), ("interrupt", 130), ("nested", 130)])
def test_real_process_tree_cleanup(tmp_path, scenario, expected):
    dummy = tmp_path/"dummy.py"
    dummy.write_text(DUMMY)
    out = tmp_path/"out"
    config = json.loads((run_tests.ROOT/"tests/release_profiles/pe_lammps.json").read_text())
    config["profiles"][0]["approved"] = True
    profile = tmp_path/"profile.json"
    profile.write_text(json.dumps(config))
    inner = """
from pathlib import Path
import sys
from tests import run_automd_release as release

root = Path(sys.argv[1])
original = release.execute_profile

def launch(cmd, work, env, timeout, stdout, stderr):
    return release.run_process([sys.executable, str(root/'dummy.py'), str(root), 'child'],
                               work, env, timeout, stdout, stderr)

def synthetic(profile, out, **kwargs):
    return original(profile, out, launch=launch, synthetic=True, **kwargs)

release.execute_profile = synthetic
raise SystemExit(release.main(sys.argv[2:]))
"""
    driver = """
from pathlib import Path
import signal, subprocess, sys
from tests import run_tests
from tests.helpers.process_control import run_tree

root, output, scenario, inner = sys.argv[1:]
if scenario != 'timeout':
    signal.signal(signal.SIGINT, signal.SIG_IGN)
args = ['--output-dir', output, '--timeout-l2', '2', '--max-level', '3']
if scenario == 'nested':
    args += ['--max-level', '5', '--skip-levels', '3', '4', '--execute-release',
             '--release-config', str(Path(root)/'profile.json')]

def execute(cmd, **kwargs):
    if scenario == 'nested':
        if cmd[-1] != '--execute':
            xml = next(item.split('=', 1)[1] for item in cmd if item.startswith('--junitxml='))
            Path(xml).write_text('<testsuite><testcase/></testsuite>')
            return subprocess.CompletedProcess(cmd, 0)
        return run_tree([sys.executable, '-c', inner, root, *cmd[2:]], **kwargs)
    if kwargs['timeout'] != 2:
        raise AssertionError('later level ran after cancellation')
    return run_tree([sys.executable, str(Path(root)/'dummy.py'), root, 'child'], **kwargs)

raise SystemExit(run_tests.main(args, run=execute))
"""
    proc = subprocess.Popen([sys.executable, "-c", driver, str(tmp_path), str(out), scenario, inner],
                            cwd=run_tests.ROOT, env=dict(os.environ, PYTHONPATH=str(run_tests.ROOT)),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    pids = []
    try:
        deadline = time.monotonic()+12
        pids.append(read_pid(tmp_path/"child", deadline))
        pids.append(read_pid(tmp_path/"grandchild", deadline))
        if scenario != "timeout":
            proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=14)
        assert proc.returncode == expected, err.decode(errors="replace")
        gone(pids)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for pid, start in pids:
            if alive(pid, start):
                os.kill(pid, signal.SIGKILL)
    result = json.loads((out/"selection_summary.json").read_text())
    assert result["results"]["L5" if scenario == "nested" else "L2"]["exit_code"] == expected
    assert result["release"] == run_tests.RELEASE
    if scenario == "nested":
        saved = json.loads((out/"release/release_summary.json").read_text())
        assert saved["exit_code"] == saved["profiles"][0]["stages"][0]["exit_code"] == 130
        assert saved["profiles"][0]["stages"][1]["status"] == "BLOCKED"
    else:
        assert result["results"]["L3"]["status"] == "NOT_RUN"
        assert "dummy started" in (out/"L2.log").read_text()

