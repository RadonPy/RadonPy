"""Select the daily pytest suites and, only by explicit request, AutoMD."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tests.helpers.process_control import CleanupError, run_tree

RELEASE = "RELEASE_AUTOMD_NOT_PASSED"
MARKERS = {
    2: "not engines and not qm and not gpu and not workflow",
    3: "(engines or qm or gpu) and not workflow",
    4: "workflow",
}


def positive_seconds(value):
    try:
        seconds = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if seconds <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return seconds


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--max-level", type=int, choices=range(2, 6), default=2)
    cli.add_argument("--skip-levels", nargs="+", type=int, choices=(3, 4, 5), action="extend", default=[])
    slow = cli.add_mutually_exclusive_group()
    slow.add_argument("--skip-slow", dest="slow", action="store_false")
    slow.add_argument("--include-slow", dest="slow", action="store_true")
    cli.set_defaults(slow=False)
    cli.add_argument("--include-gpu", action="store_true")
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--execute-release", action="store_true")
    cli.add_argument("--release-config", type=Path)
    cli.add_argument("--output-dir", type=Path)
    for level in (2, 3, 4):
        cli.add_argument(f"--timeout-l{level}", type=positive_seconds, metavar="SECONDS")
    return cli


def make_selection(args):
    levels = [level for level in range(2, args.max_level+1) if level not in args.skip_levels]
    excluded = {str(level): "USER_EXCLUDED" if level in args.skip_levels else "LEVEL_LIMIT"
                for level in range(3, 6) if level not in levels}
    expressions = {}
    for level in levels:
        if level == 5:
            continue
        terms = [f"({MARKERS[level]})", "not packaging"]
        if not args.slow:
            terms.append("not slow")
        if not args.include_gpu and level > 2:
            terms.append("not gpu")
        expressions[level] = " and ".join(terms)
    return levels, excluded, expressions


def identity():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, timeout=10, check=True).stdout.strip()
        state = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                               capture_output=True, timeout=10, check=True).stdout
        dirty = bool(state.strip())
    except (OSError, subprocess.SubprocessError):
        head = None
        dirty = None
    digest = sha256()
    for path in sorted((ROOT/"radonpy").rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    package = ast.parse((ROOT/"radonpy"/"__init__.py").read_bytes())
    version = next(ast.literal_eval(stmt.value) for stmt in package.body if isinstance(stmt, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "__version__" for target in stmt.targets))
    return {"commit": head, "dirty": dirty, "version": version,
            "python_source_sha256": digest.hexdigest()}


def command(level, expression, out, include_gpu):
    cmd = [sys.executable, "-m", "pytest", "-c", "tests/pytest.ini", "tests",
           "-v", "-ra", "--strict-markers", "-p", "no:cacheprovider", "-m", expression,
           f"--junitxml={out / f'L{level}.xml'}"]
    if level > 2:
        cmd.extend(["--require-engines", "--require-qm"])
        if include_gpu:
            cmd.append("--require-gpu")
    return cmd


def pytest_result(path):
    if not path.is_file():
        return {"tests": 0, "junit": "MISSING"}
    try:
        root = ElementTree.parse(path).getroot()
        if root.tag not in ("testsuite", "testsuites"):
            raise ElementTree.ParseError("unexpected root")
        cases = list(root.iter("testcase"))
    except ElementTree.ParseError:
        return {"tests": 0, "junit": "INVALID"}
    result = dict(junit="VALID", tests=len(cases), passed=0, failed=0, errors=0, skipped=0, xfailed=0, xpassed=0)
    for case in cases:
        skip = case.find("skipped")
        if skip is not None:
            key = "xfailed" if skip.get("type") == "pytest.xfail" else "skipped"
        elif case.find("error") is not None:
            key = "errors"
        elif (failure := case.find("failure")) is not None:
            key = "xpassed" if "[XPASS" in failure.get("message", "") else "failed"
        else:
            key = "passed"
        result[key] += 1
    return result


def pytest_selection(log):
    output = log.read_text(encoding="utf-8", errors="replace")
    nodeids = re.findall(r"^(\S.*?::.*?) (?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b",
                        output, flags=re.MULTILINE)
    deselected = re.search(r"\b(\d+) deselected\b", output)
    return {"nodeids": nodeids, "deselected": int(deselected[1]) if deselected else None}


def main(argv=None, *, run=None):
    cli = parser()
    args = cli.parse_args(argv)
    levels, excluded, expressions = make_selection(args)
    if args.execute_release and 5 not in levels:
        cli.error("--execute-release requires L5 in the effective selection")
    if 5 in levels and not args.plan:
        if not (args.execute_release and args.release_config and args.output_dir):
            cli.error("L5 needs --execute-release, --release-config and --output-dir")
        try:
            from .run_automd_release import load_profiles
        except ImportError:
            from run_automd_release import load_profiles
        try:
            load_profiles(args.release_config, execute=True)
        except (ValueError, OSError) as exc:
            cli.error(str(exc))
    if args.output_dir:
        out = args.output_dir.resolve()
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            cli.error(f"output already exists: {out}")
    elif args.plan:
        out = Path("<new-run-directory>")
    else:
        parent = ROOT/"test-results"
        parent.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="test-selection-", dir=parent))

    commands = {f"L{level}": command(level, expr, out, args.include_gpu)
                for level, expr in expressions.items()}
    if 5 in levels:
        config = str(args.release_config.resolve()) if args.release_config else "<approved-profile.json>"
        commands["L5"] = [sys.executable, str(ROOT/"tests/run_automd_release.py"),
                          "--config", config, "--output-dir", str(out/"release"),
                          "--plan" if args.plan else "--execute"]

    summary = {
        "identity": identity(), "levels": levels, "excluded_levels": excluded,
        "filters": {"slow": None if args.slow else "SLOW_EXCLUDED",
                    "gpu": None if args.include_gpu else "GPU_NOT_ENABLED",
                    "packaging": "INDEPENDENT_GATE"},
        "marker_expressions": expressions, "commands": commands,
        "results": {f"L{level}": "NOT_RUN" for level in (2, 3, 4, 5)},
        "release": RELEASE, "status": "PLAN" if args.plan else "RUNNING",
    }
    configured = {f"L{level}": getattr(args, f"timeout_l{level}") for level in (2, 3, 4)}
    defaults = {"L2": 1800, "L3": 7200 if args.slow else 1800, "L4": 14400 if args.slow else 1800}
    timeouts = {key: configured[key] or defaults[key] for key in commands if key != "L5"}
    if "L5" in commands:
        timeouts["L5"] = "PROFILE_STAGE_TIMEOUTS"
    summary["timeouts"] = {"specified": configured, "effective": timeouts}

    def report():
        serialized = json.dumps(summary, indent=2, ensure_ascii=False)
        if not args.plan or args.output_dir:
            (out/"selection_summary.json").write_text(serialized+"\n", encoding="utf-8")
        print(serialized, flush=True)

    if args.plan:
        report()
        return 0

    run = run or run_tree
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    failed = 0
    for group, cmd in commands.items():
        start = time.monotonic()
        print(f"{group}: {subprocess.list2cmdline(cmd)}", flush=True)
        log_path = out/f"{group}.log"
        timeout = None if group == "L5" else timeouts[group]
        try:
            with log_path.open("wb") as log:
                rc = run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                         timeout=timeout, check=False, cooperative=group == "L5").returncode
        except (OSError, subprocess.TimeoutExpired, KeyboardInterrupt, CleanupError) as exc:
            interrupted = isinstance(exc, KeyboardInterrupt) or getattr(exc, "interrupted", False)
            rc = 130 if interrupted else 2 if isinstance(exc, OSError) else 124
            reason = ("CLEANUP_FAILED" if isinstance(exc, CleanupError) else
                      {130: "INTERRUPTED", 124: "TIMEOUT", 2: "START_FAILED"}[rc])
            details = pytest_result(out/f"{group}.xml") if group != "L5" else {}
            summary["results"][group] = dict(details, status="FAIL", exit_code=rc, reason=reason,
                                            detail=str(exc), elapsed=time.monotonic()-start, log=str(log_path))
            failed = rc if rc in (124, 130) else failed or rc
            if rc != 2:
                for pending in commands:
                    if summary["results"][pending] == "NOT_RUN":
                        summary["results"][pending] = {"status": "NOT_RUN", "reason": reason}
                break
            continue
        if group == "L5":
            result_path = out/"release"/"release_summary.json"
            try:
                evidence = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                evidence = {}
            if not rc and evidence.get("release") == "RELEASE_AUTOMD_PASS":
                summary["release"] = evidence["release"]
            else:
                rc = rc or 1
            details = {"summary": str(result_path)}
        else:
            details = pytest_result(out/f"{group}.xml")
            details.update(pytest_selection(log_path))
            if details["tests"] == 0 or (group != "L2" and details.get("passed", 0) == 0):
                rc = rc or (2 if details["junit"] != "VALID" else 5)
            if details.get("errors") or details.get("failed") or details.get("xpassed"):
                rc = rc or 1
        if rc == -2 or group != "L5" and rc == 2 and "KeyboardInterrupt" in log_path.read_text(
                encoding="utf-8", errors="replace"):
            rc = 130
        if group != "L5" and rc == 2:
            details["reason"] = "COLLECTION_ERROR" if details["tests"] or details["junit"] == "VALID" else "PYTEST_EXIT_2"
        if rc in (130, 124):
            details["reason"] = "INTERRUPTED" if rc == 130 else "TIMEOUT"
        elif not rc:
            details["reason"] = None
        summary["results"][group] = dict(details, exit_code=rc, status="FAIL" if rc else "PASS",
                                         elapsed=time.monotonic()-start, log=str(log_path))
        failed = rc if rc in (130, 124) else failed or rc
        if rc in (130, 124):
            for pending in commands:
                if summary["results"][pending] == "NOT_RUN":
                    summary["results"][pending] = {"status": "NOT_RUN", "reason": details["reason"]}
            break
    summary["status"] = "SELECTED_TESTS_FAILED" if failed else "SELECTED_TESTS_PASS"
    report()
    return failed


if __name__ == "__main__":
    raise SystemExit(main())

