"""Run SCM's credential-free product release qualification and emit JSON."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from typing import List, Optional


ROOT = Path(__file__).resolve().parents[1]
SECRET_ENV = re.compile(r"(?:API[_-]?KEY|TOKEN|SECRET|PASSWORD|TWINE|NPM_AUTH)", re.I)
SECRET_TEXT = [
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"pypi-[A-Za-z0-9_-]{30,}"),
    re.compile(r"npm_[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
]


@dataclass
class StepResult:
    name: str
    required: bool
    status: str
    return_code: Optional[int]
    duration_seconds: float
    command: List[str]
    output_tail: str


def _redact(text: str) -> str:
    for pattern in SECRET_TEXT:
        text = pattern.sub("[REDACTED]", text)
    return text


def _offline_env(data_dir: Path) -> dict:
    env = {
        key: value
        for key, value in os.environ.items()
        if not SECRET_ENV.search(key)
    }
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "SCM_DATA_DIR": str(data_dir),
            "SCM_API_PERSISTENCE": "1",
            "SCM_EMBEDDING_BACKEND": "hash",
            "SCM_AUTO_SLEEP_DISABLE": "1",
            "IDLE_LEARNER_ENABLED": "false",
            "LLM_PROVIDER": "",
            "PYTHONHASHSEED": "0",
        }
    )
    return env


def _run(
    results: List[StepResult],
    name: str,
    command: List[str],
    *,
    env: dict,
    cwd: Path = ROOT,
    timeout: int = 600,
    required: bool = True,
) -> StepResult:
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        status = "passed" if completed.returncode == 0 else "failed"
        code = completed.returncode
        output = completed.stdout or ""
    except subprocess.TimeoutExpired as exc:
        status = "failed"
        code = None
        output = f"timed out after {timeout}s\n{exc.stdout or ''}"
    duration = time.monotonic() - started
    result = StepResult(
        name=name,
        required=required,
        status=status,
        return_code=code,
        duration_seconds=round(duration, 3),
        command=command,
        output_tail=_redact(output[-12_000:]),
    )
    results.append(result)
    state = "PASS" if status == "passed" else "FAIL"
    print(f"[{state}] {name} ({duration:.2f}s)", flush=True)
    return result


def _skipped(results: List[StepResult], name: str, required: bool = False) -> None:
    results.append(StepResult(name, required, "skipped", None, 0.0, [], ""))
    print(f"[SKIP] {name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="skip full regression and wheel install")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or ROOT / "quality" / "reports" / f"qualification-{timestamp}.json"
    results: List[StepResult] = []
    started_at = datetime.now(timezone.utc)

    with tempfile.TemporaryDirectory(prefix="scm-qualification-") as temp_name:
        temp = Path(temp_name)
        env = _offline_env(temp / "source-data")
        python = sys.executable

        _run(results, "compile", [python, "-m", "compileall", "-q", "scm", "src", "tests/production"], env=env)
        _run(
            results,
            "embedded-front-door",
            [python, "scripts/check_embedded_front_door.py"],
            env=env,
        )
        _run(
            results,
            "critical-static-analysis",
            [
                python, "-m", "ruff", "check",
                "--select", "E9,F63,F7,F82",
                "scm", "src", "tests/production", "scripts",
            ],
            env=env,
        )
        _run(
            results,
            "high-severity-security-analysis",
            [
                python, "-m", "bandit", "-q", "-lll", "-r",
                "scm", "src/api", "src/cloud", "src/integrations",
            ],
            env=env,
            timeout=300,
        )
        _run(results, "production-tests", [python, "-m", "pytest", "tests/production", "-q", "--tb=short"], env=env, timeout=300)
        _run(
            results,
            "lineage-contradiction-stress",
            [
                python,
                "scripts/run_lineage_stress.py",
                "--iterations",
                "25",
                "--updates",
                "120",
            ],
            env=env,
            timeout=600,
        )
        _run(results, "js-unit-tests", ["npm", "test"], cwd=ROOT / "sdk/js", env=env, timeout=120)
        _run(results, "js-package-dry-run", ["npm", "pack", "--dry-run", "--json"], cwd=ROOT / "sdk/js", env=env, timeout=120)

        if args.fast:
            _skipped(results, "full-regression")
            _skipped(results, "clean-wheel-install")
            _skipped(results, "dependency-audit")
        else:
            _run(results, "full-regression", [python, "-m", "pytest", "tests", "-q", "--tb=short"], env=env, timeout=900)
            dist = temp / "dist"
            build = _run(
                results,
                "build-distributions",
                [python, "-m", "build", "--wheel", "--sdist", "--outdir", str(dist)],
                env=env,
                timeout=300,
            )
            if build.status == "passed":
                _run(results, "twine-check", [python, "-m", "twine", "check", *map(str, sorted(dist.iterdir()))], env=env)
                wheel = next(dist.glob("*.whl"))
                clean_venv = temp / "venv"
                _run(results, "create-clean-venv", [python, "-m", "venv", str(clean_venv)], env=env)
                clean_python = clean_venv / "bin" / "python"
                clean_scm = clean_venv / "bin" / "scm"
                _run(
                    results,
                    "upgrade-clean-packaging-tools",
                    [
                        str(clean_python),
                        "-m",
                        "pip",
                        "install",
                        "--upgrade",
                        "pip",
                        "setuptools",
                    ],
                    env=env,
                    cwd=temp,
                    timeout=300,
                )
                install = _run(
                    results,
                    "install-clean-wheel",
                    [str(clean_python), "-m", "pip", "install", f"{wheel}[langchain]"],
                    env=env,
                    cwd=temp,
                    timeout=600,
                )
                if install.status == "passed":
                    wheel_env = _offline_env(temp / "wheel-data")
                    _run(results, "wheel-pip-check", [str(clean_python), "-m", "pip", "check"], env=wheel_env, cwd=temp)
                    _run(results, "wheel-cli-help", [str(clean_scm), "--help"], env=wheel_env, cwd=temp)
                    _run(results, "wheel-doctor", [str(clean_scm), "doctor", "--json"], env=wheel_env, cwd=temp, timeout=120)
                    _run(results, "wheel-offline-demo", [str(clean_scm), "demo", "--dry-run"], env=wheel_env, cwd=temp, timeout=180)
                    _run(
                        results,
                        "wheel-embedded-langchain",
                        [str(clean_python), str(ROOT / "scripts/installed_langchain_smoke.py")],
                        env=wheel_env,
                        cwd=temp,
                        timeout=180,
                    )
                    _run(
                        results,
                        "wheel-sdk-rest-restart-js",
                        [
                            str(clean_python),
                            str(ROOT / "scripts/installed_wheel_smoke.py"),
                            "--expected-version", version,
                            "--repo-root", str(ROOT),
                            "--js-smoke", str(ROOT / "sdk/js/test/live-smoke.mjs"),
                        ],
                        env=wheel_env,
                        cwd=temp,
                        timeout=300,
                    )
                    frozen = subprocess.check_output(
                        [str(clean_python), "-m", "pip", "freeze", "--all"],
                        cwd=temp,
                        env=wheel_env,
                        text=True,
                    )
                    audit_requirements = temp / "audit-requirements.txt"
                    audit_requirements.write_text(
                        "\n".join(
                            line
                            for line in frozen.splitlines()
                            if not line.lower().replace("_", "-").startswith("scm-memory")
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    _run(
                        results,
                        "dependency-audit",
                        [
                            python,
                            "-m",
                            "pip_audit",
                            "-r",
                            str(audit_requirements),
                            "--no-deps",
                            "--disable-pip",
                            "--progress-spinner=off",
                            "--strict",
                        ],
                        env=env,
                        timeout=300,
                    )
            else:
                _skipped(results, "twine-check", required=True)
                _skipped(results, "clean-wheel-install", required=True)

    blockers = [result.name for result in results if result.required and result.status != "passed"]
    report = {
        "schema_version": 1,
        "product": "scm-memory",
        "version": version,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "credential_policy": "provider and publishing credentials stripped",
        "ready_for_release": not blockers,
        "blockers": blockers,
        "steps": [asdict(result) for result in results],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {output}")
    print(f"Release ready: {report['ready_for_release']}")
    return 0 if report["ready_for_release"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
