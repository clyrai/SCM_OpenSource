"""Smoke an installed SCM wheel from outside its source checkout."""
from __future__ import annotations

import argparse
import importlib.resources as resources
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib import request


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(base: str, method: str, path: str, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = request.Request(base + path, data=data, headers=headers, method=method)
    with request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_for_health(base: str, process: subprocess.Popen) -> None:
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"SCM server exited early with {process.returncode}")
        try:
            if _request(base, "GET", "/health").get("ok"):
                return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("SCM server did not become healthy")


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def _start_server(port: int, log_handle) -> subprocess.Popen:
    executable = Path(sys.executable).parent / "scm"
    return subprocess.Popen(
        [str(executable), "serve", "--host", "127.0.0.1", "--port", str(port)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _assert_installed_import(expected_version: str, repo_root: Path) -> None:
    import scm
    from scm import SCM, SCMClient, SCMEngine, __version__

    assert __version__ == expected_version
    assert SCMEngine.__name__ == "SCMEngine"
    assert SCMClient.__name__ == "SCMClient"
    assert SCM.__name__ == "SCM"
    assert repo_root not in Path(scm.__file__).resolve().parents
    assert resources.files("src.core").joinpath("locales/en.json").is_file()
    assert resources.files("src.api").joinpath("static/demo.html").is_file()

    with SCM(user_id="wheel-sdk", auto_sleep=False) as memory:
        added = memory.add_memory("Mira is allergic to shellfish.")
        assert added["ok"] and added["memory_id"]
        assert memory.search_memory("What should Mira avoid?")["ok"]
        assert memory.sleep("micro")["user_id"] == "wheel-sdk"
        assert memory.wake_summary()["ok"]
        assert memory.forget(added["memory_id"])["ok"]


def _http_restart_and_js_smoke(js_smoke: Path) -> None:
    port = _free_port()
    base = f"http://127.0.0.1:{port}/v1"
    user_id = "installed-wheel-restart"
    sentinel = "The restart sentinel is heliotrope 4821."

    with tempfile.NamedTemporaryFile(prefix="scm-wheel-server-", suffix=".log") as log:
        first = _start_server(port, log)
        try:
            _wait_for_health(base, first)
            tools = _request(base, "GET", "/tools?format=openai")["tools"]
            assert [tool["function"]["name"] for tool in tools] == [
                "add_memory", "search_memory", "sleep", "wake_summary", "forget"
            ]
            added = _request(
                base,
                "POST",
                "/memories",
                {"user_id": user_id, "text": sentinel, "sync": True},
            )
            assert added["ok"]
            assert _request(
                base,
                "POST",
                "/memories/search",
                {"user_id": user_id, "query": "restart sentinel", "wait_for_pending": True},
            )["ok"]
        finally:
            _stop(first)

        second = _start_server(port, log)
        try:
            _wait_for_health(base, second)
            found = _request(
                base,
                "POST",
                "/memories/search",
                {"user_id": user_id, "query": "restart sentinel", "wait_for_pending": True},
            )
            assert "heliotrope 4821" in json.dumps(found).lower()
            subprocess.run(
                ["node", str(js_smoke), base],
                cwd=Path.cwd(),
                env=os.environ.copy(),
                check=True,
                timeout=120,
            )
        finally:
            _stop(second)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--js-smoke", type=Path, required=True)
    args = parser.parse_args()

    _assert_installed_import(args.expected_version, args.repo_root.resolve())
    _http_restart_and_js_smoke(args.js_smoke.resolve())
    print(json.dumps({"ok": True, "version": args.expected_version}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
