"""Run SCM as a local REST memory server and call the five-tool API.

Run:
    python examples/02_rest_server.py

The script starts a temporary local SCM server, calls add/search/sleep/
wake-summary, then shuts the server down.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _json_request(method: str, url: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_for(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            _json_request("GET", url)
            return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"server did not become ready: {url}")


def main() -> int:
    port = _free_port()
    data_dir = tempfile.mkdtemp(prefix="scm-rest-example-")
    env = {
        **os.environ,
        "SCM_DATA_DIR": data_dir,
        "LLM_PROVIDER": "",
        "SCM_EMBEDDING_BACKEND": "hash",
        "IDLE_LEARNER_ENABLED": "false",
    }

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}/v1"
    try:
        _wait_for(f"{base}/health")
        print("server ready")

        add = _json_request(
            "POST",
            f"{base}/memories",
            {"user_id": "demo", "text": "I prefer concise technical answers.", "sync": True},
        )
        print(f"add_memory ok: {add.get('ok')}")

        search = _json_request(
            "POST",
            f"{base}/memories/search",
            {"user_id": "demo", "query": "communication preference", "wait_for_pending": True},
        )
        print(f"search_memory retrieved: {search.get('retrieved_count', 0)}")

        sleep = _json_request("POST", f"{base}/memories/sleep", {"user_id": "demo", "mode": "deep"})
        print(f"sleep ok: {sleep.get('ok')}")

        wake = _json_request("GET", f"{base}/wake-summary?user_id=demo&since_hours=24")
        print("wake_summary:")
        print(wake.get("narrative") or "(nothing to summarize yet)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
