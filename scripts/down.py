"""停止纯 RAG 页面、API 和数据库容器，保留数据卷。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PID_FILE = ROOT / "data" / "demo_runtime" / "rag_processes.json"


def main() -> None:
    if PID_FILE.exists():
        processes = json.loads(PID_FILE.read_text(encoding="utf-8"))
        for name, pid in processes.items():
            _terminate(pid)
            print(f"stopped: {name} ({pid})")
        PID_FILE.unlink(missing_ok=True)
    subprocess.run(
        ["docker", "compose", "down"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


def _terminate(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


if __name__ == "__main__":
    main()
