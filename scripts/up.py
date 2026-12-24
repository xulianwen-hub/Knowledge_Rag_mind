"""启动 PostgreSQL、Redis、FastAPI 和纯 RAG Streamlit 页面。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "data" / "demo_runtime"
LOG_DIR = RUNTIME_DIR / "logs"
PID_FILE = RUNTIME_DIR / "rag_processes.json"
API_URL = "http://127.0.0.1:8000"
FRONTEND_URL = "http://127.0.0.1:8501"


def main() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = _runtime_env()

    print("[1/4] 启动 PostgreSQL 和 Redis")
    _run(["docker", "compose", "up", "-d", "postgres", "redis"], env=env)
    _wait_port("127.0.0.1", 5432, 60)
    _wait_port("127.0.0.1", 6379, 60)

    print("[2/4] 检查配置")
    if not (ROOT / ".env").exists():
        raise RuntimeError("缺少 .env，请先运行 python scripts/setup_env.py")

    print("[3/4] 启动 FastAPI")
    api = _start(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "knowresearch.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        LOG_DIR / "api.log",
        env,
    )

    print("[4/4] 启动 Streamlit")
    frontend = _start(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "frontend/app.py",
            "--server.headless",
            "true",
            "--server.port",
            "8501",
            "--browser.gatherUsageStats",
            "false",
        ],
        LOG_DIR / "frontend.log",
        env,
    )
    processes = {"api": api, "frontend": frontend}
    try:
        if not _wait_http(f"{API_URL}/health/ready", 90):
            raise RuntimeError("FastAPI 未就绪，请检查 data/demo_runtime/logs/api.log")
        if not _wait_http(f"{FRONTEND_URL}/_stcore/health", 60):
            raise RuntimeError(
                "Streamlit 未就绪，请检查 data/demo_runtime/logs/frontend.log"
            )
    except Exception:
        _terminate_all(processes)
        raise

    PID_FILE.write_text(
        json.dumps({name: process.pid for name, process in processes.items()}),
        encoding="utf-8",
    )
    print(f"\nRAG 页面: {FRONTEND_URL}")
    print(f"API 文档: {API_URL}/docs")
    print("停止服务: python scripts/down.py")


def _runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]
    )
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["KNOWRESEARCH_API_URL"] = API_URL
    return env


def _run(args: list[str], env: dict[str, str]) -> None:
    result = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stdout)


def _start(
    args: list[str],
    log_path: Path,
    env: dict[str, str],
) -> subprocess.Popen:
    log_file = log_path.open("w", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    return subprocess.Popen(
        args,
        cwd=ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=flags,
    )


def _wait_http(url: str, seconds: int) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            # /health/ready 首次会构建 BM25/QA 引擎（当前索引约 18 秒），
            # 请求超时太短会导致构建反复被取消。
            with urllib.request.urlopen(url, timeout=60) as response:
                if 200 <= response.status < 400:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    return False


def _wait_port(host: str, port: int, seconds: int) -> None:
    import socket

    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"端口未就绪: {host}:{port}")


def _terminate_all(processes: dict[str, subprocess.Popen]) -> None:
    for process in processes.values():
        process.terminate()


if __name__ == "__main__":
    main()
