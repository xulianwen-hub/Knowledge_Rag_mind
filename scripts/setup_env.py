"""创建可复现的 Python 3.11+ 虚拟环境并安装项目依赖。"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = ROOT / ".venv"


def main() -> None:
    parser = argparse.ArgumentParser(description="初始化 KnowResearch RAG 环境")
    parser.add_argument("--index-url", default="", help="可选 PyPI 镜像地址")
    args = parser.parse_args()

    if sys.version_info < (3, 11):
        raise SystemExit("需要 Python 3.11 或更高版本。")

    print(f"[1/3] 创建虚拟环境: {VENV_DIR}")
    if VENV_DIR.exists():
        resolved = VENV_DIR.resolve()
        if resolved.parent != ROOT.resolve() or resolved.name != ".venv":
            raise RuntimeError(f"拒绝清理非项目虚拟环境目录: {resolved}")
        shutil.rmtree(VENV_DIR)
    venv.EnvBuilder(with_pip=True, clear=True).create(VENV_DIR)

    python = _venv_python()
    command = [
        str(python),
        "-m",
        "pip",
        "install",
        "--upgrade",
        "pip",
        "setuptools",
        "wheel",
    ]
    if args.index_url:
        command.extend(["-i", args.index_url])
    print("[2/3] 升级安装工具")
    subprocess.run(command, cwd=ROOT, check=True)

    install = [str(python), "-m", "pip", "install", "-e", ".[dev]"]
    if args.index_url:
        install.extend(["-i", args.index_url])
    print("[3/3] 安装纯 RAG 与开发依赖")
    subprocess.run(install, cwd=ROOT, check=True)

    if not (ROOT / ".env").exists():
        shutil.copyfile(ROOT / ".env.example", ROOT / ".env")
        print("已从 .env.example 创建 .env，请填写模型密钥。")
    print("环境准备完成。")


def _venv_python() -> Path:
    if sys.platform == "win32":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


if __name__ == "__main__":
    main()
