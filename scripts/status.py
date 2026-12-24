"""检查纯 RAG 服务状态。"""

from __future__ import annotations

import urllib.error
import urllib.request


CHECKS = {
    "api": "http://127.0.0.1:8000/health/ready",
    "frontend": "http://127.0.0.1:8501/_stcore/health",
}


def main() -> None:
    for name, url in CHECKS.items():
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                body = response.read().decode("utf-8", errors="replace")
                print(f"{name}: ok ({response.status}) {body[:200]}")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"{name}: down ({url}) {exc}")


if __name__ == "__main__":
    main()
