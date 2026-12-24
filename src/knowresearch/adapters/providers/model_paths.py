"""本地 Hugging Face 模型目录解析。"""

from __future__ import annotations

from pathlib import Path

_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")


def resolve_local_model(
    model_name: str,
    model_dir: str | Path,
    required_files: tuple[str, ...] = ("config.json",),
) -> Path | None:
    """解析直放目录或 Hugging Face cache 内完整的 snapshot。"""
    root = Path(model_dir).expanduser()
    if _is_complete(root, required_files):
        return root.resolve()

    repository = root / f"models--{model_name.replace('/', '--')}"
    snapshots = repository / "snapshots"
    if not snapshots.is_dir():
        return None

    complete = [
        path
        for path in snapshots.iterdir()
        if path.is_dir() and _is_complete(path, required_files)
    ]
    if not complete:
        return None

    def completeness(path: Path) -> tuple[int, int]:
        files = [item for item in path.iterdir() if item.is_file()]
        weight_size = sum(
            item.stat().st_size
            for item in files
            if item.suffix in _WEIGHT_SUFFIXES
        )
        return len(files), weight_size

    return max(complete, key=completeness).resolve()


def _is_complete(path: Path, required_files: tuple[str, ...]) -> bool:
    if not path.is_dir():
        return False
    if not all((path / name).is_file() for name in required_files):
        return False
    return any(
        item.is_file() and item.suffix in _WEIGHT_SUFFIXES
        for item in path.iterdir()
    )
