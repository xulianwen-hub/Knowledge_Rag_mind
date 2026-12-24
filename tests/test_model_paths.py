from knowresearch.adapters.providers.model_paths import resolve_local_model


def _snapshot(path, *, config=True, weight=True, tokenizer=True):
    path.mkdir(parents=True)
    if config:
        (path / "config.json").write_text("{}", encoding="utf-8")
    if tokenizer:
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    if weight:
        (path / "model.safetensors").write_bytes(b"weights")
    return path


def test_resolve_direct_model_directory(tmp_path):
    model = _snapshot(tmp_path / "model")
    assert resolve_local_model("BAAI/demo", tmp_path / "model") == model.resolve()


def test_resolve_huggingface_cache_snapshot(tmp_path):
    cache = tmp_path / "cache"
    repository = cache / "models--BAAI--demo" / "snapshots"
    _snapshot(repository / "incomplete", config=False)
    complete = _snapshot(repository / "complete")
    assert resolve_local_model("BAAI/demo", cache) == complete.resolve()


def test_resolve_missing_model_returns_none(tmp_path):
    assert resolve_local_model("BAAI/missing", tmp_path) is None
