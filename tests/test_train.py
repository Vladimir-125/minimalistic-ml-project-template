from src.train import resolve_device


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_auto_returns_valid_device():
    dev = resolve_device("auto")
    assert dev in ("cpu", "cuda", "mps")
