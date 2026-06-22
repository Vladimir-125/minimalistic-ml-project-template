import pytest

from src.infer import find_latest_checkpoint


def test_find_latest_checkpoint_raises_when_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_latest_checkpoint(str(tmp_path))


def test_find_latest_checkpoint_returns_path(tmp_path):
    run = tmp_path / "20260101_000000_resnet18"
    run.mkdir()
    ckpt = run / "model.ckpt"
    ckpt.write_text("dummy")
    found = find_latest_checkpoint(str(tmp_path))
    assert found == ckpt
