import torch

from src.data import get_transforms


def test_transforms_produce_normalized_single_channel_tensor():
    from PIL import Image

    tfm = get_transforms()
    # a fake 28x28 grayscale image
    img = Image.new("L", (28, 28), color=128)
    out = tfm(img)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 28, 28)
