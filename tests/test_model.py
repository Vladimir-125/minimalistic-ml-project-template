import pytest
import torch

from src.model import BACKBONES, Classifier


def test_default_classifier_forward_shape():
    model = Classifier("resnet18", num_classes=10)
    x = torch.randn(2, 1, 28, 28)
    out = model(x)
    assert out.shape == (2, 10)


@pytest.mark.parametrize("backbone", ["resnet18", "resnet50", "mobilenet_v3_small"])
def test_all_backbones_forward_shape(backbone):
    model = Classifier(backbone, num_classes=10)
    x = torch.randn(2, 1, 28, 28)
    out = model(x)
    assert out.shape == (2, 10)


def test_unknown_backbone_raises():
    with pytest.raises(ValueError):
        Classifier("not_a_real_backbone")


def test_registry_contains_expected_backbones():
    assert set(BACKBONES) == {"resnet18", "resnet50", "mobilenet_v3_small"}
