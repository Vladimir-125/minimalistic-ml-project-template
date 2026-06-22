"""Model definitions: a small backbone registry plus a Classifier wrapper.

The registry maps a backbone name to a builder that returns
``(backbone, feature_dim)``. ``Classifier`` then attaches a fresh linear head of
``num_classes`` outputs. This keeps the head decoupled from the backbone, so
swapping backbones (or adding your own) does not touch the head logic.
"""

import torch.nn as nn
import torchvision


def _resnet_builder(name: str):
    """Builder for torchvision ResNets, with the stem adapted for 1-channel 28x28 MNIST."""

    def build(pretrained: bool):
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        # Adapt the stem for small, single-channel images: a 3x3 stride-1 conv and
        # no aggressive max-pool keeps enough spatial resolution for 28x28 inputs.
        # (Replacing conv1 discards any pretrained first-layer weights — expected
        # since ImageNet conv1 is 3-channel.)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        feature_dim = net.fc.in_features
        net.fc = nn.Identity()  # expose pooled features; Classifier adds the head
        return net, feature_dim

    return build


def _mobilenet_v3_small_builder():
    """Builder for MobileNetV3-Small, with the first conv adapted to 1 channel."""

    def build(pretrained: bool):
        weights = "DEFAULT" if pretrained else None
        net = torchvision.models.mobilenet_v3_small(weights=weights)
        old = net.features[0][0]
        net.features[0][0] = nn.Conv2d(
            1,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        feature_dim = net.classifier[0].in_features
        net.classifier = nn.Identity()  # expose pooled features; Classifier adds the head
        return net, feature_dim

    return build


# Registry: backbone name -> builder(pretrained) -> (backbone, feature_dim).
#
# Add your own backbone:
#   1. Write a builder that returns (backbone_module, feature_dim), where the
#      module outputs a flat feature vector of size feature_dim per sample
#      (replace the model's own classifier/head with nn.Identity).
#   2. Register it below under a new name.
# The Classifier head logic stays untouched. This is how you would plug in a
# Vision Transformer (e.g. torchvision.models.vit_b_16) or any custom backbone.
BACKBONES = {
    "resnet18": _resnet_builder("resnet18"),
    "resnet50": _resnet_builder("resnet50"),
    "mobilenet_v3_small": _mobilenet_v3_small_builder(),
}


class Classifier(nn.Module):
    """A backbone (from BACKBONES) plus a fresh linear classification head."""

    def __init__(self, backbone_name: str, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        if backbone_name not in BACKBONES:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. Available: {sorted(BACKBONES)}"
            )
        self.backbone, feature_dim = BACKBONES[backbone_name](pretrained)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))
