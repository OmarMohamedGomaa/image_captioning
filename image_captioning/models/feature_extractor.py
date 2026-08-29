"""Frozen ResNet-50 backbone used as an image feature extractor."""

import torch
import torch.nn as nn
import torchvision.models as models


def build_feature_extractor(device: torch.device) -> nn.Module:
    """Return a frozen ResNet-50 with its classification head removed,
    so calling it on a batch of images yields (B, 2048) feature vectors."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Identity()
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_features(feature_extractor: nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    return feature_extractor(images.to(device))
