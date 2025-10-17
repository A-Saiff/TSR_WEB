import torch
import torch.nn as nn
from torchvision import models


def get_resnet50_model(num_classes=43, pretrained=True, freeze_layers=False):
    # Load pretrained ResNet50
    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT if pretrained else None)

    # Optionally freeze all layers except the final fully connected layer
    if freeze_layers:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model
