import timm
import torch.nn as nn


def load_model(num_classes, pretrained=True):
    model = timm.create_model("vit_small_patch16_224", pretrained=pretrained)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model
