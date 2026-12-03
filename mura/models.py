"""
The three pretrained CNNs used in the study, each with a single-logit head
for binary (normal / abnormal) classification.
"""
import torch
import torch.nn as nn
import timm
from torchvision.models import resnet50, ResNet50_Weights, vgg16, VGG16_Weights

from config import find_weights


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, 1))
    elif name == "vgg16":
        model = vgg16(weights=VGG16_Weights.DEFAULT if pretrained else None)
        # 512 x 7 x 7 = 25088 (VGG's adaptive pooling makes this size-independent)
        model.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(25088, 1))
    elif name == "xception":
        model = timm.create_model("xception", pretrained=pretrained, num_classes=0)
        model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.num_features, 1))
    else:
        raise ValueError(f"Unknown model: {name}")

    for p in model.parameters():          # full fine-tuning, as in the notebook
        p.requires_grad = True
    return model


def load_trained_model(name: str, device) -> nn.Module:
    """Build the architecture and load the trained weights from models/."""
    weights_file = find_weights(name)
    if weights_file is None:
        raise FileNotFoundError(f"No trained weights found for {name}. Run: python train.py --model {name}")
    # pretrained=False: the ImageNet download is not needed, our weights replace it
    model = build_model(name, pretrained=False)
    state = torch.load(weights_file, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional block, used for Grad-CAM heatmaps in the web app."""
    if name == "resnet50":
        return model.layer4
    # hook the ReLU after the last conv (its output is not modified in place later)
    if name == "vgg16":
        return model.features[29]
    if name == "xception":
        return model.act4
    raise ValueError(name)
