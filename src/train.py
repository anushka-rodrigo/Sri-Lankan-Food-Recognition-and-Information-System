"""Training harness for the Sri Lankan food classifier (torchvision backbones)."""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import f1_score

import food_data as fd

RESULTS = fd.ROOT / "results"
NUM_CLASSES = 9
MODELS = ("efficientnet_b0", "resnet50", "mobilenet_v3_large")
REGIMES = ("frozen", "partial", "full")


def build_model(name, regime, num_classes=NUM_CLASSES, pretrained=True):
    """Backbone with a new 9-way head.
    frozen: only the head trains | partial: head + last stage(s) | full: everything"""
    tv = torchvision.models
    if name == "resnet50":
        net = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        head, container, blocks = net.fc, net.fc, [net.layer4]
    elif name == "efficientnet_b0":
        net = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        head, container, blocks = net.classifier[1], net.classifier, [net.features[6:]]
    elif name == "mobilenet_v3_large":
        net = tv.mobilenet_v3_large(weights=tv.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, num_classes)
        head, container, blocks = net.classifier[3], net.classifier, [net.features[13:], net.classifier[:3]]
    else:
        raise ValueError(f"unknown model {name}")

    for p in net.parameters():
        p.requires_grad = False
    if regime == "frozen":
        trainable, train_modules = [head], [container]
    elif regime == "partial":
        trainable, train_modules = [head, *blocks], [container, *blocks]
    elif regime == "full":
        trainable, train_modules = [net], [net]
    else:
        raise ValueError(f"unknown regime {regime}")
    for m in trainable:
        for p in m.parameters():
            p.requires_grad = True
    return net, dict(name=name, regime=regime, head=head, train_modules=train_modules)


def enter_train_mode(net, info):
    """Only the trainable parts run in train mode, so frozen layers keep their BatchNorm statistics.
    Call this at the start of every epoch (net.train() would switch everything on)."""
    net.eval()
    for m in info["train_modules"]:
        m.train()


def param_groups(net, info, lr_head=1e-3, lr_backbone=1e-4, wd=1e-4):
    """new head gets the higher learning rate, unfrozen pretrained layers the lower one"""
    head_p = list(info["head"].parameters())
    head_ids = {id(p) for p in head_p}
    other = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head_p, "lr": lr_head, "weight_decay": wd}]
    if other:
        groups.append({"params": other, "lr": lr_backbone, "weight_decay": wd})
    return groups


def count_params(net):
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total, trainable