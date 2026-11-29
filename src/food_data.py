"""Input pipeline for the Sri Lankan food classifier.

Reads data/imgs_prepared with data/meta/{master.csv, splits.csv, classes.json}.
Resize policy: squash the whole image to 256x256 (no padding, no side cropping), then 224 crop.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]              # repo root (this file lives in src/)
PREP = ROOT / "data" / "imgs_prepared"
META = ROOT / "data" / "meta"
IMAGENET_MEAN = (0.485, 0.456, 0.406)                   # use with the pretrained backbones
IMAGENET_STD = (0.229, 0.224, 0.225)


def class_names():
    d = json.load(open(META / "classes.json"))
    return [d[str(i)] for i in range(len(d))]


def load_table():
    """one row per image: label, y (class index), group_id, session, style, fold, path ..."""
    t = pd.read_csv(META / "master.csv").merge(
        pd.read_csv(META / "splits.csv")[["file", "fold"]], on="file", validate="1:1")
    idx = {c: i for i, c in enumerate(class_names())}
    t["y"] = t["label"].map(idx)
    t["style"] = t["style"].fillna("")
    t["session"] = t["session"].fillna("")
    return t


def fold_split(t, k):
    """training = every fold except k, validation = fold k"""
    return t[t["fold"] != k].reset_index(drop=True), t[t["fold"] == k].reset_index(drop=True)


def train_tf(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224, pre=256):
    return T.Compose([
        T.Resize((pre, pre)),                                           # same squash as evaluation
        T.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15, fill=0),                                   # black corners on every class, so they carry no class signal
        T.ColorJitter(0.25, 0.25, 0.25, 0.02),                          # hue stays tiny: colour separates rice, milk rice, idli
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.5),    # softens the over-sharpened pittu look
        T.RandomGrayscale(0.05),
        T.ToTensor(),
        T.RandomErasing(p=0.3, scale=(0.005, 0.03), ratio=(0.7, 1.4), value=0),   # small, square-ish black boxes on every class (cutout artefact)
        T.Normalize(mean, std),
    ])


def eval_tf(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224, pre=256):
    return T.Compose([T.Resize((pre, pre)), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])


class FoodDataset(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.paths = [PREP / p for p in self.df["path"]]
        self.y = self.df["y"].to_numpy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        return self.tf(im), int(self.y[i])


def sample_weights(df):
    """image weight = class share (proportional to sqrt of class size) x within-class share (proportional to 1/sqrt(group size))"""
    df = df.reset_index(drop=True)
    b = 1 / np.sqrt(df["group_size"].to_numpy())
    q = np.sqrt(df["label"].value_counts())
    q = q / q.sum()
    w = np.zeros(len(df))
    for c, idx in df.groupby("label").indices.items():
        w[idx] = q[c] * b[idx] / b[idx].sum()
    return w / w.sum()


def train_loader(df, tf, batch_size=32, workers=0, seed=0):
    w = torch.as_tensor(sample_weights(df), dtype=torch.double)
    sampler = WeightedRandomSampler(w, num_samples=len(df), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    return DataLoader(FoodDataset(df, tf), batch_size=batch_size, sampler=sampler,
                      num_workers=workers, drop_last=True)


def eval_loader(df, tf, batch_size=64, workers=0):
    return DataLoader(FoodDataset(df, tf), batch_size=batch_size, shuffle=False, num_workers=workers)


def channel_stats(df, size=224, pre=256):
    """per-channel mean/std of the evaluation-resized images in df (no augmentation); use training images only"""
    tf = T.Compose([T.Resize((pre, pre)), T.CenterCrop(size), T.ToTensor()])
    s = torch.zeros(3, dtype=torch.double)
    s2 = torch.zeros(3, dtype=torch.double)
    n = 0
    for p in df["path"]:
        x = tf(Image.open(PREP / p).convert("RGB")).double()
        s += x.sum(dim=(1, 2))
        s2 += (x ** 2).sum(dim=(1, 2))
        n += x.shape[1] * x.shape[2]
    mean = s / n
    std = (s2 / n - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()