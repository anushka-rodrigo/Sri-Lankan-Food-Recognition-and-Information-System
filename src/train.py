"""Training harness for the Sri Lankan food classifier (torchvision backbones)."""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import f1_score
import math
from torch.utils.data import DataLoader, WeightedRandomSampler

import food_data as fd

RESULTS = fd.ROOT / "results"
NUM_CLASSES = 9
MODELS = ("efficientnet_b0", "resnet50", "mobilenet_v3_large")
REGIMES = ("frozen", "partial", "full")

class ScratchCNN(nn.Module):
    """Blocks of (conv 3x3 -> BatchNorm -> ReLU) x n followed by max-pool, then global average pooling,
    dropout and a 9-way linear layer, trained from random weights (no pretraining).
    v1: widths (32,64,128,256), convs (1,1,1,1)   -> 0.39M parameters, receptive field about 46 px
    v2: widths (32,64,128,256,256), convs (1,2,2,2,2) -> about 2.35M parameters, much larger receptive field"""
    def __init__(self, num_classes=NUM_CLASSES, widths=(32, 64, 128, 256), convs=(1, 1, 1, 1), dropout=0.3):
        super().__init__()
        layers, cin = [], 3
        for w, n in zip(widths, convs):
            for _ in range(n):
                layers += [nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
                cin = w
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(self.features(x)), 1))
    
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
    elif name == "scratch_cnn":
        net = ScratchCNN(num_classes)
        head, container, blocks = net.classifier[1], net.classifier, [net.features]
    elif name == "scratch_cnn_v2":      # v2: 5 blocks, two convs in blocks 2-5, about 2.35M parameters
        net = ScratchCNN(num_classes, widths=(32, 64, 128, 256, 256), convs=(1, 2, 2, 2, 2))
        head, container, blocks = net.classifier[1], net.classifier, [net.features]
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

def make_loaders(tr_df, va_df, batch_size=32, workers=0, seed=0, mean=fd.IMAGENET_MEAN, std=fd.IMAGENET_STD):
    """same sampler and transforms as food_data, plus persistent workers (no respawn every epoch on Windows)"""
    w = torch.as_tensor(fd.sample_weights(tr_df), dtype=torch.double)
    sampler = WeightedRandomSampler(w, num_samples=len(tr_df), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    train_dl = DataLoader(fd.FoodDataset(tr_df, fd.train_tf(mean, std)), batch_size=batch_size,
                          sampler=sampler, drop_last=True, **kw)
    val_dl = DataLoader(fd.FoodDataset(va_df, fd.eval_tf(mean, std)), batch_size=64, shuffle=False, **kw)
    return train_dl, val_dl


@torch.no_grad()
def evaluate(net, loader, dev):
    """loss, accuracy and macro-F1 on one loader, plus the class probabilities of every image"""
    net.eval()
    loss_sum, ys, probs = 0.0, [], []
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out = net(x)
        out = out.float()
        loss_sum += nn.functional.cross_entropy(out, y, reduction="sum").item()
        probs.append(out.softmax(1).cpu()); ys.append(y.cpu())
    probs, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    pred = probs.argmax(1)
    m = dict(loss=loss_sum / len(y), acc=float((pred == y).mean()), f1=float(f1_score(y, pred, average="macro")))
    return m, probs

def train_one(model, regime, fold, epochs=25, batch_size=32, lr_head=1e-3, lr_backbone=1e-4, wd=1e-4,
              smoothing=0.1, warmup=2, workers=0, seed=0, tag="", out_root=RESULTS, save_weights=False):
    """Train one model/regime on every fold except `fold`, test on `fold`, save results/<model>_<regime>[_tag]/fold<k>/.
    The epoch count is fixed: the final epoch is reported, never the best one (that would leak the held-out fold)."""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = fd.class_names()
    tr_df, va_df = fd.fold_split(fd.load_table(), fold)
    mean, std = fd.IMAGENET_MEAN, fd.IMAGENET_STD
    if model.startswith("scratch_cnn"):          # no pretrained statistics: use this fold's training-set statistics
        ns = json.load(open(fd.META / "norm_stats.json"))[str(fold)]
        mean, std = ns["mean"], ns["std"]
    train_dl, val_dl = make_loaders(tr_df, va_df, batch_size, workers, seed, mean, std)
    
    net, info = build_model(model, regime)
    net.to(dev)
    opt = torch.optim.AdamW(param_groups(net, info, lr_head, lr_backbone, wd))
    total, warm = epochs * len(train_dl), warmup * len(train_dl)

    def factor(step):                       # linear warm-up, then cosine decay to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)

    run = f"{model}_{regime}" + (f"_{tag}" if tag else "")
    out = Path(out_root) / run / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    history, t_start = [], time.time()
    for ep in range(1, epochs + 1):
        enter_train_mode(net, info)
        t0 = time.time(); loss_sum = correct = n = 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                logits = net(x)
            loss = nn.functional.cross_entropy(logits.float(), y, label_smoothing=smoothing)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        m, probs = evaluate(net, val_dl, dev)
        h = dict(epoch=ep, train_loss=loss_sum / n, train_acc=correct / n, val_loss=m["loss"],
                 val_acc=m["acc"], val_f1=m["f1"], lr_head=opt.param_groups[0]["lr"], seconds=time.time() - t0)
        history.append(h)
        print(f"{run} fold{fold} ep {ep:02d}/{epochs} | train loss {h['train_loss']:.3f} acc {h['train_acc']:.3f} | "
              f"val loss {h['val_loss']:.3f} acc {h['val_acc']:.3f} f1 {h['val_f1']:.3f} | {h['seconds']:.1f}s")

    oof = pd.DataFrame({"file": va_df["file"], "label": va_df["label"], "pred": [names[i] for i in probs.argmax(1)]})
    for i, c in enumerate(names):
        oof[f"p_{c}"] = probs[:, i]
    oof["fold"] = fold
    oof.to_csv(out / "oof.csv", index=False)
    json.dump(history, open(out / "history.json", "w"), indent=1)
    tot, trn = count_params(net)
    cfg = dict(model=model, regime=regime, fold=fold, epochs=epochs, batch_size=batch_size, lr_head=lr_head,
               lr_backbone=lr_backbone, weight_decay=wd, label_smoothing=smoothing, warmup_epochs=warmup,
               workers=workers, seed=seed, params_total=tot, params_trainable=trn, final=history[-1],
               norm_mean=list(mean), norm_std=list(std),
               total_seconds=time.time() - t_start, torch=torch.__version__,
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    if save_weights:
        torch.save(net.state_dict(), out / "model.pt")
    del net, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return dict(history=history, final=history[-1], out=str(out))

def train_final(model, regime, epochs=25, batch_size=32, lr_head=1e-3, lr_backbone=1e-3, wd=1e-4,
                smoothing=0.1, warmup=2, workers=4, seed=0, out_dir=None):
    """Train on ALL images (no held-out fold) with the settings fixed by cross-validation, and save the weights for the app."""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = fd.load_table()
    train_dl, _ = make_loaders(t, t.iloc[:1], batch_size, workers, seed)      # the second (validation) loader is not used
    net, info = build_model(model, regime)
    net.to(dev)
    opt = torch.optim.AdamW(param_groups(net, info, lr_head, lr_backbone, wd))
    total, warm = epochs * len(train_dl), warmup * len(train_dl)

    def factor(step):                       # linear warm-up, then cosine decay to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)

    out = Path(out_dir) if out_dir else fd.ROOT / "models" / f"{model}_{regime}"
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for ep in range(1, epochs + 1):
        enter_train_mode(net, info)
        loss_sum = correct = n = 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                logits = net(x)
            loss = nn.functional.cross_entropy(logits.float(), y, label_smoothing=smoothing)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        print(f"{model}_{regime} final model ep {ep:02d}/{epochs} | train loss {loss_sum / n:.3f} acc {correct / n:.3f}")

    torch.save(net.state_dict(), out / "model.pt")
    cfg = dict(model=model, regime=regime, trained_on="all images", n_images=len(t), epochs=epochs,
               batch_size=batch_size, lr_head=lr_head, lr_backbone=lr_backbone, weight_decay=wd,
               label_smoothing=smoothing, warmup_epochs=warmup, workers=workers, seed=seed,
               norm_mean=list(fd.IMAGENET_MEAN), norm_std=list(fd.IMAGENET_STD), classes=fd.class_names(),
               final_train_loss=loss_sum / n, final_train_acc=correct / n, total_seconds=time.time() - t_start,
               torch=torch.__version__, device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    return str(out)