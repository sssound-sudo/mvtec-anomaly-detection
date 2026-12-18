"""
实验 B：特征层消融（layer2 / layer3 / layer2+layer3）

固定：
  IMG_SIZE=224, memory = coreset 1%, 打分 = max 与 top10 都看

问题：
  PatchCore 为什么要拼接两个层的特征？
  只用细的（layer2）行不行？只用粗的（layer3）行不行？
"""
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

ROOT = Path("/kaggle/input/datasets/alirezasalehy/mvtec-ad/mvtec_anomaly_detection")
CATS = ["bottle", "cable", "capsule", "metal_nut", "screw", "tile"]
IMG_SIZE = 224
SEED = 0

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
random.seed(SEED)
print("device:", device)


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        x = self.stem(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        return f2, f3


extractor = FeatureExtractor().to(device).eval()

img_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def extract_all(cat, batch=16):
    """一次前向，产出 3 种 patch 特征：layer2 / layer3 / concat"""
    paths = sorted(p for p in (ROOT / cat / "train" / "good").iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    P2, P3, PC = [], [], []
    for i in range(0, len(paths), batch):
        imgs = torch.stack([img_tf(Image.open(p).convert("RGB"))
                            for p in paths[i:i + batch]]).to(device)
        f2, f3 = extractor(imgs)
        f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        for store, feat in [(P2, f2), (P3, f3u), (PC, torch.cat([f2, f3u], dim=1))]:
            f = F.avg_pool2d(feat, 3, stride=1, padding=1)
            store.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu())
    return torch.cat(P2), torch.cat(P3), torch.cat(PC)


@torch.no_grad()
def greedy_coreset(feat, n_select, seed=0):
    feat = feat.to(device)
    N = feat.shape[0]
    n_select = min(n_select, N)
    g = torch.Generator(device="cpu").manual_seed(seed)
    first = int(torch.randint(0, N, (1,), generator=g).item())

    x2 = (feat ** 2).sum(1)
    selected = torch.empty(n_select, dtype=torch.long, device=device)
    selected[0] = first
    s = feat[first]
    min_d = x2 + (s ** 2).sum() - 2 * (feat @ s)
    min_d[first] = -1.0
    for i in range(1, n_select):
        nxt = int(torch.argmax(min_d).item())
        selected[i] = nxt
        s = feat[nxt]
        d = x2 + (s ** 2).sum() - 2 * (feat @ s)
        min_d = torch.minimum(min_d, d)
        min_d[nxt] = -1.0
    return selected.cpu()


def make_items(cat):
    test_root = ROOT / cat / "test"
    items = []
    for d in sorted(test_root.iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            items.append(dict(path=p, label=0 if d.name == "good" else 1))
    return items


@torch.no_grad()
def score_map(path, memory, mode):
    img = img_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    f2, f3 = extractor(img)
    f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    if mode == "layer2":
        feat = f2
    elif mode == "layer3":
        feat = f3u
    else:
        feat = torch.cat([f2, f3u], dim=1)
    feat = F.avg_pool2d(feat, 3, stride=1, padding=1)
    C, H, W = feat.shape[1:]
    patches = feat[0].permute(1, 2, 0).reshape(-1, C)
    d = torch.cdist(patches, memory)
    dmin = d.min(dim=1).values
    return dmin.reshape(H, W).cpu()


def eval_memory(memory, items, mode, topk=10):
    s_max, s_top, labels = [], [], []
    for it in items:
        flat = score_map(it["path"], memory, mode).flatten()
        s_max.append(float(flat.max()))
        s_top.append(float(flat.topk(min(topk, flat.numel())).values.mean()))
        labels.append(it["label"])
    return roc_auc_score(labels, s_max), roc_auc_score(labels, s_top)


print(f"\n{'类别':<12}{'L2-max':>9}{'L3-max':>9}{'Cat-max':>9}"
      f"{'L2-top10':>11}{'L3-top10':>11}{'Cat-top10':>11}")
print("-" * 72)

rows = []
for cat in CATS:
    t0 = time.time()
    P2, P3, PC = extract_all(cat)
    items = make_items(cat)

    res = {}
    for mode, patches in [("layer2", P2), ("layer3", P3), ("concat", PC)]:
        n1 = max(1, int(0.01 * len(patches)))
        idx = greedy_coreset(patches, n1)
        mem = patches[idx].to(device)
        res[mode] = eval_memory(mem, items, mode)

    print(f"{cat:<12}{res['layer2'][0]:>9.4f}{res['layer3'][0]:>9.4f}{res['concat'][0]:>9.4f}"
          f"{res['layer2'][1]:>11.4f}{res['layer3'][1]:>11.4f}{res['concat'][1]:>11.4f}"
          f"   ({time.time()-t0:.0f}s)")
    rows.append(dict(cat=cat, **{f"{m}_{k}": v for m, (a, b) in res.items()
                                  for k, v in [("max", a), ("top10", b)]}))

print("-" * 72)
mean = lambda key: np.mean([r[key] for r in rows])
print(f"{'平均':<12}{mean('layer2_max'):>9.4f}{mean('layer3_max'):>9.4f}{mean('concat_max'):>9.4f}"
      f"{mean('layer2_top10'):>11.4f}{mean('layer3_top10'):>11.4f}{mean('concat_top10'):>11.4f}")
