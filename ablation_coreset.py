"""
实验 A：coreset vs 随机采样 + 图像级打分方式

对 6 类分别比较：
  memory 构建方式： random(1%) / coreset(1%) / random(5000 基线)
  图像级打分：     max patch 距离 / top-10 平均

输出每类的 I-AUROC 对比表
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


# ---------------- 特征提取 ----------------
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
def features_of(imgs):
    f2, f3 = extractor(imgs)
    f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    feat = torch.cat([f2, f3], dim=1)
    feat = F.avg_pool2d(feat, 3, stride=1, padding=1)
    return feat


@torch.no_grad()
def extract_train_patches(cat, batch=16):
    paths = sorted(p for p in (ROOT / cat / "train" / "good").iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    out = []
    for i in range(0, len(paths), batch):
        imgs = torch.stack([img_tf(Image.open(p).convert("RGB"))
                            for p in paths[i:i + batch]]).to(device)
        feat = features_of(imgs)
        out.append(feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1]).cpu())
    return torch.cat(out, dim=0)


# ---------------- coreset ----------------
@torch.no_grad()
def greedy_coreset(feat, n_select, seed=0):
    """贪心 coreset：每次选"离已选集合最远"的点（= 最缺代表性的）"""
    feat = feat.to(device)
    N = feat.shape[0]
    n_select = min(n_select, N)
    g = torch.Generator(device="cpu").manual_seed(seed)
    first = int(torch.randint(0, N, (1,), generator=g).item())

    x2 = (feat ** 2).sum(1)                 # ||x||²
    selected = torch.empty(n_select, dtype=torch.long, device=device)
    selected[0] = first
    s = feat[first]
    min_d = x2 + (s ** 2).sum() - 2 * (feat @ s)   # 到已选集合的最小平方距离
    min_d[first] = -1.0

    for i in range(1, n_select):
        nxt = int(torch.argmax(min_d).item())
        selected[i] = nxt
        s = feat[nxt]
        d = x2 + (s ** 2).sum() - 2 * (feat @ s)
        min_d = torch.minimum(min_d, d)
        min_d[nxt] = -1.0

    return selected.cpu()


# ---------------- 测试集 & 评估 ----------------
def make_items(cat):
    test_root, gt_root = ROOT / cat / "test", ROOT / cat / "ground_truth"
    items = []
    for d in sorted(test_root.iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            label = 0 if d.name == "good" else 1
            items.append(dict(path=p, label=label, defect=d.name))
    return items


@torch.no_grad()
def score_map(path, memory):
    img = img_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    feat = features_of(img)
    C, H, W = feat.shape[1:]
    patches = feat[0].permute(1, 2, 0).reshape(-1, C)
    d = torch.cdist(patches, memory)
    dmin = d.min(dim=1).values
    return dmin.reshape(H, W).cpu()


def eval_memory(memory, items, topk=10):
    """返回 (I-AUROC_max, I-AUROC_topk)"""
    s_max, s_top, labels = [], [], []
    for it in items:
        dmap = score_map(it["path"], memory)      # (28,28)
        flat = dmap.flatten()
        s_max.append(float(flat.max()))
        k = min(topk, flat.numel())
        s_top.append(float(flat.topk(k).values.mean()))
        labels.append(it["label"])
    return roc_auc_score(labels, s_max), roc_auc_score(labels, s_top)


# ================== 主循环 ==================
print(f"\n{'类别':<12}{'rand1%':>9}{'core1%':>9}{'rand5000':>10}{'core-top10':>11}")
print("-" * 55)

rows = []
for cat in CATS:
    t0 = time.time()
    patches = extract_train_patches(cat)
    N = len(patches)
    n1 = max(1, int(0.01 * N))
    items = make_items(cat)

    g = torch.Generator().manual_seed(SEED)
    rand_idx = torch.randperm(N, generator=g)[:n1]
    mem_rand = patches[rand_idx].to(device)

    core_idx = greedy_coreset(patches, n1)
    mem_core = patches[core_idx].to(device)

    mem_5000 = patches[torch.randperm(N, generator=g)[:5000]].to(device)

    a_max, a_top = eval_memory(mem_rand, items)
    b_max, b_top = eval_memory(mem_core, items)
    c_max, c_top = eval_memory(mem_5000, items)

    print(f"{cat:<12}{a_max:>9.4f}{b_max:>9.4f}{c_max:>10.4f}{b_top:>11.4f}"
          f"   ({time.time()-t0:.0f}s)")
    rows.append(dict(cat=cat, rand1=a_max, core1=b_max, rand5000=c_max,
                     core1_top10=b_top, rand1_top10=a_top, rand5000_top10=c_top))

print("-" * 55)
print(f"{'平均':<12}{np.mean([r['rand1'] for r in rows]):>9.4f}"
      f"{np.mean([r['core1'] for r in rows]):>9.4f}"
      f"{np.mean([r['rand5000'] for r in rows]):>10.4f}"
      f"{np.mean([r['core1_top10'] for r in rows]):>11.4f}")

print("\n=== 打分方式对比（I-AUROC）===")
print(f"{'类别':<12}{'core1-max':>11}{'core1-top10':>13}{'rand5000-max':>14}{'rand5000-top10':>16}")
for r in rows:
    print(f"{r['cat']:<12}{r['core1']:>11.4f}{r['core1_top10']:>13.4f}"
          f"{r['rand5000']:>14.4f}{r['rand5000_top10']:>16.4f}")
