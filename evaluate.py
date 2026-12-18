"""
最终配置评估 + 可视化

配置：layer2+layer3 concat ｜ coreset 1% ｜ top10 打分 ｜ IMG_SIZE=224

输出：
  · 每类 I-AUROC / P-AUROC 表
  · 热力图（正常 vs 异常）
  · 失败样例（误判）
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
OUT = Path("/kaggle/working/patchcore_final")
OUT.mkdir(parents=True, exist_ok=True)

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
mask_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


@torch.no_grad()
def features_of(imgs):
    """concat 特征 → patch (B, 1536, 28, 28)"""
    f2, f3 = extractor(imgs)
    f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    feat = torch.cat([f2, f3u], dim=1)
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
    test_root, gt_root = ROOT / cat / "test", ROOT / cat / "ground_truth"
    items = []
    for d in sorted(test_root.iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            label = 0 if d.name == "good" else 1
            m = None
            if label == 1:
                for cand in [gt_root / d.name / f"{p.stem}_mask.png",
                             gt_root / d.name / f"{p.stem}.png"]:
                    if cand.exists():
                        m = cand
                        break
            items.append(dict(path=p, label=label, mask=m, defect=d.name))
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


# ================== 主循环 ==================
print(f"\n{'类别':<12}{'I-AUROC':>10}{'P-AUROC':>10}{'n_test':>8}")
print("-" * 42)

summary = []
per_class = {}

for cat in CATS:
    t0 = time.time()
    patches = extract_train_patches(cat)
    n1 = max(1, int(0.01 * len(patches)))
    memory = patches[greedy_coreset(patches, n1)].to(device)

    items = make_items(cat)
    img_scores, img_labels = [], []
    pix_scores, pix_labels = [], []
    records = []

    for it in items:
        dmap = score_map(it["path"], memory)
        flat = dmap.flatten()
        score = float(flat.topk(min(10, flat.numel())).values.mean())
        img_scores.append(score)
        img_labels.append(it["label"])

        hm = F.interpolate(dmap[None, None], size=(IMG_SIZE, IMG_SIZE),
                           mode="bilinear", align_corners=False)[0, 0]
        if it["mask"] is not None:
            mask = mask_tf(Image.open(it["mask"]).convert("L"))[0] > 0.5
        else:
            mask = torch.zeros(IMG_SIZE, IMG_SIZE, dtype=torch.bool)
        pix_scores.append(hm.flatten().numpy())
        pix_labels.append(mask.flatten().numpy())
        records.append(dict(item=it, dmap=dmap, hm=hm, score=score))

    i_auc = roc_auc_score(img_labels, img_scores)
    p_auc = roc_auc_score(np.concatenate(pix_labels), np.concatenate(pix_scores))
    print(f"{cat:<12}{i_auc:>10.4f}{p_auc:>10.4f}{len(items):>8}   ({time.time()-t0:.0f}s)")
    summary.append((cat, i_auc, p_auc))
    per_class[cat] = records

print("-" * 42)
print(f"{'平均':<12}{np.mean([s[1] for s in summary]):>10.4f}"
      f"{np.mean([s[2] for s in summary]):>10.4f}")

# ================== 热力图 & 失败样例 ==================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_vis(record, out_path, title=""):
    it = record["item"]
    img = Image.open(it["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32) / 255.0
    h = record["hm"].numpy()
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    heat = plt.get_cmap("jet")(h)[..., :3]
    overlay = 0.55 * arr + 0.45 * heat

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(arr); axes[0].set_title("original"); axes[0].axis("off")
    axes[1].imshow(h, cmap="jet"); axes[1].set_title("anomaly map"); axes[1].axis("off")
    axes[2].imshow(overlay); axes[2].set_title(f"overlay  score={record['score']:.3f}")
    axes[2].axis("off")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=80)
    plt.close(fig)


# 每类挑：1 张异常（分数最高） + 1 张正常（分数最高，容易误报）
for cat in ["screw", "capsule"]:
    recs = per_class[cat]
    ab = [r for r in recs if r["item"]["label"] == 1]
    nm = [r for r in recs if r["item"]["label"] == 0]
    if ab:
        ab.sort(key=lambda r: -r["score"])
        save_vis(ab[0], OUT / f"{cat}_abnormal.png", f"{cat} - abnormal")
        save_vis(ab[-1], OUT / f"{cat}_abnormal_low.png", f"{cat} - abnormal (lowest score)")
    if nm:
        nm.sort(key=lambda r: -r["score"])
        save_vis(nm[0], OUT / f"{cat}_normal_high.png", f"{cat} - normal (highest score)")

print("\n热力图已保存:", OUT)
