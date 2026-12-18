"""
PatchCore 最小版 —— MVTec AD / bottle

流程：
  1) WideResNet-50-2（ImageNet 预训练，不训练）提 layer2 + layer3 特征
  2) 正常图 patch 特征 → 随机选 5000 个 → memory bank
  3) 测试图每个 patch 找最近邻 → 距离 = 异常分数
  4) I-AUROC（图像级）/ P-AUROC（像素级）+ 热力图

在 Kaggle 里跑（需要 Internet 下载 ImageNet 权重）：
  Settings → Internet → On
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

# ---------------- 配置 ----------------
ROOT = Path("/kaggle/input/datasets/alirezasalehy/mvtec-ad/mvtec_anomaly_detection")
CAT = "bottle"          # 先跑一类
IMG_SIZE = 224
MEMORY_SIZE = 5000      # 记忆库随机选 5000 个 patch（最小版）
SEED = 0
OUT = Path("/kaggle/working/patchcore_out")

torch.manual_seed(SEED)
random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")


# ---------- 1. 特征提取器 ----------
class FeatureExtractor(nn.Module):
    """WideResNet-50-2 → layer2 (512ch) + layer3 (1024ch)"""

    def __init__(self):
        super().__init__()
        m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        for p in self.parameters():
            p.requires_grad_(False)     # 不训练

    def forward(self, x):
        x = self.stem(x)
        f2 = self.layer2(x)             # (B, 512, 28, 28)
        f3 = self.layer3(f2)            # (B, 1024, 14, 14)
        return f2, f3


extractor = FeatureExtractor().to(device).eval()
print("特征提取器就绪")


# ---------- 2. 变换 ----------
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
    """imgs: (B,3,224,224) → (B, 1536, H', W')"""
    f2, f3 = extractor(imgs)
    f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    feat = torch.cat([f2, f3], dim=1)              # (B, 1536, 28, 28)
    feat = F.avg_pool2d(feat, 3, stride=1, padding=1)   # 局部邻域聚合
    return feat


# ---------- 3. 训练：建 memory bank（只用正常图）----------
train_dir = ROOT / CAT / "train" / "good"
train_paths = sorted(p for p in train_dir.iterdir()
                     if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
print("train images:", len(train_paths))

BATCH = 16
all_patches = []
t0 = time.time()
for i in range(0, len(train_paths), BATCH):
    imgs = torch.stack([img_tf(Image.open(p).convert("RGB"))
                        for p in train_paths[i:i + BATCH]]).to(device)
    feat = features_of(imgs)                                    # (B, C, 28, 28)
    patches = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])  # (B*784, 1536)
    all_patches.append(patches.cpu())
all_patches = torch.cat(all_patches, dim=0)
print("train patches:", tuple(all_patches.shape), f"({time.time()-t0:.1f}s)")

if MEMORY_SIZE < len(all_patches):
    idx = torch.randperm(len(all_patches))[:MEMORY_SIZE]
    memory = all_patches[idx]
else:
    memory = all_patches
memory = memory.to(device)
print("memory bank:", tuple(memory.shape))


# ---------- 4. 测试集 ----------
test_root = ROOT / CAT / "test"
gt_root = ROOT / CAT / "ground_truth"

test_items = []
for d in sorted(test_root.iterdir()):
    if not d.is_dir():
        continue
    for p in sorted(d.glob("*")):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        label = 0 if d.name == "good" else 1
        m = (gt_root / d.name / f"{p.stem}_mask.png") if label == 1 else None
        test_items.append(dict(path=p, label=label, mask=m, defect=d.name))

print("test items:", len(test_items),
      "| 正常:", sum(1 for t in test_items if t["label"] == 0),
      "| 异常:", sum(1 for t in test_items if t["label"] == 1))


@torch.no_grad()
def score_image(path):
    """单张测试图 → (28×28 距离图, 图级异常分数)"""
    img = img_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    feat = features_of(img)                      # (1, 1536, 28, 28)
    C, H, W = feat.shape[1:]
    patches = feat[0].permute(1, 2, 0).reshape(-1, C)   # (784, 1536)
    d = torch.cdist(patches, memory)                    # (784, 5000)
    dmin = d.min(dim=1).values                          # (784,)
    dmap = dmin.reshape(H, W)                           # (28, 28)
    return dmap.cpu(), float(dmin.max())


# ---------- 5. 评估 ----------
img_scores, img_labels = [], []
pix_scores, pix_labels = [], []
abnormal_results = []

t0 = time.time()
for it in test_items:
    dmap, score = score_image(it["path"])
    img_scores.append(score)
    img_labels.append(it["label"])

    hm = F.interpolate(dmap[None, None], size=(IMG_SIZE, IMG_SIZE),
                       mode="bilinear", align_corners=False)[0, 0]
    if it["mask"] is not None and Path(it["mask"]).exists():
        mask = mask_tf(Image.open(it["mask"]).convert("L"))[0] > 0.5
    else:
        mask = torch.zeros(IMG_SIZE, IMG_SIZE, dtype=torch.bool)
    pix_scores.append(hm.flatten().numpy())
    pix_labels.append(mask.flatten().numpy())

    if it["label"] == 1:
        abnormal_results.append((it, hm.clone(), score))

print(f"scoring done ({time.time()-t0:.1f}s)")

i_auc = roc_auc_score(img_labels, img_scores)
p_auc = roc_auc_score(np.concatenate(pix_labels), np.concatenate(pix_scores))
print("\n" + "=" * 50)
print(f"I-AUROC = {i_auc:.4f}   （图像级：正常/异常能不能分开）")
print(f"P-AUROC = {p_auc:.4f}   （像素级：缺陷定位准不准）")
print("=" * 50)


# ---------- 6. 可视化：异常得分最高的 2 张 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_vis(it, hm, score, out_path):
    img = Image.open(it["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32) / 255.0
    h = hm.numpy()
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    cmap = plt.get_cmap("jet")
    heat = cmap(h)[..., :3]
    overlay = 0.55 * arr + 0.45 * heat

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(arr); axes[0].set_title("原图"); axes[0].axis("off")
    axes[1].imshow(h, cmap="jet"); axes[1].set_title("异常热力图"); axes[1].axis("off")
    axes[2].imshow(overlay); axes[2].set_title(f"叠加 (score={score:.3f})"); axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=80)
    plt.close(fig)


abnormal_results.sort(key=lambda x: -x[2])
OUT.mkdir(parents=True, exist_ok=True)
for k, (it, hm, score) in enumerate(abnormal_results[:2]):
    p = OUT / f"vis_{k}.png"
    save_vis(it, hm, score, p)
    print("保存:", p)
