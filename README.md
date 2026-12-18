# MVTec AD 工业异常检测 · PatchCore 复现

> 只用**正常样本**训练的工业表面缺陷异常检测：图像级异常判定 + 像素级缺陷定位

**6 类平均 I-AUROC = 0.9876 ｜ P-AUROC = 0.9748**（PatchCore 论文这 6 类均值 ≈ 0.99）

---

## 一、这是什么

**任务**：MVTec AD 异常检测（无监督）

| | 有监督检测（YOLO）| **异常检测（本项目）** |
|---|---|---|
| 训练数据 | 标注好的缺陷图 | **只有正常图** |
| 学什么 | "缺陷长什么样" | **"正常长什么样"** |
| 能发现 | 只认学过的类别 | **没见过的缺陷** |
| 输出 | 框 + 类别 | 异常分数 + 热力图 |

**为什么工业界需要它**：缺陷样本极少、缺陷类型无穷 → 只拍正常品即可训练。

---

## 二、结果

### 主结果（最终配置：concat 特征 + coreset 1% + top-10 打分 + 224 输入）

| 类别 | I-AUROC（图像级）| P-AUROC（像素级）| 测试图数 |
|---|---|---|---|
| bottle | 1.0000 | 0.9849 | 83 |
| cable | 0.9968 | 0.9844 | 150 |
| capsule | 0.9769 | 0.9826 | 132 |
| metal_nut | 0.9971 | 0.9829 | 115 |
| **screw** | **0.9549** | 0.9595 | 160 |
| tile | 1.0000 | 0.9544 | 117 |
| **平均** | **0.9876** | **0.9748** | |

> 对比 PatchCore 论文（这 6 类 I-AUROC 均值 ≈ 0.99，screw ≈ 0.96）→ 基本复现。

### 消融实验

**① 记忆库构建方式（核心）**

| 方法 | 平均 I-AUROC | 说明 |
|---|---|---|
| random 1% | 0.8686 | 随机选 1% patch |
| **coreset 1%** | **0.9820** | 贪心 coreset（**+11.3 点**）|
| random 5000（≈3%）| 0.8905 | 随机选 5000 个 |
| coreset 1% + top-10 打分 | **0.9876** | 最终配置 |

> **关键发现**：coreset 1%（约 1600~2500 个）> random 5000 个（约 3%）→ **质量 > 数量**
> screw 类提升最大：0.5526 → 0.9338（**+38 点**）

**② 特征层选择**

| 特征 | 通道 | 平均 I-AUROC（top-10）|
|---|---|---|
| layer2 only（细 28×28）| 512 | 0.9854 |
| layer3 only（粗 14×14）| 1024 | 0.9829 |
| **layer2 + layer3 拼接** | 1536 | **0.9876** |

> 拼接最优但收益不大（+0.22）；细特征 > 粗特征（多数缺陷是小目标）

**③ 图像级打分方式**

| 打分 | 平均 I-AUROC |
|---|---|
| max patch 距离 | 0.9820 |
| **top-10 平均** | **0.9876** |

---

## 三、方法（PatchCore，CVPR 2022）

```
训练（只用正常图）
  正常图 → WideResNet-50-2（ImageNet 预训练，不训练）
        → layer2 (512) + layer3 (1024) 上采样对齐 → 拼接 (1536)
        → 局部邻域平均 (avg_pool 3×3) → 每位置一个 patch 特征
        → greedy coreset 采样（1%）→ memory bank

测试
  测试图 → 同特征 → 每个 patch 找 memory bank 最近邻
        → 最近邻距离 = 该 patch 的异常分数
        → 距离图 (28×28) → 上采样 = 异常热力图
        → 图级分数 = top-10 patch 距离均值
```

### 关键实现

| 步骤 | 做法 |
|---|---|
| 特征 | `wide_resnet50_2`（torchvision ImageNet1K_V1），不训练 |
| 多尺度 | layer3 双线性上采样到 layer2 尺寸后拼接 |
| 局部聚合 | `F.avg_pool2d(feat, 3, stride=1, padding=1)` |
| coreset | 贪心：每次选离已选集合最远的点（`x2 + s² - 2·x@s`，选过置 -1）|
| 最近邻 | `torch.cdist(patches, memory).min(1)` |
| 图级分数 | top-10 patch 距离均值 |
| 像素级 | 距离图上采样回 224，与 GT mask 比 AUROC |

---

## 四、热力图解读

| 图 | 现象 | 解读 |
|---|---|---|
| screw 异常（最高分 2.674）| 红色集中在螺丝中段缺陷 | ✅ 定位准 |
| screw 正常（最高分 2.162）| 热力图弥散在背景/边缘 | 模型"没把握"→ 分数接近异常 → **误报风险** |
| capsule 异常（3.992）| 红色集中在胶囊左端凹陷 | ✅ 定位准 |

### screw · 异常（最高分 2.674）

![screw abnormal](figures/heatmap_screw_abnormal.png)

### screw · 正常（最高分 2.162）

![screw normal highest](figures/heatmap_screw_normal_high.png)

### capsule · 异常（3.992）

![capsule abnormal](figures/heatmap_capsule_abnormal.png)

**screw I-AUROC 偏低的原因**：正常螺丝的螺纹/边缘也会给出较高分，与异常分数接近。

---

## 五、复现

```bash
pip install -r requirements.txt

# 在 Kaggle Notebook 里：
#   Add Input → MVTec AD（alirezasalehy/mvtec-ad）
#   Settings → Internet → On（下载 WideResNet 权重 ~132MB）
python evaluate.py                 # 最终配置：6 类 → I-AUROC/P-AUROC + 热力图
python ablation_coreset.py         # 消融 1：coreset vs random
python ablation_layers.py          # 消融 2：特征层
```

---

## 六、文件

| 文件 | 说明 |
|---|---|
| `patchcore_minimal.py` | 最小版（随机 5000 记忆库，基线）|
| `evaluate.py` | 最终配置评估 + 热力图 |
| `ablation_coreset.py` | 消融 1：coreset vs random + 打分方式 |
| `ablation_layers.py` | 消融 2：特征层（layer2 / layer3 / concat）|
| `figures/` | 热力图 |

---

## 七、局限

| 局限 | 说明 |
|---|---|
| 只跑 6/15 类 | 其余 9 类未评估 |
| 无 reweighting | PatchCore 论文还有 anomaly score reweighting 未实现 |
| 分辨率固定 224 | 未做分辨率消融（screw/capsule 小缺陷可能受益）|
| 只用 I-AUROC / P-AUROC | 未算 PRO、F1-max |
| 未与 PaDiM 等对比 | 只有内部消融 |

---

## 八、参考

- Roth et al., **Towards Total Recall in Industrial Anomaly Detection**, CVPR 2022（PatchCore）
- Bergmann et al., **MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection**, CVPR 2019
