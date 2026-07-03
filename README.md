# CSIG Real-IAD Variety Industrial Anomaly Detection

基于 DINOv2 PatchCore 与分数感知掩码校准的工业异常检测项目。项目面向第七届 CSIG 图像图形技术挑战赛复杂工业场景异常检测任务，研究多类别、多视角、无监督工业异常检测中的图像级异常分类与像素级异常分割。

## 课程设计说明

本仓库用于课程设计公开展示与源代码提交，项目题目来自天池平台真实算法竞赛，且核心方案使用深度学习视觉基础模型完成，符合“必须使用深度学习方法”的课程要求。

| 项目 | 内容 |
|---|---|
| 课程设计题目 | 基于深度学习的复杂工业场景异常检测 |
| 竞赛平台 | 天池 Tianchi |
| 参加比赛 | 第七届 CSIG 图像图形技术挑战赛 - 复杂工业场景异常检测 |
| 比赛入口 | https://tianchi.aliyun.com/competition/entrance/532482 |
| 数据集 | Real-IAD Variety 工业异常检测数据集 |
| 核心任务 | 图像级异常分类、像素级异常分割、多视角工业缺陷检测 |
| 深度学习方法 | DINOv2 ViT 特征提取 + PatchCore-style memory bank + mask 校准 |
| 当前最好成绩 | 76.7810419020951 |
| 当前排名 | 71 / 331 |

## 成绩

| 榜单 | 最佳成绩 | 排名 | 最佳提交 |
|---|---:|---:|---|
| Tianchi / CSIG A 榜 | **76.7810419020951** | **71 / 331** | `submission_softgate_zb010_fa035.zip` |

最终有效方案：

```text
DINOv2 PatchCore masks
+ historical best image-level scores
+ score-aware soft gate mask calibration
```

## 项目亮点

- 使用 DINOv2 ViT patch token 构建 PatchCore-style 正常特征记忆库。
- 按类别和 5 个相机视角分别建模，降低多类别、多视角特征混淆。
- 将图像级分数与像素级 mask 分离优化，避免新模型 image score 不稳定导致整体掉分。
- 提出并验证 score-aware soft gate：根据样本异常分数抑制低置信样本 mask 的假阳性。
- 系统记录了 DINOv2、INP-Former、EfficientAD、Dinomaly2、pixel gamma、spatial baseline 等路线的实验结果和失败原因。

## 方法概览

### 1. DINOv2 PatchCore

训练阶段只使用正常样本。对每个类别 `c` 和视角 `v`，提取 DINOv2 patch token 并构建 memory bank：

```text
M_{c,v} = { f(x_i^v) | x_i is a normal training image of class c }
```

测试阶段，每个 patch 的异常距离由其到正常 memory bank 的最近邻距离给出：

```text
d(p) = 2 - 2 * max cosine(f(p), m),  m in M_{c,v}
```

距离图上采样为 `448x448` 灰度异常热力图。

### 2. Score / Mask 分离

最终提交中：

- `submission.csv` 使用历史最稳定的 image-level score。
- `predicted_masks/` 使用 DINOv2 PatchCore mask。

这样可以分别优化分类与分割两个子目标。

### 3. Score-aware Soft Gate

对每个样本，根据异常分数 `s` 计算 mask 权重：

```text
w(s) = 0,                                          s <= zero_below
w(s) = ((s - zero_below) / (full_above - zero_below))^gamma,
                                                zero_below < s < full_above
w(s) = 1,                                          s >= full_above

mask_final = w(s) * mask_raw
```

最佳参数：

```text
zero_below = 0.10
full_above = 0.35
gamma = 1.0
```

## 关键实验结果

| 方案 | A 榜分数 | 结论 |
|---|---:|---|
| DINOv2 PatchCore + soft gate `zb010/fa035` | **76.7810** | 最终最佳。 |
| Pixel gamma `pgamma=2.0` | 76.7798 | 接近但未超越，说明低亮度区域仍包含有效召回。 |
| Gentle gate `gamma=0.8` | 76.7545 | 轻微放松未提升。 |
| Stronger gate `zb020/fa045` | 76.5570 | 过强抑制损害召回。 |
| Old low-gate baseline | 74.4471 | 被 soft gate 明显超过。 |
| Score-only old DINOv2 | 74.3858 | 图像级排序较稳，mask 是主要瓶颈。 |
| Dinomaly2 naked candidate | 66.3601 | image score 不稳定，不适合直接提交。 |
| INP-Former 768px + spatial baseline | 65.0096 | 无标签指标误导，真实召回被过度压低。 |
| DINOv2 global mask `b05/s15` | 64.8939 | mask 过亮/过密，像素级假阳性高。 |

## 目录结构

```text
.
├── code/
│   ├── dinov2_patchcore.py              # DINOv2 PatchCore 主流程
│   ├── score_mask_fusion.py             # image score 与 mask 分离融合
│   ├── soft_gate_masks.py               # score-aware soft gate 后处理
│   ├── validate_submission.py           # Tianchi 提交包格式校验
│   ├── inpformer_spatial_baseline.py    # INP-Former 空间基线实验
│   ├── efficientad_csig_candidate.py    # EfficientAD 对比实验
│   └── dinomaly2/                       # Dinomaly2 适配实验
├── scripts/
│   ├── run_aboard_dinov2_5090_candidate.sh
│   ├── run_aboard_dinov2_768_candidate.sh
│   ├── run_aboard_inpformer_h800.sh
│   └── run_aboard_efficientad_candidate.sh
├── configs/
│   ├── dinov2_class_weights_template.json
│   └── dinov2_view_weights_uniform.json
├── tests/
│   └── test_*.py
├── docs/
│   ├── CSIG_IAD_课程设计报告_20260703.md
│   └── CSIG_IAD_Aboard_Final_Handoff_20260703.md
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

DINOv2 / EfficientAD / Dinomaly 系列实验还需要对应的 PyTorch、CUDA 与第三方模型依赖。建议在云 GPU 环境中运行完整候选。

### 2. 准备数据

由于比赛数据和提交包较大，且受赛事协议约束，本仓库不包含数据集、模型输出或提交 zip。请将数据解压为类似结构：

```text
data/extracted/
├── Train/Train/<class>/<sample>/0.png ... 4.png
└── Test_A/Test_A/<class>/<sample>/0.png ... 4.png
```

### 3. 运行 DINOv2 PatchCore

云 GPU 示例：

```bash
bash scripts/run_aboard_dinov2_5090_candidate.sh
```

高分辨率 768px 候选：

```bash
bash scripts/run_aboard_dinov2_768_candidate.sh
```

### 4. 验证提交包格式

```bash
python code/validate_submission.py submissions/<candidate>.zip
```

### 5. 构建 score/mask 融合包

```bash
python code/score_mask_fusion.py \
  --score-source submissions/<score_source>.zip \
  --mask-source outputs/<mask_candidate> \
  --output-dir outputs/<fused_output> \
  --zip-path submissions/<fused_candidate>.zip
```

### 6. 应用 soft gate

```bash
python code/soft_gate_masks.py \
  --source submissions/<source>.zip \
  --output-dir outputs/softgate_zb010_fa035 \
  --zip-path submissions/submission_softgate_zb010_fa035.zip \
  --zero-below 0.10 \
  --full-above 0.35 \
  --gamma 1.0
```

## 文档

- [课程设计信息表](docs/CSIG_IAD_课程设计信息表_20260703.md)
- [课程设计报告](docs/CSIG_IAD_课程设计报告_20260703.md)
- [A 榜最终交接记录](docs/CSIG_IAD_Aboard_Final_Handoff_20260703.md)

## 公开仓库说明

本仓库只公开代码、可复现实验脚本和安全文档，不包含：

- 比赛原始数据；
- 训练缓存、memory bank、raw distance、mask 输出；
- 正式提交 zip；
- 云 GPU 密码、OSS 临时凭据、Tianchi 页面快照或个人账号信息。

这些内容已通过 `.gitignore` 排除。

## 经验总结

1. DINOv2 PatchCore 是本项目中最稳定的 mask generator。
2. 图像级分数和像素级 mask 应分离优化。
3. 适度 soft gate 能减少正常样本假阳性，但过强 gate 会损害召回。
4. 无标签统计指标只能辅助排除坏包，不能替代官方像素级指标。
5. 盲目更换模型或过度去噪，可能让 mask 看起来更干净，但真实分数更低。

## License

This repository is released for course project and research reference. Please follow the original competition rules and the licenses of DINOv2, EfficientAD, INP-Former, Dinomaly, PyTorch, and other upstream projects when reusing code or pretrained weights.
