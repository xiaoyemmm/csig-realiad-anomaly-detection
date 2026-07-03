# CSIG IAD A 榜最终交接文档 - 2026-07-03

本文记录截至 2026-07-03 晚上的 A 榜真实状态、官方提交结果、已证伪路线、当前代码改动，以及后续如果重新设计应该从哪里开始。

## 1. 当前结论

当前已确认 A 榜最佳包仍然是：

```text
submissions/submission_softgate_zb010_fa035.zip
official score = 76.7810
```

这条路线的有效成分是：

```text
DINOv2 PatchCore masks
+ old/best image scores
+ soft gate: zero_below=0.10, full_above=0.35, gamma=1.0
```

后续多轮尝试说明：**统一 soft gate 和像素级 gamma/floor 后处理已经基本到局部最优，不能可靠推到 78。**

## 2. 官方提交结果汇总

| Package | Official score | 结论 |
|---|---:|---|
| `submission_softgate_zb010_fa035.zip` | **76.7810** | 当前最佳，保底最终包。 |
| `submission_softgate_best_pgamma2.0.zip` | 76.7798 | 几乎持平但略低，pixel gamma 方向未超越。 |
| `submission_softgate_zb010_fa035_g08.zip` | 76.7545 | gentle gate 放松未超越。 |
| `submission_softgate_zb020_fa045.zip` | 76.5570 | 更强 gate 压制会掉分。 |
| `submission_FINAL_BEST_old99_lowgate001.zip` | 74.4471 | 旧保底，已被 softgate 超过。 |
| `submission_scoreonly_old99_dinov2_1.zip` | 74.3858 | score-only/旧基线。 |
| `submission_dinomaly2_vitb_a_full50k.zip` | 66.3601 | 裸 Dinomaly2 不可交，image score 崩。 |
| `submission_inp_spbase_nf50_blur5_a10_hi998_s10_g08_z10fa35.zip` | 65.0096 | INP spatial baseline 失败，真实召回被杀。 |
| `submission_FINAL_old99score_dinov2_global_b05s15_mask.zip` | 64.8939 | 全局 DINOv2 mask 过亮/过密，失败。 |

## 3. 已证伪路线

### 3.1 继续调 soft gate

已试：

```text
zb010_fa035      -> 76.7810
zb010_fa035_g08  -> 76.7545
zb020_fa045      -> 76.5570
```

结论：

- 更强压制会掉分。
- 轻微放松也没有超过最佳。
- `zb010/fa035/gamma1.0` 基本就是该 mask generator 下的局部最优。

不要再交：

```text
submission_softgate_zb010_fa030.zip
submission_softgate_zb010_fa035_g08.zip
submission_softgate_zb020_*.zip
```

### 3.2 pixel floor / pixel gamma

基于 `submission_softgate_zb010_fa035.zip` 做像素级后处理：

```text
floor15/floor25/floor35
pgamma1.5/2.0/2.5
floor+gamma combos
```

最接近的是：

```text
submission_softgate_best_pgamma2.0.zip = 76.7798
```

结论：

- 低值雾气像素确实很多，pixel gamma 理论上能减少假阳。
- 但官方分数没有超过 76.7810，说明 DINOv2 mask 的低亮度区域里也包含有效召回。
- 继续加大 gamma/floor 大概率损失召回。

### 3.3 INP-Former 768px + spatial baseline

H800 跑过 INP-Former 768px，GPU 利用率正常，训练/推理完成：

```text
maps = 3750
masks = 3750
raw_global_norm diagnostic = FAIL
```

随后用 `median baseline + MAD + soft gate` 救 mask，得到的无标签指标很好看，但官方结果：

```text
submission_inp_spbase_nf50_blur5_a10_hi998_s10_g08_z10fa35.zip = 65.0096
```

根因：

- 无标签 low/high ratio 指标被误导。
- spatial baseline 把 mask 变得过稀疏，真实缺陷召回被大量压掉。
- INP 这轮不适合作为 A 榜最后提交路线。

不要再交任何：

```text
submission_inp_spbase_*.zip
```

### 3.4 EfficientAD / Dinomaly2 / Dinomaly+

已观察到的问题：

- EfficientAD mask 正常/异常组分离弱，mask 乘 2/4 只是整体变亮。
- Dinomaly2 裸包 66.3601，image score 崩；mask 单独融合也没有形成强候选。
- Dinomaly+ 20k 系列没有形成超过 DINOv2 softgate 的提交证据。

结论：这些路线不能占用最后提交机会。

## 4. 当前仓库新增/改动状态

### 4.1 已实现但未证明有效的脚本

| File | 状态 |
|---|---|
| `code/inpformer_spatial_baseline.py` | 已实现，官方提交证伪。保留作实验记录，不再推荐提交。 |
| `tests/test_inpformer_spatial_baseline.py` | 已通过。 |
| `code/dinov2_patchcore.py` | 已新增 `--patch-grid auto`，支持 768px 原生 ViT/14 patch grid。 |
| `scripts/run_aboard_dinov2_768_candidate.sh` | 已写好，未在云 GPU 跑。 |
| `tests/test_dinov2_768_runner.py` | 已通过。 |

本地验证过：

```text
python -m pytest tests\test_inpformer_spatial_baseline.py tests\test_inpformer_h800_amp_config.py -q
4 passed

python -m pytest tests\test_dinov2_patchcore_helpers.py tests\test_dinov2_768_runner.py -q
7 passed

python -m py_compile code\dinov2_patchcore.py
passed
```

注意：`scripts/run_aboard_dinov2_768_candidate.sh` 本地 `bash -n` 因 WSL 启动失败未验证；需要云端 Linux 上验证。

## 5. 当前最重要的经验

### 5.1 无标签诊断不能再当提交依据

已经被官方分数证伪的指标：

```text
low/high score group mask ratio
group max ratio
mask density / all-black percentage
zip size
```

这些指标只能排除明显坏包，不能预测真实 P-AP/P-F1max。INP spatial baseline 就是反例：无标签指标很好，官方只有 65.0096。

### 5.2 当前瓶颈不是 image score

score-only 相关包长期在 74.38 附近，softgate 提升来自 mask。后续如果想涨分，应关注：

```text
pixel mask generator quality
细缺陷召回
真实 GT 排序，而不是正常/异常组整体亮度
```

### 5.3 DINOv2 PatchCore 是当前唯一稳定有效 mask generator

已经验证：

- DINOv2 PatchCore + soft gate 能到 76.7810。
- 换 INP / EfficientAD / Dinomaly2 都没有超过。

所以后续如果继续冲分，应沿着 DINOv2 PatchCore 增强，而不是再换模型。

## 6. 后续可做但需要云 GPU 的唯一合理方向

### DINOv2 PatchCore 768px

理由：

- 仍沿用当前最佳的 DINOv2 PatchCore 路线。
- 只提升输入分辨率和 patch grid，理论上对细小缺陷更有帮助。
- 不再靠后处理硬调 mask。

已准备脚本：

```bash
cd /root/autodl-tmp/tianchi_csig_iad
bash scripts/run_aboard_dinov2_768_candidate.sh 2>&1 | tee logs/dinov2_768_launch.log
```

默认配置：

```text
model = dinov2_vitb14
model_size = 768
patch_grid = auto  # 768 -> 55x55 native ViT/14 grid
feature_layers = 5,11
multi_scales = 1.0
TTA = off by default
score source = submission_softgate_zb010_fa035.zip
final soft gate = zb010/fa035/gamma1.0
```

预计耗时：

```text
H800: 45-75 min
4090: 1.5-2.5 h
5090: 1-2 h
```

预计产物：

```text
submissions/submission_dinov2_vitb14_s768_gauto_layers5-11_coreset_m8192_old99score_softgate_zb010_fa035.zip
```

注意：

- 第一轮不要开 TTA，避免成本翻倍。
- 跑完后不要仅凭无标签 ratio 提交；最好先和 `submission_softgate_zb010_fa035.zip` 做视觉抽查和密度对比。
- 如果 768 也失败，A 榜继续靠本地后处理基本没有空间。

## 7. 最终建议

如果不再租云 GPU：

```text
最终保留/使用：submission_softgate_zb010_fa035.zip
不要再提交：所有 gentle gate / pixel gamma / INP / EfficientAD / Dinomaly2 变体
```

如果未来重新租云 GPU：

```text
只跑 DINOv2 PatchCore 768px 这一条。
不要再跑 INP/Dinomaly/EfficientAD。
```

如果目标仍是 78：

- 靠本地后处理没有可靠路径。
- 最可能的路径是 DINOv2 PatchCore 768px 或真正更强的 DINOv2 mask generator。
- 但根据公开 Real-IAD Variety SOTA，78-80 已经是非常强的区间，90 不应作为合规工程目标。
