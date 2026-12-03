# 面向智能座舱的隐私保护人脸表情识别

本仓库按照 [`docs/proposals/技术方案_v2.md`](docs/proposals/技术方案_v2.md) 实现课程大作业。工程严格拆分训练、离线生成与只读评测；数据、检查点和输出不纳入 Git。

实施记录见 [`docs/implementation/`](docs/implementation/README.md)，当前进度以
[`STATUS_2026-12-03.md`](docs/implementation/STATUS_2026-12-03.md) 为准。
M2-Core-1 的详细验收分析见
[`M2_CORE1_ANALYSIS_2026-12-03.md`](docs/implementation/M2_CORE1_ANALYSIS_2026-12-03.md)。

## 当前里程碑

- 三数据集可复现划分：Pins 类内 pHash 聚类防泄漏、CelebA-HQ 27k/3k、FER-2013 官方训练集 90/10 分层切分。
- 单点复用的 RGB/CLAHE/锁框裁剪/五点对齐/无损 PNG 预处理。
- MediaPipe 478 点、五点、锁定框、去外脸型表情轮廓和内脸掩码的离线 NPZ 缓存。
- `M2-Core-0` 高斯模糊与马赛克基线批量生成，输出最终 PNG 和耗时清单。
- `M2-Core-1` 连续 alpha 条件 GAN：从零训练 U-Net/AdaIN 生成器与谱归一化 PatchGAN，并用隔离的 CASIA-WebFace 身份编码器构造连续代理身份条件。
- 隐私与表情效用核心指标的纯 NumPy 实现。
- 模块一 ArcFace 和模块三 ResNet-18+CBAM 的可训练模型骨架。
- 带 AMP/BF16、有效 optimizer-step 检查、Val 选模和远端 checkpoint 的训练入口。
- 运行时 YAML 采用严格 schema 校验；未知字段和当前不支持的组件名称会立即报错，不再静默忽略。

当前已完成的核心基线与预训练对照均已完成独立 Test：

| 模块 | 当前模型 | Val | Test |
|---|---|---:|---:|
| M1-Core-1 | ResNet-50 + ArcFace（scratch） | Top-1 89.21% | Top-1/Top-5 88.94%/95.86%，TAR@Val FAR=1% 86.87% |
| M1-Core-2 | ImageNet ResNet-50 + ArcFace（冻结边界修复） | Top-1 63.36% | Top-1/Top-5 63.21%/82.17%，TAR@Val FAR=1% 31.63% |
| M3-Core-1 | ResNet-18 + CBAM（scratch） | Accuracy 63.88% | Accuracy/Macro Accuracy 64.91%/64.16% |
| M3-Core-2 | ImageNet ResNet-34 | Accuracy 68.06% | Accuracy/Macro Accuracy 70.13%/69.32% |

传统匿名化基线已在 2,585 张共同 Test 子集上按 256×256 几何画布重新生成全部 8 档，共 20,680 张 PNG；连续 alpha 条件 GAN 也已完成 30 轮训练，并以第 26 轮 best checkpoint 生成 5 档共 12,925 张 PNG。联合评测中，alpha 从 0 增至 1 时身份 Top-1 从 31.80% 单调降至 4.41%，ECR 从 49.75% 降至 39.30%。旧的 Pins 原始变尺寸报告仅作为历史消融；Clean-FID、匿名图再检测和最终报告材料仍待完成。

合并传统与生成式结果后，五个 cGAN 点形成新的全局 Pareto 前沿；但 alpha=0 尚未达到原身份自重建，alpha=1 的配对 TAR@Val FAR=1% 仍为 17.56%。因此当前结论限定为“显著降低身份可识别性且优于传统基线”，生成质量和端点语义仍需继续验收。

## 环境

推荐 Python 3.10 或 3.11。远端安装开发环境：

```bash
cd /root/autodl-tmp/facial-recog-homework
apt-get install -y libegl1 libgles2
python -m pip install -e '.[data,dev,geometry,eval,generative]'
pytest
```

若远端下载较慢，可先运行 `source /etc/network_turbo`。

## 数据布局

默认路径与 AutoDL 主机上的现有数据一致：

```text
data/raw/
├── pins_face_recognition/105_classes_pins_dataset/
├── celebahq_256/celeba_hq_256/
└── fer2013/{train,test}/<class>/
```

生成固定划分：

```bash
fr-build-splits --config configs/data.yaml
```

缓存人脸几何（模型文件保存在忽略的远端检查点目录）：

```bash
fr-cache-face-geometry \
  --config configs/preprocess/face_geometry.yaml \
  --dataset celebahq
```

启动当前 scratch 配置训练（正式重跑时建议使用新的实验目录，避免覆盖已有结果）：

```bash
fr-train-fer \
  --checkpoint-dir checkpoints/fer/scratch_r18_cbam_regularized_v2
fr-train-face-id \
  --geometry-root data/processed/pins/geometry \
  --checkpoint-dir checkpoints/face_id/scratch_r50_antialias_v2

# 预训练微调对照
fr-train-fer \
  --config configs/fer/pretrained_r34_imagenet.yaml \
  --checkpoint-dir checkpoints/fer/pretrained_r34_imagenet_v1
fr-train-face-id \
  --config configs/face_id/pretrained_r50_imagenet.yaml \
  --checkpoint-dir checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2
```

模块一默认使用 BF16，避免 ArcFace 从零训练时 FP16 梯度溢出；模块三使用已验证稳定的 FP16。训练器会记录真实 optimizer step，并在整个 epoch 均被跳过时立即失败。

使用冻结的 best checkpoint 做独立测试：

```bash
fr-eval-fer \
  --checkpoint checkpoints/fer/scratch_r18_cbam_regularized_v2/best.pt \
  --output outputs/reports/fer/scratch_r18_cbam_regularized_v2_test.json
fr-eval-face-id \
  --checkpoint checkpoints/face_id/scratch_r50_antialias_v2/best.pt \
  --output outputs/reports/face_id/scratch_r50_antialias_v2_test.json
```

评测报告写入 `outputs/reports/`。模块一的 FAR=1% 阈值只用 Val 异人对标定，再原样应用到 Test；模块三默认在官方 test 使用水平翻转 TTA。

生成传统匿名化基线（首次工程冒烟可先限制 32 张）：

```bash
fr-generate-baseline \
  --output outputs/smoke/m2_canvas256_gaussian_sigma11 \
  --method gaussian --strength 11 --limit 32
```

未传 `--method/--strength` 时，命令会按 `configs/anonymizer/baselines.yaml` 在 `outputs/anonymized_canvas256/` 生成全部 8 个强度目录。原图先以与几何缓存相同的非等比变换缩放到 256×256，匿名化直接使用该画布上的 `inner_face_mask`，并按 `splits.csv` 仅处理指定集合。正式联合评测使用 `error` 或全方法共享的 `skip` 子集；中心椭圆仅能通过显式 `--missing-geometry fallback` 用于诊断，不能混入正式结果。

冻结模型并评测全部最终 PNG：

```bash
fr-eval-joint --config configs/eval/joint_pareto.yaml
```

报告保存在远端 `outputs/reports/joint/m2_core0_scratch_canvas256_v2.{json,csv,png}`。

训练并生成连续 alpha 条件 GAN：

```bash
fr-train-cgan --config configs/anonymizer/cgan_alpha.yaml
fr-generate-cgan \
  --checkpoint checkpoints/anonymizer/cgan_alpha_v1/best.pt \
  --calibration-path checkpoints/anonymizer/cgan_alpha_v1/auxiliary_calibration.pt \
  --batch-size 96 --workers 16
fr-eval-joint --config configs/eval/joint_cgan_alpha.yaml
```

CelebA-HQ Train 中共有 26,941 张几何有效图片，固定留出 1,500 张作验证，余下 25,441 张用于训练；CelebA-HQ 官方 Test 未参与训练或选模。生成式正式报告位于远端 `outputs/reports/joint/m2_core1_cgan_alpha_canvas256_v1.{json,csv,png}`。

数据、几何缓存、checkpoint、匿名图和评测 JSON 仅保存在远端，不纳入 Git；本地与远端只同步源码、配置和文档。
