# 面向智能座舱的隐私保护人脸表情识别

本仓库按照 [`docs/proposals/技术方案_v2.md`](docs/proposals/技术方案_v2.md) 实现课程大作业。工程严格拆分训练、离线生成与只读评测；数据、检查点和输出不纳入 Git。

当前状态见 [`STATUS.md`](docs/implementation/STATUS.md)，配置、权重和报告对应关系见
[模型与评测索引](docs/implementation/reference/MODEL_AND_EVALUATION_INDEX.md)。
`main` 保留 **v6 best（epoch 21）** 为 cGAN 主结果。本分支 `codex/m2-cgan-expression-scale` 从 v8 的遮挡式生成器出发，增加解码深度、表情条件和独立身份约束。见[路线选择](docs/implementation/decisions/M2_CGAN_EXPRESSION_SCALE.md)、[配对实验结果](docs/implementation/results/M2_CGAN_EXPRESSION_SCALE_RESULTS.md)和[实施文档索引](docs/implementation/README.md)。

本分支的 [cGAN 视觉伪影诊断](docs/implementation/results/M2_CGAN_VISUAL_ARTIFACTS.md)逐阶段追踪下颌缺口、虚线和眼部损坏。[离线 HTML 图册](docs/implementation/results/M2_CGAN_VISUAL_ARTIFACTS.html)包含六张固定样本的 64 张展示图和 128 张随机样本的汇总统计，下载后用浏览器打开。

## 当前里程碑

- 三数据集可复现划分：Pins 类内 pHash 聚类防泄漏、CelebA-HQ 27k/3k、FER-2013 官方训练集 90/10 分层切分。
- 单点复用的 RGB/CLAHE/锁框裁剪/五点对齐/无损 PNG 预处理。
- MediaPipe 478 点、五点、锁定框、去外脸型表情轮廓和内脸掩码的离线 NPZ 缓存。
- `M2-Core-0` 高斯模糊与马赛克基线批量生成，输出最终 PNG 和耗时清单。
- `M2-Core-1` 连续 alpha 条件 GAN：从零训练 U-Net/AdaIN 生成器与谱归一化 PatchGAN，并用隔离的 CASIA-WebFace 身份编码器构造连续代理身份条件。
- 隐私与表情效用核心指标的纯 NumPy 实现。
- 模块一 ArcFace、模块三 ResNet-18+CBAM 及 ImageNet 对照的训练和独立 Test 评测。
- cGAN 的冻结 AU 教师、AU 条件、固定路径代理、严格 checkpoint 合同、共享训练/Val/生成入口、非对抗选模与阶段诊断能力。
- v6 与结构/RGB 模型各 best/last 的完整 Pins Val：联合隐私/表情指标、AU、Clean-FID、再检测率和冻结资产审计。
- SD v1.5 + ControlNet 的训练、五档 Pins Test、质量与独立延迟；Pins Val 五档基线、AU 与 0.60～0.95、步长 0.05 的八档扫描。
- 带 AMP/BF16、有效 optimizer-step 检查、Val 选模和远端 checkpoint 的训练入口。
- 运行时 YAML 采用严格 schema 校验；未知字段和当前不支持的组件名称会立即报错，不再静默忽略。

分类器的内部 Val 选模记录与独立 Test 结果如下；M2 联合评测固定使用 scratch M1 epoch 69 / M3 epoch 49。

| 模块 | 当前模型 | Val | Test |
|---|---|---:|---:|
| M1-Core-1 | ResNet-50 + ArcFace（scratch） | Top-1 89.21% | Top-1/Top-5 88.94%/95.86%，TAR@Val FAR=1% 86.87% |
| M1-Core-2 | ImageNet ResNet-50 + ArcFace（冻结边界修复） | Top-1 63.36% | Top-1/Top-5 63.21%/82.17%，TAR@Val FAR=1% 31.63% |
| M3-Core-1 | ResNet-18 + CBAM（scratch） | Accuracy 63.88% | Accuracy/Macro Accuracy 64.91%/64.16% |
| M3-Core-2 | ImageNet ResNet-34 | Accuracy 68.06% | Accuracy/Macro Accuracy 70.13%/69.32% |

传统匿名化的 8 档已在 Pins 共同 Test 2,585 张上按 256×256 几何画布生成，共 20,680 张。主分支 cGAN v6 完成 30 轮，best epoch 21 / last epoch 30。下表采用固定代理的三档评测。

| v6 best，Pins Test | 身份 Top-1 | 配对 TAR@Val FAR=1% | ECR | raw AU L1 |
|---|---:|---:|---:|---:|
| alpha=0 | 41.90% | 74.47% | 57.45% | 0.028994 |
| alpha=0.5 | 22.75% | 53.31% | 52.50% | 0.029377 |
| alpha=1 | 5.45% | 21.62% | 48.12% | 0.035518 |

以上来自[同口径 Test 配对报告](docs/implementation/results/M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md#pins-test-同口径配对结果)。匿名档身份 Top-1/TAR 越低表示泄露越少；alpha=0 用于诊断自重建，仍未达到原图保留。ECR 是冻结 FER 的预测一致率，AU 是训练教师一致性，均不等同于人工表情真值。

[完整 cGAN Val](docs/implementation/results/M2_CGAN_VAL_RESULTS.md)覆盖 Pins Val 2,604 张、四检查点×三档共 31,248 张。v6 best 三档 FID 为 28.989/35.316/45.167，再检测率为 99.92%/99.88%/99.39%；这些是 **Val** 指标，不与上表 Test 混成一套结果。结构/RGB 的 FID 更低，但中间档身份泄露更多、强匿名表情未改善，不替换 v6。

[表情引导扩容的八组对照](docs/implementation/results/M2_CGAN_EXPRESSION_SCALE_RESULTS.md#各组对照)使用相同的 2,604 张 **Pins Val**。强档 `expression_balance` 相对同批 v6 的 ECR 从 48.20% 升至 55.26%，配对 TAR 从 20.08% 降至 15.94%。收益主要来自中性表情，Clean-FID 从 45.167 升至 54.048。只把判别器从四层加深到五层后，Clean-FID 降至 49.868，ECR 为 57.14%，TAR 升至 17.93%。扩容模型尚无独立 Test 结论。

[ControlNet](docs/implementation/results/M2_CORE2_RESULTS.md)已完成五档 Test、FID、再检测和延迟，strength=0.75 暂作均衡展示点。旧 v1/v2 ADA 及原始变尺寸结果只作历史材料；本项目不宣称完全匿名、无损表情或所有样本连续单调。

[ControlNet Val 与八档扫描](docs/implementation/results/M2_CONTROLNET_VAL_RESULTS.md)也已完成：同一 2,604 张，0.80 档与 v6 alpha=0.5 的 TAR 接近（51.96% / 52.76%），FID 较低（15.755 / 35.316），但 ECR 较低（50.81% / 53.15%）、AU 误差高 45.00%。八点平均身份相似度严格下降、逐样本完全单调率仅 35.56%，不将扫描结果表述为模型升级。

[六组轻量采样消融](docs/implementation/results/M2_CONTROLNET_SAMPLING_RESULTS.md)已完成。固定 0.80 时，P1+N1/CFG=4.5 将 ECR 提高至 56.37%、AU 降至 0.037786、FID 降至 13.337，TAR 为 52.46%；Macro-ECR 降至 30.66%，fear/surprise 保持变差，因此只作候选，不自动替换默认。提前结束控制不佳，颜色对齐收益较小。

## All New M2 · GeoAnon

GeoAnon（Geometry-guided Face Anonymization）首版使用 32 个 StyleGAN2-FFHQ 合成代理。Face-Adapter 将代理身份形状与原图表情、姿态和视线重组，单次生成 512 图像，再融合至 256×256 画布。批量入口为独立推理环境中的 `python -m facial_recog.cli.generate_geoanon`。冻结资产、分阶段命令及与 cGAN／ControlNet 的同图对照见[运行手册](docs/implementation/REMOTE_RUNBOOK.md#geoanon-冻结推理)和[首版结果](docs/implementation/results/M2_GEOANON_RESULTS.md)。

[单帧代理表情迁移实验](docs/implementation/results/M2_PORTRAIT_VAL.md)复用 v2 代理，独立验证整幅合成肖像的表情保持和身份隐藏，仅运行 Pins Val。

[GeoAnon v2](docs/implementation/results/M2_GEOANON_V2_RESULTS.md) 将代理库扩至 64 人。固定 50 张上，相容性选择减轻了部分眉眼漂移，但未超越同库随机选择的整体表情保持表现，未扩至完整 Val。

## 环境

项目支持 Python 3.10–3.12；当前算力远端验证环境为 Python 3.12.3。环境与缓存配置详见[远端运行备忘](docs/implementation/REMOTE_RUNBOOK.md#环境)。

M2-cGAN 日常开发使用本地 `~/facial-/facial-m2-cGAN` 与算力机 `/root/autodl-tmp/facial-m2-cGAN`。共享环境保留原有可编辑安装。切换工作树后重设 `PYTHONPATH`，每次训练前按[工作树说明](AGENTS.md#m2-cgan-训练前检查)核对实际导入路径。以下安装步骤仅用于首次准备独立环境。

```bash
cd /root/autodl-tmp/facial-recog-homework
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
apt-get install -y libegl1 libgles2
python -m pip install -e '.[data,dev,geometry,eval,generative]'
python -m ruff check src tests scripts
python -m pytest -q
```

表情引导扩容另需 `python -m pip install -e '.[expression]'` 和登记的 ViT 权重。Glint 只在训练和内部验证时使用。ControlNet 另需 `python -m pip install -e '.[diffusion]'`。AU 分支要求 `timm==1.0.9` 与登记的 LibreFace 权重/hash；外部资产见[依赖登记](docs/implementation/reference/EXTERNAL_DEPENDENCIES.yaml)。只有网络下载确实受阻时才显式启用 `source /etc/network_turbo`。

## 数据布局

默认路径与 AutoDL 主机上的现有数据一致：

```text
data/raw/
├── pins_face_recognition/105_classes_pins_dataset/
├── celebahq_256/celeba_hq_256/
└── fer2013/{train,test}/<class>/
```

M2-cGAN 工作树已链接固定划分和几何缓存。跳过以下两条初始化命令，避免写入共享数据。仅在全新的独立数据目录生成划分及缓存。

```bash
fr-build-splits --config configs/data.yaml
```

缓存人脸几何（模型文件保存在忽略的远端检查点目录）：

```bash
fr-cache-face-geometry \
  --config configs/preprocess/face_geometry.yaml \
  --dataset celebahq
```

以下是分类器的历史训练复现入口。重跑使用新的 checkpoint 目录；已有权重可直接进入后面的评测步骤。

```bash
fr-train-fer \
  --checkpoint-dir checkpoints/reproductions/fer_scratch
fr-train-face-id \
  --geometry-root data/processed/pins/geometry \
  --checkpoint-dir checkpoints/reproductions/face_id_scratch

# 预训练微调对照
fr-train-fer \
  --config configs/fer/pretrained_r34_imagenet.yaml \
  --checkpoint-dir checkpoints/reproductions/fer_pretrained
fr-train-face-id \
  --config configs/face_id/pretrained_r50_imagenet.yaml \
  --checkpoint-dir checkpoints/reproductions/face_id_pretrained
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

冻结模型并评测已生成的传统基线 PNG（会重写该配置的报告路径；独立复跑须另设报告路径）：

```bash
fr-eval-joint --config configs/eval/joint_pareto.yaml
```

报告保存在远端 `outputs/reports/joint/m2_core0_scratch_canvas256_v2.{json,csv,png}`。

## cGAN 当前复现入口

以下示例从 M2-cGAN 工作树读取已链接的冻结权重。先按[远端运行备忘](docs/implementation/REMOTE_RUNBOOK.md#cgan-表情引导扩容)设置环境并核对导入。原项目中的历史权重仍位于 `checkpoints/anonymizer/`。两个 cGAN CLI 的历史默认配置仍为 v3，复现下列模型时均须显式选择 YAML。运行环境需具备算力机上对应的权重、代理校准和几何缓存。

### 本分支的表情引导扩容

以下命令以 AU 权重对照为例，在新目录生成一批 Pins Val 的三档成品。只需这一组的权重和依赖。切换到其他扩容实验时，按[模型索引](docs/implementation/reference/MODEL_AND_EVALUATION_INDEX.md#cgan-实验登记)替换 `model` 的值。对 `cgan_expression_deep_discriminator`，还需将下方权重目录 `checkpoints/frozen/` 改为 `checkpoints/anonymizer/`。各组参数、取舍和完整评测见[配对结果](docs/implementation/results/M2_CGAN_EXPRESSION_SCALE_RESULTS.md)与[运行手册](docs/implementation/REMOTE_RUNBOOK.md#cgan-表情引导扩容)。

```bash
model=cgan_expression_balance
out="outputs/reproductions/${model}_val96"
test ! -e "$out" && \
python -m facial_recog.cli.generate_cgan \
  --config "configs/anonymizer/${model}.yaml" \
  --checkpoint "checkpoints/frozen/${model}/best.pt" \
  --split val --limit 96 --batch-size 96 --workers 8 --output "$out"
```

### 主分支的 v6

以下用 v6 best 在一个新目录生成三档 Pins Test。目录存在即停止，避免覆盖。

```bash
test ! -e outputs/reproductions/cgan_v6_best_test && \
python -m facial_recog.cli.generate_cgan \
  --config configs/anonymizer/cgan_alpha_v6_contour_decay.yaml \
  --checkpoint checkpoints/frozen/cgan_alpha_v6_contour_decay/best.pt \
  --split test --batch-size 96 --workers 8 \
  --output outputs/reproductions/cgan_v6_best_test
```

新输出的联合评测需同步配置 `anonymized.root` 与独立报告路径；可直接使用[远端备忘中的完整生成与评测流程](docs/implementation/REMOTE_RUNBOOK.md#当前-v6-冻结权重复现)。已有正式 Test 报告为 `outputs/reports/joint/m2_core1_cgan_v6_best_structure_rgb_comparison.json`，Val 总验收为 `outputs/reports/val/cgan_completion.json`。

CelebA-HQ Train 中 26,941 张有几何缓存，固定留出 1,500 张作内部 Val，余下 25,441 张用于训练；官方 Test 未参与训练或选模。Pins 外部 Test 为 2,585 张、Val 为 2,604 张，分别跳过 6/12 张缺失几何图。Pins Val 同时用于 FAR 阈值标定，不能把其 TAR 称为独立测试性能。

## 验证与数据边界

表情引导扩容实验已按正式 batch 96 完成 GPU 冒烟。五层判别器对照已通过远端 Ruff 和完整 pytest。主分支合入早期 cGAN 时的 282 项测试记录另存于[实施状态](docs/implementation/STATUS.md)。各组使用各自的 YAML 和 checkpoint，训练、选模与评测结果见专项报告。

数据、几何缓存、checkpoint、匿名图和评测 JSON/CSV/NPZ 仅保存在远端，不纳入 Git；本地与远端同步源码、配置、测试和文档。`docs/proposals/project_proposal.pdf` 与 `docs/proposals/project_proposal.tex` 按用户要求保持未提交，历史技术方案不代替已验证实现。
