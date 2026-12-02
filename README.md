# 面向智能座舱的隐私保护人脸表情识别

本仓库按照 [`docs/proposals/技术方案_v2.md`](docs/proposals/技术方案_v2.md) 实现课程大作业。工程严格拆分训练、离线生成与只读评测；数据、检查点和输出不纳入 Git。

实施记录见 [`docs/implementation/`](docs/implementation/README.md)。

## 当前里程碑

- 三数据集可复现划分：Pins 类内 pHash 聚类防泄漏、CelebA-HQ 27k/3k、FER-2013 官方训练集 90/10 分层切分。
- 单点复用的 RGB/CLAHE/锁框裁剪/五点对齐/无损 PNG 预处理。
- MediaPipe 478 点、五点、锁定框、去外脸型表情轮廓和内脸掩码的离线 NPZ 缓存。
- `M2-Core-0` 高斯模糊与马赛克基线批量生成，输出最终 PNG 和耗时清单。
- 隐私与表情效用核心指标的纯 NumPy 实现。
- 模块一 ArcFace 和模块三 ResNet-18+CBAM 的可训练模型骨架。
- 带 AMP/BF16、有效 optimizer-step 检查、Val 选模和远端 checkpoint 的训练入口。

## 环境

推荐 Python 3.10 或 3.11。远端安装开发环境：

```bash
cd /root/autodl-tmp/facial-recog-homework
apt-get install -y libegl1 libgles2
python -m pip install -e '.[data,dev,geometry]'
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
  --input data/raw/celebahq_256/celeba_hq_256 \
  --output data/processed/celebahq/geometry \
  --model-asset checkpoints/external/mediapipe/face_landmarker.task
```

启动 scratch 训练：

```bash
fr-train-fer
fr-train-face-id --geometry-root data/processed/pins/geometry
```

模块一默认使用 BF16，避免 ArcFace 从零训练时 FP16 梯度溢出；模块三使用已验证稳定的 FP16。训练器会记录真实 optimizer step，并在整个 epoch 均被跳过时立即失败。

使用冻结的 best checkpoint 做独立测试：

```bash
fr-eval-fer
fr-eval-face-id
```

评测报告写入 `outputs/reports/`。模块一的 FAR=1% 阈值只用 Val 异人对标定，再原样应用到 Test；模块三默认在官方 test 使用水平翻转 TTA。

生成传统匿名化基线（首次工程冒烟可先限制 32 张）：

```bash
fr-generate-baseline \
  --input data/raw/pins_face_recognition/105_classes_pins_dataset \
  --output outputs/anonymized/gaussian_sigma11 \
  --manifest data/processed/pins/splits.csv \
  --geometry-root data/processed/pins/geometry \
  --split test --missing-geometry skip \
  --method gaussian --strength 11 --limit 32
```

匿名化直接读取逐图 NPZ 中的 `inner_face_mask`，并按 `splits.csv` 仅处理指定集合。正式联合评测使用 `error` 或全方法共享的 `skip` 子集；中心椭圆仅能通过显式 `--missing-geometry fallback` 用于诊断，不能混入正式结果。
