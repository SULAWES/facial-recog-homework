# 面向智能座舱的隐私保护人脸表情识别

本仓库按照 [`docs/proposals/技术方案_v2.md`](docs/proposals/技术方案_v2.md) 实现课程大作业。工程严格拆分训练、离线生成与只读评测；数据、检查点和输出不纳入 Git。

## 当前里程碑

- 三数据集可复现划分：Pins 类内 pHash 聚类防泄漏、CelebA-HQ 27k/3k、FER-2013 官方训练集 90/10 分层切分。
- 单点复用的 RGB/CLAHE/锁框裁剪/五点对齐/无损 PNG 预处理。
- `M2-Core-0` 高斯模糊与马赛克基线批量生成，输出最终 PNG 和耗时清单。
- 隐私与表情效用核心指标的纯 NumPy 实现。
- 模块一 ArcFace 和模块三 ResNet-18+CBAM 的可训练模型骨架。

## 环境

推荐 Python 3.10 或 3.11。远端安装开发环境：

```bash
cd /root/autodl-tmp/facial-recog-homework
python -m pip install -e '.[data,dev]'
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

生成传统匿名化基线（首次工程冒烟可先限制 32 张）：

```bash
fr-generate-baseline \
  --input data/raw/pins_face_recognition/105_classes_pins_dataset \
  --output outputs/anonymized/gaussian_sigma11 \
  --method gaussian --strength 11 --limit 32
```

匿名化默认使用中心椭圆内脸掩码作为无检测器的确定性降级路径。正式联合评测应通过 `--boxes` 传入原图检测得到、并由原图/匿名图共同复用的锁定人脸框。
