# 远端运行备忘

## 环境

- SSH：`ssh -F ~/.ssh/config autodl-face-homework`
- 项目：`/root/autodl-tmp/facial-recog-homework`
- Python：`/root/miniconda3/bin/python`
- GPU：RTX 4090 48GB
- 数据盘：`/root/autodl-tmp`，当前项目运行产物均放在该盘

首次准备：

```bash
apt-get install -y libegl1 libgles2
cd /root/autodl-tmp/facial-recog-homework
/root/miniconda3/bin/python -m pip install -e '.[data,dev,geometry]'
```

`source /etc/network_turbo` 仅在访问 GitHub/Hugging Face 较慢时启用；下载 Google Storage 模型时关闭更稳定。

Face Landmarker 模型位于：

```text
checkpoints/external/mediapipe/face_landmarker.task
SHA-256: 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
```

## 数据目录

```text
data/raw/
├── celebahq_256/celeba_hq_256/
├── fer2013/{train,test}/<class>/
└── pins_face_recognition/105_classes_pins_dataset/

data/processed/
├── celebahq/{splits.csv,geometry/}
├── fer2013/splits.csv
└── pins/{splits.csv,geometry/}
```

## 常用命令

```bash
# 固定数据划分
fr-build-splits --config configs/data.yaml

# 全量人脸几何缓存
fr-cache-face-geometry \
  --input data/raw/celebahq_256/celeba_hq_256 \
  --output data/processed/celebahq/geometry \
  --model-asset checkpoints/external/mediapipe/face_landmarker.task \
  --workers 16

# Pins 使用相同命令，只替换输入与输出目录
fr-cache-face-geometry \
  --input data/raw/pins_face_recognition/105_classes_pins_dataset \
  --output data/processed/pins/geometry \
  --model-asset checkpoints/external/mediapipe/face_landmarker.task \
  --workers 16

# 训练
fr-train-fer --workers 16
fr-train-face-id --workers 16

# 断点续训，epochs 仍表示总目标轮数
fr-train-fer --resume checkpoints/fer/scratch_r18_cbam/last.pt
fr-train-face-id --resume checkpoints/face_id/scratch_r50/last.pt

# 独立测试
fr-eval-fer
fr-eval-face-id

# 检查
/root/miniconda3/bin/python -m ruff check src tests scripts
/root/miniconda3/bin/python -m pytest
```

冒烟时可附加 `--epochs 1 --limit 70`；`--limit` 会构造尽量类别均衡的小子集，不能把冒烟准确率当作正式结果。

## 运行产物

- 数据与几何缓存：`data/processed/`
- 最佳/最后模型及训练历史：`checkpoints/<module>/<experiment>/`
- 匿名图：`outputs/anonymized/`
- 评测报告：`outputs/reports/`

这些目录均被 Git 忽略，只保留在远端；同步代码时继续排除它们。

正式 scratch 产物：

```text
checkpoints/fer/scratch_r18_cbam/{best.pt,last.pt,history.json}
checkpoints/face_id/scratch_r50/{best.pt,last.pt,history.json}
outputs/reports/fer/scratch_r18_cbam_test.json
outputs/reports/face_id/scratch_r50_test.json
```

## 常见问题

- `libEGL.so.1` 或 `libGLESv2.so.2` 缺失：安装前述两个系统包。
- `All AMP optimizer steps were skipped`：不要继续训练；检查精度设置和数值稳定性。当前 ArcFace 配置使用 BF16。
- 几何缓存中断：直接重跑相同命令，已有 NPZ 会自动跳过。
- SSH 默认配置出现权限报错：显式使用 `ssh -F ~/.ssh/config autodl-face-homework`。
- 同步源码时不要使用会删除远端文件的 `--delete`，并继续排除 `data/`、`checkpoints/`、`outputs/`。
