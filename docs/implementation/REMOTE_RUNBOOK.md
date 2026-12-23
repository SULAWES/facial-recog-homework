# 远端运行备忘

## 环境

- SSH：`ssh -F ~/.ssh/config autodl-face-homework-4080s`；旧 `autodl-face-homework` 别名保留
- 项目：`/root/autodl-tmp/facial-recog-homework`
- Python：`/root/miniconda3/bin/python`，当前已验证版本 3.12.3
- 当前 GPU：RTX 4080 SUPER，驱动报告显存 32 GiB
- 数据盘：`/root/autodl-tmp`，当前项目运行产物均放在该盘

首次准备：

```bash
apt-get install -y libegl1 libgles2
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
cd /root/autodl-tmp/facial-recog-homework
/root/miniconda3/bin/python -m pip install -e '.[data,dev,geometry,eval,generative]'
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

下列训练命令保留用于历史复现；已有正式目录不得覆盖，重新训练时需改为独立目录。cGAN 迭代已按用户要求结束，日常查看模型与结果请用[模型索引](reference/MODEL_AND_EVALUATION_INDEX.md)，推理主结果使用后文[当前 v6 入口](#当前-v6-冻结权重复现)。CLI 的历史默认 v3 不作为主结果推荐。

```bash
# 固定数据划分
fr-build-splits --config configs/data.yaml

# 全量人脸几何缓存
fr-cache-face-geometry \
  --config configs/preprocess/face_geometry.yaml \
  --dataset celebahq \
  --workers 16

# Pins 使用同一份严格校验配置中的另一数据集条目
fr-cache-face-geometry \
  --config configs/preprocess/face_geometry.yaml \
  --dataset pins \
  --workers 16

# 当前 scratch 配置训练；正式重跑时使用新的实验目录，避免覆盖已有结果
fr-train-fer \
  --workers 16 \
  --checkpoint-dir checkpoints/fer/scratch_r18_cbam_regularized_v2
fr-train-face-id \
  --workers 16 \
  --checkpoint-dir checkpoints/face_id/scratch_r50_antialias_v2

# ImageNet 预训练微调对照
fr-train-fer \
  --config configs/fer/pretrained_r34_imagenet.yaml \
  --workers 16 \
  --checkpoint-dir checkpoints/fer/pretrained_r34_imagenet_v1
fr-train-face-id \
  --config configs/face_id/pretrained_r50_imagenet.yaml \
  --workers 16 \
  --checkpoint-dir checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2

# 断点续训，epochs 仍表示总目标轮数
fr-train-fer \
  --checkpoint-dir checkpoints/fer/scratch_r18_cbam_regularized_v2 \
  --resume checkpoints/fer/scratch_r18_cbam_regularized_v2/last.pt
fr-train-face-id \
  --checkpoint-dir checkpoints/face_id/scratch_r50_antialias_v2 \
  --resume checkpoints/face_id/scratch_r50_antialias_v2/last.pt

# 当前冻结 checkpoint 的独立测试
fr-eval-fer \
  --checkpoint checkpoints/fer/scratch_r18_cbam_regularized_v2/best.pt \
  --output outputs/reports/fer/scratch_r18_cbam_regularized_v2_test.json
fr-eval-face-id \
  --checkpoint checkpoints/face_id/scratch_r50_antialias_v2/best.pt \
  --output outputs/reports/face_id/scratch_r50_antialias_v2_test.json
fr-eval-fer \
  --config configs/fer/pretrained_r34_imagenet.yaml \
  --checkpoint checkpoints/fer/pretrained_r34_imagenet_v1/best.pt \
  --output outputs/reports/fer/pretrained_r34_imagenet_v1_test.json
fr-eval-face-id \
  --config configs/face_id/pretrained_r50_imagenet.yaml \
  --checkpoint checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2/best.pt \
  --output outputs/reports/face_id/pretrained_r50_imagenet_freeze_fix_v2_test.json

# M2-Core-0 全量 8 强度；默认读取 Test split 和 inner_face_mask
fr-generate-baseline

# 冻结 scratch 评测器，汇总 8 档结果并生成 JSON/CSV/Pareto PNG
fr-eval-joint --config configs/eval/joint_pareto.yaml

# M2-Core-1 v3 历史复现：配置支持 11 档；实际只完成三点验收，质量尚未补跑
fr-train-cgan --config configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml
fr-generate-cgan \
  --config configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml \
  --checkpoint checkpoints/anonymizer/cgan_alpha_v3_ada_statfix/best.pt \
  --calibration-path checkpoints/anonymizer/cgan_alpha_v1/auxiliary_calibration.pt \
  --batch-size 96 --workers 16
fr-eval-joint --config configs/eval/joint_cgan_alpha_v3_ada_statfix.yaml
fr-eval-quality --config configs/eval/quality_cgan_alpha_v3_ada_statfix.yaml

# M2-Core-1 v4：冻结 RepVGG 连续 AU 监督，独立目录，先训练后生成三档
# 正式运行需先完成 Git/数据/目录检查，使用 screen 和 outputs/logs 日志。
fr-train-cgan --config configs/anonymizer/cgan_alpha_v4_au.yaml
fr-generate-cgan \
  --config configs/anonymizer/cgan_alpha_v4_au.yaml \
  --checkpoint checkpoints/anonymizer/cgan_alpha_v4_au/best.pt \
  --calibration-path checkpoints/anonymizer/cgan_alpha_v1/auxiliary_calibration.pt \
  --batch-size 96 --workers 16
fr-eval-joint --config configs/eval/joint_cgan_alpha_v4_au.yaml
fr-eval-quality --config configs/eval/quality_cgan_alpha_v4_au.yaml

# M2-Core-1 v5：独立 AU 条件；验证每图三档，代理按路径/seed 固定
fr-train-cgan --config configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml
fr-generate-cgan \
  --config configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml \
  --checkpoint checkpoints/anonymizer/cgan_alpha_v5_au_conditioned/best.pt \
  --batch-size 96 --workers 16
fr-eval-joint --config configs/eval/joint_cgan_alpha_v5_au_conditioned.yaml

# v4/v5 同代理三点比较：同时生成两版，AU 从保存后重新读回的 PNG 计算
# 默认配对目录已存在时拒绝覆盖；复跑应指定新输出/报告目录并匹配评测配置。
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --audit-only
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py
fr-eval-joint --config configs/eval/joint_cgan_v4_paired_v4_v5.yaml
fr-eval-joint --config configs/eval/joint_cgan_v5_paired_v4_v5.yaml

# v5 best/last：两份检查点使用同一代理条件；新目录，不改写 best.pt
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v5-best-last
fr-eval-joint --config configs/eval/joint_cgan_v5_best_paired.yaml
fr-eval-joint --config configs/eval/joint_cgan_v5_last_paired.yaml

# M2-Core-2：冻结 SD v1.5 主干训练 ControlNet，生成五档掩码重绘结果
/root/miniconda3/bin/python -m pip install -e '.[diffusion]'
fr-train-controlnet --config configs/anonymizer/controlnet_v1.yaml
fr-generate-controlnet \
  --checkpoint checkpoints/anonymizer/controlnet_v1/best \
  --batch-size 8 --workers 8
fr-eval-joint --config configs/eval/joint_controlnet_v1.yaml
fr-eval-quality --config configs/eval/quality_controlnet_v1.yaml
fr-benchmark-controlnet --strength 1.0 --batch-sizes 1 8

# 单档冒烟
fr-generate-baseline \
  --method gaussian --strength 11 --limit 32 \
  --output outputs/smoke/m2_canvas256_gaussian_sigma11

# 检查
/root/miniconda3/bin/python -m ruff check src tests scripts
/root/miniconda3/bin/python -m pytest
```

分类器冒烟可附加 `--epochs 1 --limit 70`，其 limit 子集尽量保持类别均衡。cGAN 的 `--limit` 选择前 N 个几何有效样本再划分内部 Val，不保证类别均衡；batch 96 冒烟使用 `--epochs 1 --limit 120` 和独立 smoke 目录，显式复用既有身份校准。冒烟指标不能当作正式结果。

AU 教师只保存在远端 `checkpoints/external/libreface/repvgg_disfa_all.pt`，SHA-256 为 `6b50fa3421de494fa6c4325477716b652878a27242ab37976d492e4c9fa0d8f5`，要求 `timm==1.0.9`。更改 AU 权重、模型或预处理版本需新建实验，不能直接续训旧 checkpoint。详细启动记录见 [v4 AU 实验](results/M2_CORE1_V4_AU_RESULTS.md)。

v5 在生成和延迟测量时也会加载 AU 教师。其 `conditioning_contract` 必须与配置一致；改变轮廓作用范围、条件分支、验证 alpha 或代理 seed 不能静默续训。v5 训练已完成，best epoch 21；运行和同代理配对比较见 [v5 AU 条件实验](results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md)。历史日志：

```bash
tail -n 20 outputs/logs/m2_cgan_v5_au_conditioned_20261209.log
tail -n 20 outputs/logs/m2_cgan_v4_v5_paired_eval.log
tail -n 20 outputs/logs/m2_cgan_v5_best_last_eval.log
```

配对产物在 `outputs/anonymized_cgan_v4_v5_paired/{v4,v5}/`，逐图代理映射、原始预测数组和验收报告在 `outputs/reports/validation/cgan_v4_v5_paired/`。两个联合评测配置仅改变实验名和产物路径，数据、M1/M3、阈值、预处理均一致。配对脚本的生成耗时只含 G 和合成，不能当作完整推理延迟。

v5 检查点比较独立保存到 `outputs/anonymized_cgan_v5_best_last/{best,last}/` 与 `outputs/reports/validation/cgan_v5_best_last/`；选模分解和复核记录见 [best/last 比较](results/M2_CORE1_V5_CHECKPOINT_COMPARISON.md)。`best.pt` 仍表示原配置下最低验证 total，而非事后 Test 最优。

## 运行产物

- 数据与几何缓存：`data/processed/`
- 最佳/最后模型及训练历史：`checkpoints/<module>/<experiment>/`
- 匿名图：`outputs/anonymized_canvas256/`
- 条件 GAN 匿名图：`outputs/anonymized_cgan_alpha_v1/`
- ControlNet 匿名图：`outputs/anonymized_controlnet_v1/`
- 评测报告：`outputs/reports/`

这些目录均被 Git 忽略，只保留在远端；同步代码时继续排除它们。

当前正式产物：

```text
checkpoints/fer/scratch_r18_cbam_regularized_v2/{best.pt,last.pt,history.json}
checkpoints/face_id/scratch_r50_antialias_v2/{best.pt,last.pt,history.json}
outputs/reports/fer/scratch_r18_cbam_regularized_v2_test.json
outputs/reports/face_id/scratch_r50_antialias_v2_test.json
checkpoints/fer/pretrained_r34_imagenet_v1/{best.pt,last.pt,history.json}
checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2/{best.pt,last.pt,history.json}
outputs/reports/fer/pretrained_r34_imagenet_v1_test.json
outputs/reports/face_id/pretrained_r50_imagenet_freeze_fix_v2_test.json
outputs/anonymized_canvas256/<run>/{manifest.json,<identity>/*.png}
checkpoints/anonymizer/controlnet_v1/{best,last}/
outputs/anonymized_controlnet_v1/controlnet_strength*/
outputs/reports/joint/m2_core2_controlnet_v1.{json,csv,png}
outputs/reports/quality/m2_core2_controlnet_v1.{json,csv}
outputs/reports/quality/m2_core2_controlnet_v1_latency.{json,csv}
outputs/reports/joint/m2_core0_scratch_canvas256_v2.{json,csv,png}
checkpoints/anonymizer/cgan_alpha_v1/{best.pt,last.pt,history.json,auxiliary_calibration.pt}
outputs/anonymized_cgan_alpha_v1/cgan_alpha*/{manifest.json,<identity>/*.png}
outputs/reports/joint/m2_core1_cgan_alpha_canvas256_v1.{json,csv,png}
checkpoints/anonymizer/controlnet_v1/{best,last}/
outputs/anonymized_controlnet_v1/controlnet_strength*/{manifest.json,<identity>/*.png}
outputs/reports/joint/m2_core2_controlnet_v1.{json,csv,png}
outputs/reports/quality/m2_core2_controlnet_v1.{json,csv}
```

旧 `scratch_r18_cbam`、`scratch_r50`、`pretrained_r50_imagenet_v1` 和 `outputs/anonymized/` 目录仅用于历史对照。M2 正式运行前确认 8 个目标目录不存在或为空，避免把不同代码版本的 PNG 混在同一目录；运行后核对各目录 `manifest.json` 的选中数、生成数、坐标域、画布尺寸和 `mask_source`。

## 常见问题

- `libEGL.so.1` 或 `libGLESv2.so.2` 缺失：安装前述两个系统包。
- `All AMP optimizer steps were skipped`：不要继续训练；检查精度设置和数值稳定性。当前 ArcFace 配置使用 BF16。
- 几何缓存中断：直接重跑相同命令，已有 NPZ 会自动跳过。
- SSH 默认配置出现权限报错：显式使用 `ssh -F ~/.ssh/config autodl-face-homework-4080s`。
- 同步源码时不要使用会删除远端文件的 `--delete`，并继续排除 `data/`、`checkpoints/`、`outputs/`。
- 正式 M2 比较必须使用共同样本集。当前 Pins Test 有 2,585 张具备几何缓存、6 张缺失；不得让不同方法各自形成不同的跳过集合。
- 新模型缓存统一放到数据盘的 `TORCH_HOME`/`HF_HOME`，部分历史缓存仍在 `/root/.cache/`，不要直接删除或迁移运行中的依赖；精确名称、来源和 SHA-256 见 `docs/implementation/reference/EXTERNAL_DEPENDENCIES.yaml`。

## v6 轮廓平滑衰减训练与配对评测

配置 `configs/anonymizer/cgan_alpha_v6_contour_decay.yaml`，训练提交 `5676f48`。2026-12-10 已完成 30 轮、best epoch 21 / last epoch 30 审计与四检查点同代理三点评测；历史 screen `m2_cgan_v6_contour_decay`、`m2_cgan_v5_v6_paired_eval` 均已结束。结果见 [v6 记录](results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)。

```bash
# 本机连接；不在本机运行模型或测试。
ssh -F ~/.ssh/config autodl-face-homework-4080s
cd /root/autodl-tmp/facial-recog-homework

# 以下在远端：只读查看已完成的日志。
tail -n 20 outputs/logs/m2_cgan_v6_contour_decay.log
tail -n 10 outputs/logs/m2_cgan_v5_v6_paired_eval.log

# 复现命令：正式目录已存在时配对脚本拒绝覆盖。
# 新复跑必须指定新的 --output-root / --report-root，并匹配四份联合配置路径。
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v5-v6 --audit-only
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v5-v6
fr-eval-joint --config configs/eval/joint_cgan_v5_best_paired_v5_v6.yaml
fr-eval-joint --config configs/eval/joint_cgan_v5_last_paired_v5_v6.yaml
fr-eval-joint --config configs/eval/joint_cgan_v6_best_paired_v5_v6.yaml
fr-eval-joint --config configs/eval/joint_cgan_v6_last_paired_v5_v6.yaml
```

本机系统 SSH 配置出现 owner/permissions 错误时，`-F ~/.ssh/config` 可直接使用用户配置，不修改系统配置或 SSH 别名。v6 启动脚本在远端 `/root/autodl-tmp/tmp/run_cgan_v6.sh`，已运行时不要重复执行。训练输出在 `checkpoints/anonymizer/cgan_alpha_v6_contour_decay/`，启动/退出记录在 `outputs/reports/validation/cgan_v6_training/`。

v6 history 的 `expression` 是逐图归一化的未加权均值，实际加入总损失的是 `expression_weighted`。`expression_weight_mean` 三档为 12/5.25/3，混合 alpha 训练下理论均值约 6.3，不能把两个均值的乘积当作加权损失。

四检查点评测运行提交 `da6a701`。生成图保留于 `outputs/anonymized_cgan_v5_v6_paired/{v5_best,v5_last,v6_best,v6_last}/`；训练审计、配对 hash、AU 数组及汇总在 `outputs/reports/validation/cgan_v5_v6_paired/`，最终验收为 `checkpoint_comparison.json`。联合报告为 `outputs/reports/joint/m2_core1_cgan_{v5_best,v5_last,v6_best,v6_last}_paired_v5_v6.{json,csv,png}`。远端一次性验收脚本 `/root/autodl-tmp/tmp/summarize_cgan_v5_v6.py` 检查全量 v5 重放、共享输入与评测协议，并计算身份分组配对 bootstrap；原始产物不得同步回本地。

## v7 AU 区域空间调制训练与配对评测

训练配置 `configs/anonymizer/cgan_alpha_v7_spatial_au.yaml`，训练提交 `ad870d9`，2026-12-10 01:48:13–03:00:10 +08:00 完成 30 轮，best epoch 20 / last epoch 30。保留 v6 数据和损失，仅调整 AU 注入；结果见 [v7 记录](results/M2_CORE1_V7_SPATIAL_AU_RESULTS.md)。

```bash
# 历史训练 screen 已结束；查看保留日志。
ssh -F ~/.ssh/config autodl-face-homework-4080s \
  'tail -n 30 /root/autodl-tmp/facial-recog-homework/outputs/logs/m2_cgan_v7_spatial_au.log'
```

启动脚本在远端 `/root/autodl-tmp/tmp/run_cgan_v7.sh`，已运行时不要重复执行。checkpoint 为 `checkpoints/anonymizer/cgan_alpha_v7_spatial_au/`；启动、首轮验收和退出报告保存在 `outputs/reports/validation/cgan_v7_training/`，退出文件已记录成功完成。AU 区域 version 3 合同必须一致，不能把 v6 checkpoint 直接作为 v7 加载。


v6/v7 四检查点评测代码 `99bec6f`，配置 `4fb2bfc`，全部区域无交集的边界修复及最终运行提交 `533dace`。复现入口如下；生成脚本拒绝覆盖现有目录，复跑时须设置新的 `--output-root`、`--report-root` 并匹配新的联合配置，不能覆盖已验收结果。

```bash
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v6-v7 --audit-only
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v6-v7
fr-eval-joint --config configs/eval/joint_cgan_v6_best_paired_v6_v7.yaml
fr-eval-joint --config configs/eval/joint_cgan_v6_last_paired_v6_v7.yaml
fr-eval-joint --config configs/eval/joint_cgan_v7_best_paired_v6_v7.yaml
fr-eval-joint --config configs/eval/joint_cgan_v7_last_paired_v6_v7.yaml
```

启动/验收脚本为远端 `/root/autodl-tmp/tmp/run_cgan_v6_v7_eval.sh`、`run_cgan_v6_v7_acceptance.sh`，汇总脚本 `summarize_cgan_v6_v7.py`。正式图片在 `outputs/anonymized_cgan_v6_v7_paired/{v6_best,v6_last,v7_best,v7_last}/`；训练审计、固定配对、AU 数组和验收摘要在 `outputs/reports/validation/cgan_v6_v7_paired/`，联合报告在 `outputs/reports/joint/m2_core1_cgan_{v6_best,v6_last,v7_best,v7_last}_paired_v6_v7.{json,csv,png}`。

首次完整生成在全零 AU 区域样本上中止，失败目录及日志已加 `_failed_empty_regions` 后缀原样保留，不属于正式结果。全 Pins 预检及修复后 batch 96 验证在 `outputs/reports/validation/cgan_v7_pins_geometry/`；只有 1 张三区域全零，保留该样本及原内脸掩码，以零 AU 空间调制生成，没有改变共同测试集。

正式评测 screen `m2_cgan_v6_v7_paired_eval` 与验收 screen `m2_cgan_v6_v7_acceptance` 已于 2026-12-10 04:02 +08:00 完成。全量 v6 重放精确复现，最终报告 `checkpoint_comparison.json` 已验收；结果见 [v7 记录](results/M2_CORE1_V7_SPATIAL_AU_RESULTS.md)。


## v8：基于 v6 的 64 通道容量训练与评测

配置 `configs/anonymizer/cgan_alpha_v8_capacity64.yaml`，训练提交 `59dd483`。仅 G 32→64，其余沿用 v6；batch 96 冒烟峰值 allocated 10.662 GiB，无需降低 batch。2026-12-10 04:57:44–06:17:59 +08:00 完成 30 轮，best epoch 22 / last epoch 30，结果见 [v8 记录](results/M2_CORE1_V8_CAPACITY_RESULTS.md)。

```bash
# 历史训练 screen 已结束。
ssh -F ~/.ssh/config autodl-face-homework-4080s \
  'tail -n 30 /root/autodl-tmp/facial-recog-homework/outputs/logs/m2_cgan_v8_capacity64.log'
```

启动脚本 `/root/autodl-tmp/tmp/run_cgan_v8.sh` 会检查训练提交、干净工作树、v6 控制变量和冒烟结果，拒绝覆盖已有输出，不要重复启动。正式 checkpoint 在 `checkpoints/anonymizer/cgan_alpha_v8_capacity64/`，启动/首轮/退出报告在 `outputs/reports/validation/cgan_v8_training/`；退出文件已记录成功完成。权重形状与 v6 不同，不可把 v6 checkpoint 直接加载到 v8。


v6/v8 配对评测代码/测试 `b72bca4`、配置及运行提交 `e6122b2`。生成脚本拒绝覆盖已有输出；复跑时指定新的输出/报告目录并匹配联合配置。

```bash
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v6-v8 --audit-only
/root/miniconda3/bin/python scripts/eval/compare_cgan_v4_v5.py --comparison v6-v8
fr-eval-joint --config configs/eval/joint_cgan_v6_best_paired_v6_v8.yaml
fr-eval-joint --config configs/eval/joint_cgan_v6_last_paired_v6_v8.yaml
fr-eval-joint --config configs/eval/joint_cgan_v8_best_paired_v6_v8.yaml
fr-eval-joint --config configs/eval/joint_cgan_v8_last_paired_v6_v8.yaml
```

远端启动/验收脚本为 `/root/autodl-tmp/tmp/run_cgan_v6_v8_eval.sh`、`run_cgan_v6_v8_acceptance.sh`，汇总为 `summarize_cgan_v6_v8.py`。图片在 `outputs/anonymized_cgan_v6_v8_paired/{v6_best,v6_last,v8_best,v8_last}/`；训练审计、配对 hash、AU 数组及最终验收在 `outputs/reports/validation/cgan_v6_v8_paired/`，联合报告为 `outputs/reports/joint/m2_core1_cgan_{v6_best,v6_last,v8_best,v8_last}_paired_v6_v8.{json,csv,png}`。全部原始产物只保存在远端。

2026-12-10 15:20:37–15:32:57 +08:00 完成正式生成、四份联合报告与最终验收，screen `m2_cgan_v6_v8_paired_eval` / `m2_cgan_v6_v8_acceptance` 已结束。v6 的 15,510 张图片、AU 数组和全部指标精确复现；最终结果见 [v8 记录](results/M2_CORE1_V8_CAPACITY_RESULTS.md)。

## 完整 RGB 输入实验

配置 `configs/anonymizer/cgan_full_rgb_input.yaml`，基线为 v6，唯一变化是完整 RGB 输入。使用独立目录从头训练，不能将旧遮挡输入 checkpoint 直接用于完整 RGB 推理；合同会拒绝此操作。

```bash
python -m facial_recog.cli.train_cgan --config configs/anonymizer/cgan_full_rgb_input.yaml
python scripts/eval/compare_cgan_inputs.py --audit-only
python scripts/eval/compare_cgan_inputs.py
fr-eval-joint --config configs/eval/joint_cgan_masked_rgb_best_input_comparison.yaml
fr-eval-joint --config configs/eval/joint_cgan_masked_rgb_last_input_comparison.yaml
fr-eval-joint --config configs/eval/joint_cgan_full_rgb_best_input_comparison.yaml
fr-eval-joint --config configs/eval/joint_cgan_full_rgb_last_input_comparison.yaml
```

正式训练必须在 `screen` 内启动并记录提交，日志为 `outputs/logs/m2_cgan_full_rgb_input.log`；运行状态及原始产物路径见 [结果](results/M2_CORE1_FULL_RGB_INPUT_RESULTS.md)。上述命令是复现入口，不表示已经运行；重复评测须更换独立输出与报告目录。

### 内脸跳接门控实验

配置 `configs/anonymizer/cgan_full_rgb_gated_skips.yaml`；配对入口 `python scripts/eval/compare_cgan_skips.py`，比较完整 RGB 与门控各 best/last。联合评测配置为 `configs/eval/joint_cgan_{full_rgb_best,full_rgb_last,gated_skips_best,gated_skips_last}_skip_comparison.yaml`，逐项调用 `python -m facial_recog.cli.eval_joint --config ...`。产物使用独立 `cgan_full_rgb_gated_skips` 路径，详见结果文档。

### 结构跳接与 RGB 深层分离

新配置 `configs/anonymizer/cgan_structure_rgb_bottleneck.yaml` 保持 30 轮 scheduler 预算，但 trainer 第 3 轮无条件保存并退出。首次运行 `python -m facial_recog.cli.train_cgan --config configs/anonymizer/cgan_structure_rgb_bottleneck.yaml`，不能用 `--epochs 3` 替代门禁，以免把 cosine 周期缩短为三轮。

先检查独立 checkpoint 目录中的 `diagnostic_gate.json`、`diagnostic_epoch_003.pt`、history 和 scheduler。只有门禁通过且已汇报后，才可使用同配置加 `--resume checkpoints/anonymizer/cgan_structure_rgb_bottleneck/diagnostic_epoch_003.pt` 继续；失败 history 会在首个训练 step 前拒绝续训。详见结构/RGB 分离方案和结果记录。

完成 30 轮并核验 `continuation_exit.json` 后，运行 `python scripts/eval/compare_cgan_structure_rgb.py --audit-only`。审计分别使用 v6 的 total 和新模型的 non_adv_total 选模，核验三轮暂停、门禁和续训状态的完整证据，再生成配对结果。

```bash
python scripts/eval/compare_cgan_structure_rgb.py
python -m facial_recog.cli.eval_joint --config configs/eval/joint_cgan_v6_best_structure_rgb_comparison.yaml
python -m facial_recog.cli.eval_joint --config configs/eval/joint_cgan_v6_last_structure_rgb_comparison.yaml
python -m facial_recog.cli.eval_joint --config configs/eval/joint_cgan_structure_rgb_best_structure_rgb_comparison.yaml
python -m facial_recog.cli.eval_joint --config configs/eval/joint_cgan_structure_rgb_last_structure_rgb_comparison.yaml
```

产物前缀为 `outputs/anonymized_cgan_structure_rgb_bottleneck_paired/` 和 `outputs/reports/validation/cgan_structure_rgb_bottleneck_paired/`；联合报告使用 `m2_core1_cgan_{label}_structure_rgb_comparison`。这些是复现入口，是否已运行以结果文档为准。

本次结构/RGB 分离训练于 2026-12-10 21:29:58 +08:00 完成，配对评测于 21:42:27 完成；screen 已退出。训练提交 `e1d0b3f`，评测提交 `ed2d7a0`；远端执行脚本为 `/root/autodl-tmp/tmp/run_cgan_structure_rgb_eval.sh`，最终验收脚本为 `summarize_cgan_structure_rgb.py`。已存在的配对输出不可覆盖；复跑必须另选目录及对应配置。

## 当前 v6 冻结权重复现

当前主结果使用 `cgan_alpha_v6_contour_decay/best.pt`（epoch 21），对应配置必须显式指定。辅助身份校准仍来自配置中的 `cgan_alpha_v1/auxiliary_calibration.pt`，AU 教师和 M1/M3 权重保持冻结。以下示例在同一仓库根目录运行，在新目录完成三档 Test 生成及联合评测；已存在的目录会使子 shell 停止。

```bash
(
  set -e
  test ! -e outputs/reproductions/cgan_v6_best_test
  fr-generate-cgan \
    --config configs/anonymizer/cgan_alpha_v6_contour_decay.yaml \
    --checkpoint checkpoints/anonymizer/cgan_alpha_v6_contour_decay/best.pt \
    --split test --batch-size 96 --workers 8 \
    --output outputs/reproductions/cgan_v6_best_test

  python - <<'PY'
from pathlib import Path
import yaml

root = Path("outputs/reproductions/cgan_v6_best_test")
report_root = root / "reports"
report_root.mkdir(exist_ok=False)
source = Path("configs/eval/joint_cgan_v6_best_structure_rgb_comparison.yaml")
config = yaml.safe_load(source.read_text())
config["experiment"] = "M2-cGAN-v6-best-test-reproduction"
config["anonymized"]["root"] = str(root)
config["output"] = {
    key: str(report_root / f"joint.{extension}")
    for key, extension in (("report", "json"), ("table", "csv"), ("plot", "png"))
}
(report_root / "joint.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY

  fr-eval-joint --config outputs/reproductions/cgan_v6_best_test/reports/joint.yaml
)
```

此流程只复现 v6 best 的三点 Test，不产生新的质量或训练证据。完整四检查点 Test 用 `compare_cgan_structure_rgb.py`；Val 用下一节的独立配置。换 split 时同时修改生成、联合配置、质量配置及参考缓存，不能仅改目录名。

## cGAN Val 补齐

用户已结束 cGAN 迭代；此入口只评测冻结的 v6 与结构/RGB 模型 best/last，不训练。先运行独立 GPU 冒烟，再冻结资产和启动正式生成：

```bash
python scripts/eval/audit_cgan_val.py preflight
python scripts/eval/compare_cgan_structure_rgb.py --split val --output-root outputs/val/anonymized/cgan_paired --report-root outputs/reports/val/cgan_paired
python -m facial_recog.cli.eval_joint --config configs/eval/joint_val_v6_best.yaml
python -m facial_recog.cli.eval_joint --config configs/eval/joint_val_v6_last.yaml
python -m facial_recog.cli.eval_joint --config configs/eval/joint_val_structure_rgb_best.yaml
python -m facial_recog.cli.eval_joint --config configs/eval/joint_val_structure_rgb_last.yaml
python -m facial_recog.cli.eval_quality --config configs/eval/quality_cgan_val.yaml
python scripts/eval/audit_cgan_val.py complete
```

新结果仅在 `outputs/val/` / `outputs/reports/val/`；Val 参考缓存和再检测缓存与 Test 隔离。既有 preflight/completion 或生成目录会阻止覆盖；复跑需明确另设目录。当前执行状态见 [Val 结果](results/M2_CGAN_VAL_RESULTS.md)。

已于 2026-12-10 23:11:06–23:26:43 +08:00 按提交 `4cfa737` 完成，退出码 0、screen `m2_cgan_val` 已结束。远端启动脚本 `/root/autodl-tmp/tmp/run_cgan_val.sh`、冒烟脚本 `/root/autodl-tmp/tmp/cgan_val_smoke.py`；主日志 `outputs/logs/complete_cgan_val.log`。`outputs/reports/val/cgan_completion.json` 为完整审计摘要，含四检查点每档指标及对应内部 Val history；`cgan_preflight.json` 记录 168 份冻结文件 hash。临时测试工作树已核验无占用、与正式代码一致后清理，数据及全部评测产物保留。

## 主分支与同步

`codex/cgan-val-completion` 的全部 51 个增量提交已通过 merge commit `3e68e55` 合入 `main`，实验分支与原始提交继续保留。新增文档在 main 维护；原训练/评测记录中的提交号表示当时实际运行版本，不替换成后来的文档或合并提交。

同步时先核对本地与远端工作树，只同步源码、配置、测试、文档和必要的 Git 元数据；禁止覆盖 `data/`、`checkpoints/`、`outputs/`。两份 `docs/proposals/project_proposal.{pdf,tex}` 按用户要求保持未提交，不进入 bundle 或暂存列表。主分支验收包含代码与已验证分支的差异检查、严格配置、Markdown 链接及文档命令检查；代码未变化时沿用已完成的 282 项测试和 GPU 验收记录。

## ControlNet Pins Val 与 0.05 扫描

按[协议](decisions/M2_CONTROLNET_VAL_PROTOCOL.md)先验收五档，再扫描 0.60～0.95 八档，所有输出留在远端。验证与正式运行均使用持久盘缓存；以下入口拒绝覆盖已存在的正式产物，不用于直接重启已完成运行。

```bash
cd /root/autodl-tmp/facial-recog-homework
bash scripts/eval/run_controlnet_val.sh > outputs/logs/controlnet_val_dense_band.log 2>&1
```

正式执行应放入独立 `screen`。生成 batch=8、联合 batch=256、AU batch=96、FID batch=64；固定 seed=42，每图种子为几何有效 manifest 顺序索引加 seed。AU 入口 `python -m facial_recog.cli.eval_au` 使用严格联合配置、v6 的 AU 教师定义以及既有原图 AU 数组。`scripts/eval/smoke_controlnet_val.py` 在独立目录检查这些正式 batch 和原图旁路像素。

结果与完成审计：`outputs/reports/val/controlnet_v1/{baseline,dense_band}/completion.json`；逐图联合/AU NPZ 和完整 JSON 同目录。原始 PNG 为 `outputs/val/anonymized/controlnet_v1/`。本轮进度见[结果记录](results/M2_CONTROLNET_VAL_RESULTS.md)。

本轮按用户范围补充保留已完成三档后恢复：`bash scripts/eval/run_controlnet_val.sh --resume-baseline`。该入口要求 `scope_amendment.json` 并校验旧资产与已完成 PNG；新日志为 `controlnet_val_dense_band.log`，新 screen 为 `m2_controlnet_val_band`。旧全区间队列日志保留作追溯，未执行原 21 档扫描。

2026-12-11 04:31:45 +08:00 已完成并退出（code=0），上述 screen 已结束。生成/评测提交 `b5ce826`，最终审计 `7bb3eea`。查看结果直接读取两份 `completion.json` 和根目录 `process_scope_exit.json`；原有目录已完成，不能原样重跑入口覆盖产物。新实验需配置独立目录，并相应调整审计的输出根目录。

## ControlNet 轻量采样消融

固定第 12 轮 best、strength=0.80 和既有 Pins Val 共同子集，六组定义见[协议](decisions/M2_CONTROLNET_SAMPLING_ABLATIONS.md)。源码、配置及完整测试通过后，在独立 screen 中运行：

```bash
cd /root/autodl-tmp/facial-recog-homework
bash scripts/eval/run_controlnet_sampling.sh > outputs/logs/controlnet_sampling.log 2>&1
```

入口先冻结资产，再逐组生成和做联合/AU，最后统一 FID/再检测与完成审计。新原始产物位于 `outputs/val/anonymized/controlnet_sampling/`、`outputs/reports/val/controlnet_sampling/`。配置里的新 checkpoint 目录仅用于隔离误用训练入口；正式生成显式加载既有 `controlnet_v1/best`，没有新训练。入口拒绝已存在预检，不能原样重跑覆盖；查看状态读取 `process_exit.json` 和 `completion.json`。

2026-12-11 09:08:52–10:02:56 +08:00 已完成，退出码 0。正式提交 `f9c591e`，完成审计 `984acaf`，screen `m2_controlnet_sampling` 已结束。当前仅将 `controlnet_sampling_cfg4p5.yaml` 作为整体 ECR 优先的候选；原始默认配置不变，结果与类别限制见[采样消融结果](results/M2_CONTROLNET_SAMPLING_RESULTS.md)。

## cGAN 双 M3 同图验证

使用已有 v6 best / 结构-RGB best 的 Test、Val 三档 PNG，对照 scratch M3 epoch 49 与预训练 M3 epoch 39。正式 batch=256，入口依次为：

```bash
python scripts/eval/compare_cgan_m3_evaluators.py preflight
python scripts/eval/compare_cgan_m3_evaluators.py smoke
python scripts/eval/compare_cgan_m3_evaluators.py run
```

本次独立工作树 `/root/autodl-tmp/tmp/cgan_m3_evaluator`，分支 `codex/cgan-m3-evaluator-validation`；不切换已有 ControlNet 主工作树。资产目录指向原项目，缓存和临时文件仍放持久盘。启动脚本 `/root/autodl-tmp/tmp/run_cgan_m3_evaluator.sh`，screen `cgan_m3_evaluator_comparison`，日志 `outputs/logs/cgan_m3_evaluator_comparison.log`。运行提交 `cc98e86`。

原始报告只在 `outputs/reports/validation/cgan_m3_evaluator_comparison/`：`preflight.json` 冻结文件 hash，`smoke/acceptance.json` 记录显存，`{test,val}/` 含双评测器 JSON/CSV/PNG/NPZ 与实际配置，`completion.json` 汇总重放、M1 不变及最终 hash 审计。入口拒绝覆盖已存在产物；查看结果直接读报告，复跑需另设目录并同步修改配置和脚本输出根目录。解释边界见[结果文档](results/M2_CGAN_M3_EVALUATOR_RESULTS.md)。

2026-12-11 11:06:16～11:15:02 +08:00 已全部完成，退出码 0。31,173 份冻结文件 hash 不变、四组 scratch 精确重放和 M1 隐私不变均通过，完成状态为 `completed`；无需重新运行入口。

## 五套 M3 固定几何复评

运行根为 `/root/autodl-tmp/tmp/m3_external_evaluators`，其中 `data`、`checkpoints`、`outputs` 指向项目数据盘。主工作树继续用于 ControlNet。源码、配置及运行提交归 Git，资产归 `/root/autodl-tmp/m3_external_assets`。模型、文件名、URL 与 SHA256 见[资产登记](reference/EXTERNAL_DEPENDENCIES.yaml)。取得官方文件后按运行配置命名；每次载入都校验 SHA256。源码暂存脚本只请求固定 Git 提交。单独放置 timm，保持项目训练环境的 1.0.9 可用。

```bash
cd /root/autodl-tmp/tmp/m3_external_evaluators
assets=/root/autodl-tmp/m3_external_assets
export TMPDIR=/root/autodl-tmp/tmp PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
/root/miniconda3/bin/python scripts/eval/external/prepare_sources.py "$assets/vendor_v2"
/root/miniconda3/bin/python -m pip install --no-deps --target "$assets/timm0916" timm==0.9.16
/root/miniconda3/bin/ruff check src tests scripts
PYTHONPATH=src /root/miniconda3/bin/python -m pytest -q tests/test_external_evaluators.py tests/test_config.py tests/test_joint_eval.py
PYTHONPATH=src /root/miniconda3/bin/python -m pytest -q
```

已准备好的环境直接执行以下阶段。复现时为每一条命令传入同一个全新 `--report-dir outputs/reports/val/<实验名>`。默认目录专用于本轮。先读 smoke、FER 混淆矩阵和 Val 原图诊断，再启动后两阶段。

```bash
bash scripts/eval/external/stage.sh freeze
bash scripts/eval/external/stage.sh smoke
bash scripts/eval/external/stage.sh validate
bash scripts/eval/external/stage.sh val
bash scripts/eval/external/stage.sh report
```

所有命令从工作树根运行。程序核对冻结指纹后按阶段继续；Val 中断时重复 `val`，已有完整 NPZ 以清单路径、身份和冻结协议校验，未完成的档位重新计算。对同一目录的并发执行受进程锁保护。整次独立复跑重新冻结数据，不覆盖历史报告。检查阶段记录中的 commit、CUDA、包版本、文件指纹，并保留 `outputs/logs/` 下的执行日志。

`predictions/fer_test.npz` 和 `predictions/pins_val.npz` 含 paths、labels、锁定框、各模型七列后验以及 Py-Feat AU/VA；每个匿名档有同格式分片。顺序见[协议](decisions/M3_EXTERNAL_EVALUATION.md)。`phase_one.json`、`agreement.png`、`original_cases.csv` 给出原图诊断；`summary/results.json`、`utility.csv`、`paired_differences.csv`、`cases.csv`、`pareto.png`、`utility.png` 给出成对结果。AU 的第 1～20 列依次为 01/02/04/05/06/07/09/10/11/12/14/15/17/20/23/24/25/26/28/43；VA 为 valence、arousal。原始产物仅保存于算力端。

正式结果目录为 `outputs/reports/val/m3_external_v2`。运行 `report` 后用同一工作树执行附加配对审计。该命令读取已有预测和历史 LibreFace NPZ，不调用推理。

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /root/miniconda3/bin/python scripts/eval/external/paired_audit.py outputs/reports/val/m3_external_v2
```

最终验收读取每档历史 `joint.npz` 或双 M3 分片，比较完整逐图七列概率、路径、身份、完整隐私字典，并重新核验全部冻结输入。完成标志为新目录中的 `completion.json`；文件记录原始产物 SHA256。

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /root/miniconda3/bin/python scripts/eval/external/accept.py outputs/reports/val/m3_external_v2
```

## GeoAnon 冻结推理

在项目根目录执行。推理使用数据盘独立环境，M1、五套 M3 和 AU 使用原评测环境。历史实验的依赖和权重保留在各自目录。

```bash
source scripts/geoanon/environment.sh
/root/miniconda3/bin/python scripts/geoanon/prepare_assets.py --hub https://hf-mirror.com
bash scripts/geoanon/prepare_env.sh
py=/root/autodl-tmp/geoanon/env/bin/python
"$py" -m facial_recog.cli.generate_geoanon bank
"$py" -m facial_recog.cli.generate_geoanon select --output outputs/reports/val/geoanon_v1/selections
bash scripts/geoanon/run_stage.sh pilot
bash scripts/geoanon/run_stage.sh paired
# 首版 50 张配对验收选定 null
screen -dmS geoanon_full bash -c 'bash scripts/geoanon/run_stage.sh full null > outputs/logs/geoanon_full.log 2>&1'
```

阶段使用新目录。每个生成目录含 `attempts.jsonl`、`manifest.json` 和按输入路径命名的 PNG。代表图的原图、控制图、融合权重和最终图在 `outputs/val/anonymized/geoanon_v1/pilot/review/null/`。小样本对照图在 `outputs/reports/val/geoanon_v1/paired/comparison.jpg`，联合、AU 和重检测报告位于同目录。全量结论见[GeoAnon 结果](results/M2_GEOANON_RESULTS.md)。

全量运行以 `outputs/reports/val/geoanon_v1/full/completion.json` 落盘作为审计完成标志。另存的 `redetection_failures.json` 列出这一轮 GeoAnon 重检测失败的五张图，在远端可重绘其对照图。

```bash
report=outputs/reports/val/geoanon_v1/full
/root/miniconda3/bin/python scripts/geoanon/compare_samples.py --report "$report" --pilot "$report/redetection_failures.json"
```

## GeoAnon 表情诊断

算力机从项目根目录运行。下例在新目录复现指定三行，每行两次扩散。已有产物可直接用后两条离线检查命令重绘。

```bash
source scripts/geoanon/environment.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/root/autodl-tmp/geoanon/env/bin/python
report=outputs/reports/val/geoanon_v1/expression_diagnostic
"$py" scripts/geoanon/diagnose_expression.py --output "$report"
"$py" scripts/geoanon/inspect_expression.py --output "$report"
/root/autodl-tmp/geoanon/diagnostic_assets/crop_env/bin/python scripts/geoanon/compare_detection_crops.py --output "$report"
```

裁剪检查使用独立 CPU 环境、Face-Adapter 发布的检测 ONNX 和 InsightFace 0.7.3 原版 `RetinaFace` 解码器（该版本的 ModelRouter 将九输出 SCRFD 路由到此类）。在新算力机上，先准备 GeoAnon 主环境，再准备以下独立依赖。下载地址固定到对应发布版本，检查脚本启动时校验权重和解码器的 SHA-256。

```bash
source scripts/geoanon/environment.sh
assets=/root/autodl-tmp/geoanon/diagnostic_assets
mkdir -p "$assets"
/root/miniconda3/bin/python -m venv --system-site-packages "$assets/crop_env"
"$assets/crop_env/bin/python" -m pip install numpy==1.26.4 opencv-python==4.11.0.86 onnx==1.17.0 onnxruntime==1.20.1
curl -fL --retry 2 -o "$assets/scrfd.verified.onnx" https://hf-mirror.com/FaceAdapter/FaceAdapter/resolve/8b400d3774aec840910933255c28dc4e8eabdbcf/third_party/models/antelopev2/scrfd_10g_bnkps.onnx
curl -fL --retry 2 -o "$assets/insightface-0.7.3.tar.gz" https://files.pythonhosted.org/packages/0b/8d/0f4af90999ca96cf8cb846eb5ae27c5ef5b390f9c090dd19e4fa76364c13/insightface-0.7.3.tar.gz
(cd "$assets" && echo 'f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7  insightface-0.7.3.tar.gz' | sha256sum --check)
tar -xOzf "$assets/insightface-0.7.3.tar.gz" insightface-0.7.3/insightface/model_zoo/retinaface.py > "$assets/retinaface.py"
```

### 第 1 行外观对照

复现使用独立的新输出目录；首次运行会筛选 StyleGAN2 候选并按已记录的代理 seed 84 生成两张图。核查已有产物只需执行评分命令，原始报告位于 `outputs/reports/val/geoanon_v1/row1_appearance`。

```bash
source scripts/geoanon/environment.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MAX_JOBS=2
py=/root/autodl-tmp/geoanon/env/bin/python
report=outputs/reports/val/geoanon_v1/row1_appearance_replay
"$py" scripts/geoanon/screen_appearance_proxies.py --output "$report"
"$py" scripts/geoanon/row1_appearance.py --output "$report"
/root/miniconda3/bin/python scripts/geoanon/score_row1_appearance.py --output "$report"
```

### GeoAnon v2 固定 50 张

在数据盘准备好 v1 的代理、几何、50 张配对产物和冻结的 M3 归档。v2 复用上文裁剪核查环境的 ONNX Runtime 1.20.1，两个新增权重在载入时核对 SHA-256。以下命令用于新目录首次复现，历史配对结果保存在 `outputs/reports/val/geoanon_v2/paired/`。

```bash
source scripts/geoanon/environment.sh
selector=/root/autodl-tmp/geoanon/selector
mkdir -p "$selector"
curl -fLsS --retry 2 -o "$selector/buffalo_s.onnx" https://hf-mirror.com/immich-app/buffalo_s/resolve/0ff1751885575e62e084dff70549ce24a11fa5dc/recognition/model.onnx
curl -fLsS --retry 2 -o "$selector/genderage.onnx" https://hf-mirror.com/FaceAdapter/FaceAdapter/resolve/8b400d3774aec840910933255c28dc4e8eabdbcf/third_party/models/antelopev2/genderage.onnx
bash scripts/geoanon/run_v2.sh screen
bash scripts/geoanon/run_v2.sh bank
bash scripts/geoanon/run_v2.sh plan
screen -dmS geoanon_v2_paired bash -c 'bash scripts/geoanon/run_v2.sh generate > outputs/logs/geoanon_v2_generate.log 2>&1 && bash scripts/geoanon/run_v2.sh evaluate > outputs/logs/geoanon_v2_evaluate.log 2>&1'
```

确认 `paired/completion.json` 写入后，执行 `bash scripts/geoanon/run_v2.sh report` 生成离线测量与对照图。原始代理库位于 `data/processed/geoanon_v2/proxies/`。选择依据在 `outputs/reports/val/geoanon_v2/plan50.json`，B/C 清单位于 `outputs/val/anonymized/geoanon_v2/paired/{random,compatible}/geoanon_null/`。兼容性入口使用 `generate --mode null --proxy-plan <plan>`，传入与选择方案相同的 `--selection` 和 v2 配置。

### 单帧代理表情迁移 · 仅 Pins Val

在 `codex/geoanon` 项目根目录运行，使用现有几何、v2 代理、v1 配对子集与冻结评测环境。首次复现使用干净的实验目录。已完成的 `portrait_val` 目录不可覆盖。依赖主环境、外部评测 vendor 和 v2 独立 ONNX Runtime，版本与来源见[实验记录](results/M2_PORTRAIT_VAL.md)。历史上界仅求聚合计数。

```bash
source scripts/geoanon/environment.sh
bash scripts/portrait_val/run.sh history
root=/root/autodl-tmp/portrait_val
mkdir -p "$root/validated/vit" "$root/upstream"
curl -fLsS --retry 3 https://codeload.github.com/KlingAIResearch/LivePortrait/tar.gz/9b294b3d0536135442ea73cb01e6cb3ca7029dd3 -o "$root/lp.tar.gz"
tar -xzf "$root/lp.tar.gz" -C "$root/upstream" --strip-components=1 --wildcards '*/src' '*/LICENSE'
/root/miniconda3/bin/python - <<'PY'
from pathlib import Path
import subprocess
from scripts.portrait_val.protocol import ASSETS, LOCK, read
from scripts.portrait_val.adapter import verify_weights
lock=read(LOCK)
for file in lock['files']:
    if Path(file).is_absolute():
        continue
    base=lock['teacher' if file.startswith('vit/') else 'weights']
    url=base.replace('huggingface.co','hf-mirror.com')+'/'+Path(file).name
    subprocess.run(['curl','-fLsS','--retry','3',url,'-o',ASSETS/'validated'/file],check=True)
verify_weights()
PY
bash scripts/portrait_val/run.sh cache
bash scripts/portrait_val/run.sh ten
```

在 `outputs/reports/val/portrait_val/check10.png` 核查固定十图的原图、自重建、三个匿名结果、动作裁剪、代理裁剪、初稿与叠加五点的原框。通过后只新增另 40 张，同时按 selection50 重排十图。以下命令按顺序分进程执行。

```bash
bash scripts/portrait_val/run.sh fifty
bash scripts/portrait_val/run.sh evaluate
/root/miniconda3/bin/python -m scripts.portrait_val.audit
/root/miniconda3/bin/python -m scripts.portrait_val.diagnostics
```

`frozen.json` 锁定 `selection.json`、十图清单和对照图。正式评测读取已锁定 PNG，使用与 v2 相同的独立 vendor 路径。原始参考分布、每个代理的裁剪矩阵、规范关键点、特征等保存在 `data/processed/portrait_val/`。仅在算力机保存 `outputs/val/anonymized/portrait_val/` 下的逐候选图、日志以及报告目录。若没有完整候选，保留失败原因和分母，不发布完整成绩。

#### 384 张双组复核

依赖上面的代理缓存、校准、50 张冻结清单与 `outputs/reports/val/controlnet_organs512_subset384/` 中的原抽样、阈值和原图参考归档。保留所有历史产物。以下为首次执行顺序，只能在尚无 `portrait_val384` 产物的环境运行。先检查首图 4 个候选，确认 `smoke/complete.json` 存在且无失败，再执行批量生成。

```bash
bash scripts/portrait_val/run384.sh smoke
bash scripts/portrait_val/run384.sh generate > outputs/logs/portrait_val384_generate.log 2>&1
cat outputs/reports/val/portrait_val384/frozen.json
bash scripts/portrait_val/run384.sh evaluate > outputs/logs/portrait_val384_eval.log 2>&1
cat outputs/reports/val/portrait_val384/evaluation/weighted.csv
```

生成阶段 4 个工作进程各处理 96 张，使用同一张卡、每次 1 个候选。只生成初稿，第一组固定取第一个代理，第二组由独立选图器从共享的四个初稿中选择。选择清单在 `outputs/reports/val/portrait_val384/`，候选在 `outputs/val/anonymized/portrait_val384/`。独立评测结束检查 `evaluation/completion.json` 和 `coverage.json`，按原分层逆概率权重读表。50 张的等权上界脚本不适用于这份加权表。

#### 自适应四选一

依赖已完成的 `portrait_val384` 归档、原代理缓存与 512 对 Train 参考。新实验只写 `outputs/reports/val/portrait_val384_adaptive/`。以下是首次运行顺序，重复运行会拒绝覆盖。

```bash
bash scripts/portrait_val/run_adaptive384.sh smoke
bash scripts/portrait_val/run_adaptive384.sh select
cat outputs/reports/val/portrait_val384_adaptive/frozen.json
bash scripts/portrait_val/run_adaptive384.sh evaluate
cat outputs/reports/val/portrait_val384_adaptive/evaluation/weighted.csv
```

单图冒烟只核对提取与接口，正式尺度由 select 重放独立参考集计算。三个规则在同一次选择中冻结，evaluate 另起进程读归档预测，重检测完整自适应组。旧两组重对齐值直接复用，两个中间消融的重对齐字段留空。[实测结果](results/M2_PORTRAIT_VAL.md#自适应选择器复核)

#### 固定代理的动作校正

仅使用上一轮 `portrait_val384` 的 384 张、已封存的 1,536 张初稿、`portrait_val` 的 512 个参考样本和原权重环境。入口为 `scripts/portrait_val/run_motion384.sh`。仅限首次在空白实验目录复现，保留既有生成和评测目录。无需训练、下载或重做四初稿。

```bash
bash scripts/portrait_val/run_motion384.sh prepare
bash scripts/portrait_val/run_motion384.sh ten
# 查看新报告目录下 raw10.png、comparison.png 和 check10.json
bash scripts/portrait_val/run_motion384.sh generate
bash scripts/portrait_val/run_motion384.sh evaluate
cat outputs/reports/val/portrait_val384_motion/evaluation/weighted.csv
```

首次自动再现可用 `bash scripts/portrait_val/run_motion384.sh all`。每个阶段独立启动。prepare 检查参考、缓存、源图几何、四个候选和旧指纹，写入 Train 参数与 A 的选择计划。ten 对等距十图执行零步长重放及完整校正，核查通过后生成对照。generate 在同一张卡上启用四个进程、每次一张，复用十图并补齐其余 374 张。生成或审计失败时不发布完整结果。只有写好 `frozen.json` 才能运行 evaluate，先验算 A，再对全部新增 PNG 运行正式模型。不要把离线结果输入生成进程。

新输出在 `outputs/val/anonymized/portrait_val384_motion/`，新报告在 `outputs/reports/val/portrait_val384_motion/`。保留原始候选路径，评测清单通过符号链接引用原始和修正版。各组差值、分母、重检测及 SHA-256 见[固定代理校正实验](results/M2_PORTRAIT_MOTION.md)。

#### 固定上限的约束求解

在算力机项目根目录沿用上一节的环境及封存归档。需要原四初稿、原始 C、旧选择证据与参考参数、代理缓存和原权重。评测还需旧正式预测。无需重新标定、渲染探针或下载模型。运行时 SciPy 为 1.18.1。仅在新目录尚不存在时首次执行，已有结果直接查阅[实测记录](results/M2_PORTRAIT_CPLUS.md)。

```bash
report=outputs/reports/val/portrait_val384_cplus
bash scripts/portrait_val/run_cplus384.sh ten
# 检查 "$report" 下的 raw10.png、comparison.png 和 check10.json
bash scripts/portrait_val/run_cplus384.sh generate
cat "$report/frozen.json"
bash scripts/portrait_val/run_cplus384.sh evaluate
cat "$report/evaluation/weighted.csv" "$report/evaluation/paired.csv"
```

首次连续复现可用 `bash scripts/portrait_val/run_cplus384.sh all`。ten 在渲染前核对原归档、重放全部旧步长并固定新解。generate 复查计划，复用十图，补齐其余行。新原始 PNG 仅写入 `outputs/val/anonymized/portrait_val384_cplus/<full_index>/Cplus.png`。封存前禁止访问正式预测和评测路径。evaluate 另起进程，按文件哈希复用 A 和原始 C 的预测，对新增 PNG 实际推理，按成品清单逐组重检测。若任一步失败，先检查对应日志和清单，保留已写出的证据。

#### 同预算局部换脸与整幅迁移

[SimSwap 与 LivePortrait 配对实验](results/M2_PORTRAIT_SWAP.md)只使用已有 384 张 Pins Val。依赖原 `portrait_val384` 的四初稿与封存记录、64 个代理及五点、原筛选器标定和 M1/M3 环境。评测还需 `controlnet_organs512_subset384` 与原四初稿的正式预测。以下为首次在空白实验目录运行的命令。已有产物不会被覆盖。

```bash
cd /root/autodl-tmp/facial-recog-homework
source scripts/geoanon/environment.sh
py=/root/miniconda3/bin/python
assets=/root/autodl-tmp/portrait_swap224
run=scripts/portrait_val/run_swap384.sh
report=outputs/reports/val/portrait_val384_swap224
# 已有独立 vendor 目录时跳过安装
if [ ! -d "$assets/vendor" ]; then
    "$py" -m pip install --only-binary=:all: --no-deps --target "$assets/vendor" scikit-image==0.25.2 lazy-loader==0.4
fi
bash "$run" assets
bash "$run" ten
# 检查 check_crops.png、comparison.png 和 ten_screen.jsonl 的 check_cosines
bash "$run" rest
cat "$report/frozen.json"
bash "$run" evaluate
bash "$run" blind
cat "$report/evaluation/weighted.csv" "$report/evaluation/paired.csv"
```

`assets` 按[锁文件](../../scripts/portrait_val/swap_assets.json)从官方 1.0 发布页及固定提交获取所需文件，并逐项检查 SHA-256。上游 raw 服务超时可改用同提交的 GitHub Contents 接口。主环境不安装新包。仅在算力机数据盘保存模型、PNG、逐图结果及嵌图页面。

`ten` 先固定候选组合、顺序、比较和盲评抽样，再分进程生成和独立筛选。工程检查通过后，`rest` 补 374 行并封存清单。只有 `evaluate` 可以访问正式预测，五组共享同一套评测器和分层权重。`blind` 将可离线打开的单文件页面写入 `$report/blind/review.html`。答案键 `$report/blind_key.json` 由分析者保管。答卷导出为 `ratings.json`，收到真人完整答卷后逐份运行下列命令。两组分列，伪影项中的方法名表示该侧被标记有伪影。

```bash
"$py" -m scripts.portrait_val.swap_blind --responses /path/to/ratings.json
```

## 冻结 M3 可靠性诊断

[结果和分母](results/M3_RELIABILITY.md)。只读 `ddf156e` 的 FER-2013 Test 历史预测、Pins Val 原图归档和已封存的 384 行。复测与独立盲评另需对应的 Val 源图、几何、已有 A PNG，复测仅载入冻结 scratch。沿用主环境，不调用生成器。代码 `2753153` 使用仓库现有的身份配对重采样实现，新增两份 completion 文件的固定 SHA-256、五模型历史混淆和五组清单核验。所有路径相对 `outputs/reports/val/`。

| 输入 | SHA-256 |
|---|---|
| 附件 M3-reliability-kit.zip | `fa5858ca8929e0bac9af0d25bb03d535ecba9b1a3cef496a00b25db34c5100c1` |
| m3_external_v2/completion.json | `8d4c10d5db8997fc29908f41858fce045c792956f1872064ec0e0621c2ff810f` |
| m3_external_v2/predictions/fer_test.npz | `1f3d9de23e153bcccc9fd5d0321593ea311639976080bd5a9207effedbb3ebdb` |
| m3_external_v2/predictions/pins_val.npz | `1dd3bb39ef187252fc1b872aabc0ac67bcba7dc4a9ba8b55a9e61c20379a020a` |
| portrait_val384_swap224/evaluation/completion.json | `4e62727d05bf7b50217b54c5deab7607c9016609d932af5355501be6c6ae596b` |
| portrait_val384_swap224/evaluation/predictions.npz | `971fd5d5f231e5d623db7c41fb880200a43f2425699a872eaaa18bb550860005` |
| scratch epoch 49 | `9c2bb4d17094ad5e2692d1f64df4c8ee10150dc922dfcbd3b3a13e7e168625de` |

实测仓库版输出为 `m3_reliability_ddf156e/2753153/`。复现时使用新目录。无扰动重放若发生 Top-1 改判，命令停止，先看 `controls/replay.json`。不要修改阈值或丢弃改判样本。

```bash
set -eu
cd /root/autodl-tmp/facial-recog-homework
source scripts/geoanon/environment.sh
umask 077
export PYTHONPATH="$PWD:$PWD/src:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=/root/miniconda3/bin/python
reports="$PWD/outputs/reports/val"
dst=$(mktemp -d "$reports/m3_reliability_XXXXXXXX")
p=scripts.eval.m3_reliability
"$py" -m ruff check src tests scripts
"$py" -m pytest -q -o addopts="" tests/test_m3_audit.py tests/test_m3_controls.py
"$py" -m pytest -q -o addopts=""
"$py" -B -m "$p.m3_audit" --reports "$reports" --out "$dst/audit"
"$py" -B -m "$p.m3_controls" --reports "$reports" --out "$dst/controls"
"$py" -B -m "$p.m3_review" prepare --reports "$reports" --out "$dst/review"
```

附件原脚本在数据盘临时目录解压，原版输出保留于 `m3_reliability_ddf156e/{audit,controls,review}`。原命令等效重放如下，依赖上面的环境变量。

```bash
pkg=/root/autodl-tmp/tmp/m3_handoff_ddf156e/m3_handoff
orig=$(mktemp -d "$reports/m3_kit_XXXXXXXX")
"$py" -B -m unittest discover -s "$pkg" -p 'test_*.py' -v
"$py" -B "$pkg/m3_audit.py" --reports "$reports" --out "$orig/audit"
"$py" -B "$pkg/m3_controls.py" --reports "$reports" --out "$orig/controls"
"$py" -B "$pkg/m3_review.py" prepare --reports "$reports" --out "$orig/review"
```

`review/review.html` 是含人脸的单文件离线页，仅供项目授权范围内使用。标注者只接触页面，三人分别使用独立浏览器资料和代号。密钥 `private_key.json` 留在算力机由分析者保管。目前仅有一份[单人人工标注参考](results/M3_RELIABILITY.md#单人人工标注参考)，已单独按有效类别统计，未执行三人计票。不得以 AI 答卷或重复答卷补齐人数。收齐同一题组的三份独立真人答卷并在对应目录命名为 R1、R2、R3 后才运行下列命令。

```bash
v="$reports/m3_reliability_ddf156e/2753153/review"
"$py" -B -m scripts.eval.m3_reliability.m3_review tally --key "$v/private_key.json" \
  --responses "$v/R1.json" "$v/R2.json" "$v/R3.json" --output "$v/human_summary.json"
```

### AI 辅助盲评揭盲

[AI 辅助结果](results/M3_RELIABILITY.md#ai-辅助盲评)使用题组 `ca899662c0ca089b2ca3`。算力机在 `0dfeaca` 上运行附件的原始入口，Python 3.12.3，无额外依赖。已确认 ZIP 和锁票 SHA-256，核对六包顺序、420 票、两份 CSV、原抽样顺序、两端标签和三份归档摘要。只使用原密钥和已封存的预测。本节独立于上面的真人计票，禁止混用答卷。

```bash
set -eu
umask 077
cd /root/autodl-tmp/facial-recog-homework
source scripts/geoanon/environment.sh
export PATH=/root/miniconda3/bin:$PATH
base="$PWD/outputs/reports/val/m3_reliability_ddf156e/2753153"
v="$base/review"
arc=/root/autodl-tmp/tmp/m3-ai-cf14ee8b
cd "$arc"
echo 'cf14ee8b38c55ec8fd85060eb1df114b4a9514927ab2b77ccc464e75440bc7ae  M3-AI-blind.zip' | sha256sum -c -
python3 M3-AI-blind.zip
```

首次运行在 `$base/ai_review_ca899662c0ca089b2ca3/` 生成 `ai_summary.md` 和 `ai_summary.json`。原命令遇到已有结果会停止。复核需另指定未占用的路径，如 `python3 M3-AI-blind.zip --out "$base/ai_replay_01"`。锁票文件 `ai_votes.json` 的 SHA-256 为 `c9a8436045d5d78fecfe863f73e07a17a324d18951fd9c7577fa51307698ff59`，原输出 `ai_summary.json` 为 `4bbcd4677b3d434b69361e0ddac7b7605c9f9e3b7980083c1011c1cc9edf22ec`。

附件原表给出五模型的单端一致率和 scratch 的配对分解。以下只读命令补充五模型同分母的配对统计和按 AI 原判计算的保持数。只输出汇总。

```bash
python3 - "$v/private_key.json" "$arc/M3-AI-blind.zip" <<'PY'
import csv, json, sys, zipfile
from collections import Counter
from pathlib import Path

key = json.loads(Path(sys.argv[1]).read_text())
with zipfile.ZipFile(sys.argv[2]) as z:
    assert json.loads(z.read("ai_votes.json"))["survey"] == key["survey"]
    items = list(csv.DictReader(z.read("ai_items.csv").decode("utf-8-sig").splitlines()))
labels = "愤怒 厌恶 恐惧 高兴 中性 悲伤 惊讶".split()
pairs = {}
for i, (r, a) in enumerate(zip(key["rows"], items, strict=True), 1):
    assert int(a["问卷序号"]) == i
    tag = a["AI共识"]
    pairs.setdefault(r["pair"], {})[r["side"]] = (
        None if tag == "无共识" else labels.index(tag), *r["pred"])
assert len(pairs) == 70
full = [(p[0], p[1]) for p in pairs.values()]
ok = [(x,y) for x,y in full if x[0] is not None and y[0] is not None]
print("有效对数", len(ok))
for j, name in enumerate(key["models"], 1):
    cells = Counter((x[0] == y[0], x[j] == y[j]) for x,y in ok)
    match = [sum(p[t][0] == p[t][j] for p in ok) for t in (0,1)]
    print(name, "双端同判数", match, "两者保持 / 仅AI / 仅模型 / 均变",
          [cells[k] for k in [(1,1),(1,0),(0,1),(0,0)]])
for name, group in [("全体", full), ("原图同判", [(x,y) for x,y in ok if x[0] == x[1]])]:
    print(name, "总数和 scratch 保持数", len(group), sum(x[1] == y[1] for x,y in group))
for k, label in enumerate(labels):
    print(label, "AI 原判和同判数", sum(x[0] == k for x,y in ok),
          sum(x[0] == y[0] == k for x,y in ok))
PY
```

## LivePortrait-Anon

[实验结果与封存位置](results/M2_LIVEPORTRAIT_ANON.md)。入口为 [run_anon.sh](../../scripts/portrait_val/run_anon.sh)，训练用 [liveportrait_anon_d.json](../../configs/anonymizer/liveportrait_anon_d.json)。以下命令展示首次运行顺序。原实验已封存，直接查看即可。复跑时保留已锁定的只读输入，为每个输出使用空的新实验名。若重建数据池，配置的 `pool` 也要改成新名字，训练的 smoke 和 fit 使用同一个 `--config`。可把复跑用的配置副本放在本树的独立忽略目录中，保持正式训练前 Git 干净。独立目录的旧缓存不可混装。

在 `autodl-face-homework-4080s` 的 `codex/geoanon` 树运行。依赖本树的 CelebA-HQ Train 清单、原图和几何，Pins Val 原图和几何，历史 B、C0/C1 本树归档，以及相邻 `facial-recog-homework` 的 384 张四初稿、C+、代理库、运动缓存与旧正式预测。只读复用已锁定的 LivePortrait、BiSeNet、ViT、LibreFace、CASIA、buffalo_s 及历史评测资产。训练和生成进程不加载正式模型。先核查本树导入与读写路径、空间和 GPU 占用。

```bash
cd /root/autodl-tmp/facial-m2
set -euo pipefail
umask 077
git status -sb
git rev-parse --show-toplevel HEAD
git -C ../facial-recog-homework rev-parse refs/heads/main
git -C ../facial-recog-homework branch --show-current
source scripts/geoanon/environment.sh
export PATH="/root/miniconda3/bin:$PATH" PYTHONPATH="$PWD/src:$PWD"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run=scripts/portrait_val/run_anon.sh
report=outputs/reports/val/liveportrait_anon
logs=outputs/logs/liveportrait_anon
ckpt=checkpoints/anonymizer/liveportrait_anon
for base in "$report" "$logs" "$ckpt" data/processed/liveportrait_anon outputs/val/anonymized/liveportrait_anon; do
  test "$(realpath -m "$base")" = "$PWD/$base"
done
df -h .
nvidia-smi
python -m ruff check src tests scripts
python -m pytest -q -o addopts="" tests/test_lp_anon*.py
python -m pytest -q -o addopts=""
mkdir -p "$logs"
```

正式训练池为 `train_clean`，保留 `train_a` 仅作问题复现。先在持久终端中做覆盖检查和缓存。生成入口拒绝覆盖封存文件。缓存按 64 条分片，构建中断后用原命令复核已有分片并继续。已封存时跳过构建。

```bash
bash "$run" bplus smoke bplus_v2
# 目检 $report/bplus_v2/inspect_*.jpg 后再运行 rest
bash "$run" bplus rest bplus_v2
bash "$run" score bplus_v2
bash "$run" pool train_clean --train 10240 --val 768
# 核查去重后的完整清单，确认 768 张内部验证与 10,240 张训练互斥
python - <<'PY'
from scripts.portrait_val.anon import contract as c
c.protect(training=True)
from scripts.portrait_val.anon import cache, content
root, plan = cache.inputs("train_clean")
assert (plan["train"], plan["internal"], plan["pilot"]) == (10240, 768, False)
content.verify(plan)
print(root, plan["distinct"], plan["counts"])
PY
bash "$run" cache train_clean
bash "$run" train smoke probe_clean
```

核对 `$ckpt/probe_clean/smoke.json` 和 `epoch_32.jpg`。正式训练的同一启动脚本在后台检查 Git、输出根目录和 Python 真实导入路径。后台日志独占写入。下例的 `screen` 在当前工作目录启动，`run_anon.sh` 在后台 shell 内重新设置环境。

```bash
screen -dmS lp_model_clean bash -c '
  set -euo pipefail
  umask 077
  cd /root/autodl-tmp/facial-m2
  log=outputs/logs/liveportrait_anon/model_clean
  set -C
  exec >"$log.log" 2>&1
  trap '\''echo $? >"$log.exit"'\'' EXIT
  test -s checkpoints/anonymizer/liveportrait_anon/probe_clean/smoke.json
  test -s data/processed/liveportrait_anon/train_clean/cache_v2/complete.json
  test -z "$(git status --porcelain)"
  bash scripts/portrait_val/run_anon.sh train fit model_clean --probe probe_clean
'
tail -n 5 "$logs/model_clean.log"
# 每完成一轮即可从原子更新的 history.json 生成截至该轮的曲线
python -m scripts.portrait_val.anon.curves model_clean
```

如进程异常退出，先检查 screen、退出码、GPU 和 `last.pt`。确认无并发写入且训练未封存后，在上述持久命令中改用新日志、`train resume model_clean --probe probe_clean`。入口核对代码、配置、数据封存、冒烟记录和冻结模型。训练完成需核对退出码 0、`complete.json`、`best.pt`、`last.pt`、`history.json` 和固定样例。推理也会复验。

```bash
python -m scripts.portrait_val.anon.curves model_clean
bash "$run" render smoke d_clean --model model_clean --bplus bplus_v2
# 核查 $report/d_clean/inspect_*.jpg 和关闭残差一致性
bash "$run" render rest d_clean --model model_clean --bplus bplus_v2
bash "$run" score d_clean --previous bplus_v2
```

辅助诊断复测、D+ 与图册用相同工作目录、缓存和 Python 环境。仍用独立 screen 及新日志逐段运行。B+ 诊断可在 B+ 评分后先运行。D+ 只使用九输出的独立 M3+ v1 权重，原归档位于相邻 `facial-recog-homework/checkpoints/fer/m3_plus_v1/best.pt`。转换在单独进程完成，只读该模型。原权重和导出权重均不提交。

```bash
pkg=scripts.portrait_val.anon
python -u -m "$pkg.evidence" bplus_v2
python -u -m "$pkg.auxiliary" smoke bplus_v2
python -u -m "$pkg.auxiliary" measure bplus_v2
python -u -m "$pkg.auxiliary" join bplus_v2
python -u -m "$pkg.evidence" bplus_v2 d_clean
python -u -m "$pkg.auxiliary" smoke d_clean
python -u -m "$pkg.auxiliary" measure d_clean
python -u -m "$pkg.auxiliary" join bplus_v2 d_clean

python -u -m "$pkg.votes" ferplus_v1
python -u -m "$pkg.plus" smoke dp_clean --model model_clean --votes ferplus_v1
# 核对 $report/dp_clean/inspect_*.jpg 和 smoke.json 的排序后继续
python -u -m "$pkg.plus" rest dp_clean --model model_clean --votes ferplus_v1
bash "$run" score dp_clean --previous bplus_v2 d_clean
python -u -m "$pkg.evidence" bplus_v2 d_clean dp_clean
python -u -m "$pkg.auxiliary" smoke dp_clean
python -u -m "$pkg.auxiliary" measure dp_clean
python -u -m "$pkg.auxiliary" join bplus_v2 d_clean dp_clean
python -u -m "$pkg.selection_report" dp_clean
```

D+ 在逐图目录原子发布。没有完成当前阶段时核对计划与日志，确认没有进程占用，原命令即可检查旧行并续跑。已完成 smoke 后用 rest，封存后禁止重跑生成。评测只从落盘的不可变 PNG 读取，新增方案评分时按时间顺序指定历史运行名，旧评测不重复。不能将生成和正式模型置于同一个 Python 进程。遇到已部分写入的独立评分，保留现场，用新的受控空目录重建该次评分，禁止在旧目录选择性填补预测。

最后再做跨阶段解释和图册。此时才允许根据评分的改变抽取少量典型例子。图册只读各次正式列，不给任何候选重新打分。

```bash
python -u -m "$pkg.diagnose" bplus_v2 d_clean dp_clean
python -u -m "$pkg.recount" bplus_v2 d_clean dp_clean
for trial in bplus_v2 d_clean dp_clean; do
  python -u -m "$pkg.boundary" "$trial"
done
python -u -m "$pkg.gallery" bplus_v2 d_clean dp_clean
ls -lh "$report/dp_clean/gallery"
# 确认 GPU 上没有其他负载后独立实测，不将重渲染图用于评测
test -s "$report/dp_clean/evaluation/completion.json"
python -u -m "$pkg.latency" dp_clean
```

`pool` 按历史 512 条校准名单和既有几何筛出合格 Train 文件，先按原始文件、256 画布和 64 位感知哈希簇去重，再留内部验证并对其余数据均衡抽样。缓存和训练不能复用旧 `train_a` 或它的历史权重。训练时重新验证清单和每个缓存张量中的原始画布。

三个阶段各自的 `frozen.json` 是生成封存，`evaluation/completion.json` 是评分封存。每份后续报告都核对上游摘要。取回图册前先核对 `gallery/completion.json`。综合指标的主文件为 `dp_clean/evaluation/results.json`，另有配套 `summary.csv` 和 `paired.csv`。只归档源码、配置、测试与本页指引到 Git。

### 复核数据内容是否跨组重复

在划分和清单锁定后，从单独的只读进程核查。此步骤不调用正式评测器，也不把任何 Pins 图像或统计值传给训练进程。依次列出训练、内部验证、384 张与补集两两之间的最小汉明距离。结果应为 6、8、6、10、8、6，原始文件与画布 SHA-256 均无交集。另列历史 384 张中的身份数，以及来自这些身份的补集图像数。

```bash
python - <<'PY'
from scripts.portrait_val.anon import contract as c
c.protect()
from itertools import combinations
from pathlib import Path
import numpy as np
from scripts.portrait_val import direct384 as direct
from scripts.portrait_val.anon import cache, content

root, plan = cache.inputs("train_clean")
content.verify(plan)
groups = {k: [(r["signature"][:64], r["canvas"], r["phash"])
              for r in plan["items"] if r["group"] == k] for k in ("train", "internal")}
full, indices, _ = direct.inputs()
dev = set(indices)
old = {full[i].label for i in dev}
print("dev identities, overlap rows", len(old),
      sum(r.label in old for i, r in enumerate(full) if i not in dev))
groups.update(dev=[], remaining=[])
for i, row in enumerate(full):
    rgb, _, _, _, signature = direct.source(row.path)
    fp = content.fingerprint(Path(direct.PINS["root"]) / row.path, np.asarray(rgb))
    groups["dev" if i in dev else "remaining"].append((signature[:64], *fp))
assert [len(x) for x in groups.values()] == [10240, 768, 384, 2220]
def hashes(rows):
    return np.array([int(r[2], 16) for r in rows], dtype=np.uint64)
for a, b in combinations(groups, 2):
    left, right = groups[a], groups[b]
    for k in (0, 1):
        assert {r[k] for r in left}.isdisjoint({r[k] for r in right})
    x, y = hashes(left), hashes(right)
    distance = min(np.bitwise_count(x[j:j+128, None] ^ y).min() for j in range(0, len(x), 128))
    print(a, b, "min Hamming", distance)
    assert distance > content.DISTANCE
PY
```

### 原 384 张上的最终残差对照

在 `dp_clean` 已封存的基础上运行。[交叉对照](../../scripts/portrait_val/anon/crossed.py)只适用于原 384 张，不能指向补集。计划锁定相同的 16 个代理、批大小、权重摘要和独立评分规则。两种渲染各自按相同的规则选择一次，再各交付另一种选择下的成品。额外三列与上文历史十列完全隔离。预检完成后检查 `inspect_*.jpg`。若生成中断，保持原计划和目录，用相同阶段重新校验每行后补齐。生成、数据复查、正式评分均分进程运行。

```bash
pkg=scripts.portrait_val.anon
python -u -m "$pkg.crossed" plan cross_clean --prior dp_clean
python -u -m "$pkg.crossed" smoke cross_clean --prior dp_clean
# 预检通过后补齐，不改动原 D+ 成品
python -u -m "$pkg.crossed" rest cross_clean --prior dp_clean
python -u -m "$pkg.crossed" audit cross_clean --prior dp_clean
bash "$run" score cross_clean --previous bplus_v2 d_clean dp_clean
(
  export CUDA_VISIBLE_DEVICES=""
  runs=(bplus_v2 d_clean dp_clean cross_clean)
  python -u -m "$pkg.evidence" "${runs[@]}"
  python -u -m "$pkg.recount" "${runs[@]}"
  python -u -m "$pkg.crossed_report" report "${runs[@]}"
  python -u -m "$pkg.crossed_report" gallery "${runs[@]}"
)
```

`cross_clean` 是独立目录。`trace.json` 复用原单行存储格式，里面的 `Dplus` 表示这次关闭残差后独立挑中的槽位。正式列名以 `selection.json` 和 `evaluation/results.json` 为准。其中 `ZeroRank` 为本次新挑的冻结成品，`ZeroGiven` 为按原 D+ 槽位读取的冻结成品，`AdaptGiven` 反过来从原 D+ 的 16 张候选中按本次槽位读取。四组的三列新增结果、两种顺序的差值和交互项分别见 `evaluation/`、`contrasts.json`。扩展图册选“全部方案”可看所有列。

### 复查去重重训引起的逐图变化

仅供按历史档案核验敏感性。在 `dp_clean` 已完成评分后运行，不将首次训练或比较结果用于选模。读取归档 PNG 哈希与已有预测，确认 A 到 D0 的输出一致，并统计两轮主模型保持与固定身份验证状态的变化。

```bash
python - <<'PY'
import numpy as np
from scripts.portrait_val.anon.contract import BASE
from scripts.portrait_val.protocol import check, digest, read

def archive(key):
    root = BASE / key
    ev = root / "evaluation"
    lock = read(ev / "completion.json")
    check(root / "frozen.json", lock["frozen"])
    check(root / "selection.json", read(root / "frozen.json")["selection.json"])
    for name in ("results.json", "predictions.npz"):
        check(ev / name, lock["sha256"][name])
    with np.load(ev / "predictions.npz") as d:
        x = dict(d)
    rows = read(root / "selection.json")["items"]
    np.testing.assert_array_equal(x["paths"], [r["input"] for r in rows])
    x["slot"] = np.array([r["choice"]["slot"] for r in rows])
    x["tau"] = read(ev / "results.json")["threshold"]
    print(key, digest(ev / "completion.json"))
    return x

old, now = archive("dp_v3"), archive("dp_clean")
for field in ("paths", "labels", "weights", "columns", "original_classes", "tau"):
    np.testing.assert_array_equal(old[field], now[field])
np.testing.assert_array_equal(old["png_sha256"][:, :7], now["png_sha256"][:, :7])
print("Same winning proxy", (now["slot"] == old["slot"]).sum())
for j, key in enumerate(now["columns"]):
    def events(x):
        return (x["pred_cls"][:, j, 0] == x["original_classes"][:, 0],
                x["cosine"][:, j] >= x["tau"])
    print(key, "ECR/TAR event changes",
          [int((a != b).sum()) for a, b in zip(events(old), events(now))])
PY
```

### 用锁定的 D+ 复核其余 Val

保留 384 张全部封存文件。代码、checkpoint、代理库、候选预算、排序权重及辅助模型都要与 `dp_clean` 所记的版本相同。`--prior` 绑定该次生成和评测。以下命令复用上面的环境变量，分阶段在各自的持久终端执行。

```bash
python -u -m "$pkg.plus" smoke val_clean --model model_clean --votes ferplus_v1 --prior dp_clean
# 检查前六张及两组首槽对照，不据此调整参数
# 先锁定额外的四候选对照，仅使用相同候选的前四份 PNG
python -u -m "$pkg.four" plan four_clean --source val_clean
python -u -m "$pkg.plus" rest val_clean --model model_clean --votes ferplus_v1 --prior dp_clean
test -s "$report/val_clean/frozen.json"
python -u -m "$pkg.four" seal four_clean --source val_clean
```

本轮在补集正式评分前锁定 [384 张等预算对照](#原-384-张上的最终残差对照)和[配对目检](#隐藏方案名的配对目检)的随机分配。要复现目检顺序，请在此处先执行下文的 `prepare`，只保留分配摘要。下面的评分与复核命令会把指标打印到标准输出，应先在独立 screen 中重定向日志。目检人只看进度和退出码，在 `record` 封存前不看汇总表、图册或未打乱的样例。每个阶段使用单独日志，发生错误时保留已有产物。

```bash
assets=/root/autodl-tmp/m3_external_assets
PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" \
    python -u -m "$pkg.holdout" val_clean --prior dp_clean --four four_clean
python -u -m "$pkg.selection_report" val_clean
# 单独读取封存成品，复测训练教师。之后的合并、复算和制图都在 CPU 执行
python -u -m "$pkg.replicate" measure val_clean --prior dp_clean --four four_clean
(
  export CUDA_VISIBLE_DEVICES=""
  python -u -m "$pkg.replicate" report val_clean --prior dp_clean --four four_clean
  python -u -m "$pkg.census_check" val_clean --prior dp_clean
  python -u -m "$pkg.boundary" val_clean --four four_clean
  python -u -m "$pkg.validation" val_clean --prior dp_clean --four four_clean
)
```

`val_clean/evaluation/results.json` 只含剩余 2,220 张。合并原有 384 张后移除设计权重，确认路径无重复并恢复历史完整顺序，另存为 `census.json`。两者均不计入原本没有几何缓存的 Val 图像。复核只访问 Val 和历史原图参考，不访问 Test。

`four plan` 和 `four seal` 都必须在补集正式评分前完成。补集评分会检查同一配方、所有候选的字节摘要、发布列、原图固定几何、掩码外像素、阈值、图库及旧列区间。对重复的成品也逐列正常评分并记录预测一致性。图册入口为 `val_clean/gallery/index.html`，完整查看须一起保留所有分卷。样本和汇总页可独立复制为同一文件夹的 `sample.html` 与 `summary.html`。

### 隐藏方案名的配对目检

[目检工具](../../scripts/portrait_val/anon/review.py)只读取经过校验的补集样本 HTML 和图册清单，不执行页面、不解析逐图预测、不调用模型。每张原图使用两次，至少间隔 16 题。每个比较两种左右顺序各 16 次。对题号 01 至 64 分别记录哪边更接近原图的眉眼与嘴形动作，以及哪边的接缝、遮挡、明暗或面部结构伪影更少。两列都用 L、R、T（无明确差别）、U（无法判断）。原图在最左侧，L 与 R 是中、右两列。不得根据主模型的分数、是否同图或出图好坏删题。

独立复查时在出结果前执行 `prepare`，单独保留它打印的分配摘要。用新目录保存密钥、图片和记录。不要向判断者展示密钥、控制台指标、未打乱的样本或页面标签。在补集图册通过验收后执行 `display`，只按顺序看 16 张 `panel_*.png`。对两个维度各录入一个 64 字符串，不能跳题。先运行 `record` 固定答案和问卷摘要，再运行 `reveal` 计数。相同 RGB 的题也保留，另列作为一致性检查。

```bash
pkg=scripts.portrait_val.anon
review="$report/review_fresh"
key=$(python -m "$pkg.review" prepare "$review")
echo "$key"
album="$report/val_clean/gallery"
pages=$(python -m "$pkg.review" display "$review" "$key" "$album/sample.html" "$album/completion.json")
# 看完所有题后按 01 至 64 的顺序录入
read -r expression
read -r seams
ballot=$(python -m "$pkg.review" record "$review" "$pages" "$expression" "$seams")
echo "$ballot"
python -m "$pkg.review" reveal "$review" "$key" "$ballot"
```

本轮是一次 AI 辅助目检。出图期间的 `review_gate.log` 已记录分配摘要与规则。目检完成后在算力机同一份样本上复算，记录位于 `$report/review_clean/`，其中 `key.json` 用于查分配，`answers.json` 保存两列原始选择，`result.json` 保存计数。精确重放时在又一个新目录执行 `prepare` 并指定 `--seed` 为已揭晓的 `key.json` 中的 `seed`，按原选择记录复算，不作为新一轮目检。字体与 PNG 库版本可能影响整页字节，比较时还要核对分配、样本摘要、答案串和分组计数。

### 按原图五点复查大侧脸

这是看到三张漏检原图之后的描述性分析。在算力机独立树沿用本节环境，读取本轮已封存的补集，保持原顺序和全部四列，不再加载模型。眼轴取第二个眼点减第一个眼点，第三点为鼻尖。以原图横向偏移最大的十分之一为一组，不搜索切点。比例和差值均乘以 100。`residual` 表示 First 减 First0，`selection` 表示 D+ 减 First。仅打印汇总。

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from scripts.portrait_val.protocol import read, check
from scripts.portrait_val.motion_metrics import Paired, estimate

root = Path("outputs/reports/val/liveportrait_anon/val_clean")
ev = root / "evaluation"
check(ev / "completion.json", "dcecd9561d84474c7198d2b0ba9349c06bb89950f0f0882d4d396240f1f676f2")
seal = read(ev / "completion.json")
check(root / "frozen.json", seal["frozen"])
check(root / "selection.json", read(root / "frozen.json")["selection.json"])
rows = read(root / "selection.json")["items"]
for k, sha in seal["sha256"].items():
    check(ev / k, sha)
p = np.array([r["five"] for r in rows], dtype=float)
assert p.shape == (2220, 5, 2) and np.isfinite(p).all()
axis = p[:, 1] - p[:, 0]
offset = p[:, 2] - p[:, :2].mean(1)
score = abs((axis * offset).sum(1)) / (axis ** 2).sum(1)
order = np.argsort(-score, kind="stable")
upper = np.zeros(len(p), dtype=bool)
upper[order[:222]] = True
assert np.isfinite(score).all() and score[upper].min() > score[~upper].max()
print("bounds", score[upper].min(), score[~upper].max())
with np.load(ev / "predictions.npz") as z:
    np.testing.assert_array_equal(z["columns"], ["First0", "First", "Four", "Dplus"])
    np.testing.assert_array_equal(z["paths"], [r["input"] for r in rows])
    np.testing.assert_array_equal(z["full_index"], [r["full_index"] for r in rows])
    np.testing.assert_array_equal(z["weights"], np.ones(len(p)))
    labels, hit = z["labels"], z["top1_hit"].astype(bool)
    accept = z["cosine"] >= z["threshold"]
    same = z["pred_cls"] == z["original_classes"][:, None, :]
    main = same[:, :, 0]
    detected = np.zeros_like(hit)
    for j, arm in enumerate(z["columns"]):
        detected[read(ev / arm / "redetection.json")["indices"], j] = True
boot = Paired(labels, np.ones(len(p)))
for mask in (upper, ~upper):
    print(int(mask.sum()), len(np.unique(labels[mask])), "missed", (~detected[mask]).sum(0))
for name, a in dict(tar=accept, top1=hit, ecr=main, five=same.mean(2),
                    joint=main & ~accept & ~hit).items():
    high, rest = [[boot.ratio(col, g) for col in a.T] for g in (upper, ~upper)]
    print(name, "counts", a[upper].sum(0), a[~upper].sum(0))
    for key, x in [("high", high[3]), ("rest", rest[3]), ("difference", high[3] - rest[3]),
                   ("residual_high", high[1] - high[0]), ("residual_rest", rest[1] - rest[0]),
                   ("selection_high", high[3] - high[1]), ("selection_rest", rest[3] - rest[1])]:
        print(name, key, estimate(100 * x))
PY
```

### 汇集图册和精简指标

本轮已在算力机的 `outputs/reports/val/liveportrait_anon/export_clean/` 生成可单独取回的目录。包含 3 个样本图册、3 个配对汇总页、训练曲线和少量用于复算的汇总文件。入口为 `index.html`。目录没有逐图预测矩阵、权重、原始数据或完整图册。含人脸的 HTML 仅供授权研究查看，不能加入 Git。

[汇集脚本](../../scripts/portrait_val/anon/overview.py)只使用 Python 标准库，逐项核对样本、指标、训练记录和上游封存的关系。下面的算力机命令适用于所有检查完成后**另建一份**导出。脚本读取固定的去重重训目录，遇到同名目的目录会停止。若写到一半中断，不使用未完成目录，换新名称重新汇集。

```bash
umask 077
python -m scripts.portrait_val.anon.overview --collect export_replay
(cd outputs/reports/val/liveportrait_anon/export_replay && sha256sum -c SHA256SUMS)
```

在本地工作树根目录可以用以下命令将本轮已完成的目录重新复制到另一处。先比较算力机与本地的 `SHA256SUMS` 文件摘要，再校验其中的 48 项。以 `clean/` 为准，父目录中有未通过去重检查的首次训练档案。

```bash
set -e
umask 077
src=/root/autodl-tmp/facial-m2/outputs/reports/val/liveportrait_anon/export_clean
dest=outputs/reports/val/liveportrait_anon/clean_copy
test ! -e "$dest"
mkdir -p "$dest"
rsync -rtiv --chmod=F600,D700 "autodl-face-homework-4080s:$src/" "$dest/"
ref=$(ssh autodl-face-homework-4080s "sha256sum '$src/SHA256SUMS'" | cut -d' ' -f1)
test "$ref" = "$(sha256sum "$dest/SHA256SUMS" | cut -d' ' -f1)"
(cd "$dest" && sha256sum -c SHA256SUMS)
```

在本地离线打开 `$dest/index.html` 即可。单独复制样本时将每套的 `sample.html` 与同目录的 `summary.html` 放在一起。若已有不含总览页的 47 份精简导出，可以执行 `python -m scripts.portrait_val.anon.overview --local 目录名` 核对输入并生成一个新入口。完整图册仍在算力机各自的 `gallery/` 内，补集还需保留全部 12 卷。

## HyperSwap E0

[同代理小样结果](results/M2_HYPERSWAP_E0.md) · 仅历史开发集 32 + 20 张 · `codex/geoanon`

已完成的运行名是 `paired52`。`fixed52` 保留首次进程的计划、代理裁剪与编码、25 次原始推理及中断日志。两个目录都要保留。历史 `liveportrait_anon/dp_clean` 只读，禁止用补集里的同号文件替换。当前没有运行中的 E0 作业。

### 核查现有成品

在 `autodl-face-homework-4080s` 的独立树执行。下列命令不启动任何换脸或评分。

```bash
cd /root/autodl-tmp/facial-m2
set -eo pipefail
umask 077
test "$(git branch --show-current)" = codex/geoanon
source scripts/geoanon/environment.sh
export PATH=/root/miniconda3/bin:$PATH PYTHONPATH=$PWD/src:$PWD
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
pkg=scripts.portrait_val.e0
base=outputs/reports/val/hyperswap_e0
run=$base/paired52
out=outputs/val/anonymized/hyperswap_e0/paired52
logs=outputs/logs/hyperswap_e0
weights=checkpoints/anonymizer/hyperswap_e0
sha256sum "$weights"/*.onnx "$run"/frozen.json "$run"/evaluation/completion.json
python - <<'PY'
from scripts.portrait_val.anon import contract
contract.protect()
from scripts.portrait_val.e0 import files
from scripts.portrait_val.e0.verify import FROZEN
from scripts.portrait_val.protocol import check
root, _ = files.folders("paired52")
check(root / "frozen.json", FROZEN)
plan, results, refs = files.verified("paired52")
print(len(refs), len(plan["partners"]), sum(x["calls"] for x in results))
PY
python -m "$pkg.viewer" "$run/inspection" 1b3eaed76896aa093c93a84c56e55e485c94a3cc423a318505d569e0fbd9b510
```

核查读到 52 个原图、33 个代理和 52 次换脸。`$out/047` 等三位序号目录保存 PNG 与原生张量。`$run/plan.json` 绑定生成代码、权重、环境、每张源图与代理，`$run/selection.json` 记录每次实际尝试的指纹。`$run/input_audit.json` 给出归属复核及眼部细节。`$run/evaluation` 中的身份特征和 `$base/fixed52` 中的旧输入回读只供受控核查。不要公开传输这些文件。

### 本次执行顺序

环境沿用上面的设置。无需安装 FaceFusion。两个 ONNX 文件按[配置](../../configs/anonymizer/hyperswap_e0.json)中的固定修订下载，在本机、传输后和载入前核对 SHA-256。`model.py` 在导入仓库 NumPy 和 OpenCV 后，追加现有 `/root/autodl-tmp/geoanon/diagnostic_assets/crop_env/lib/python3.12/site-packages` 读取 ONNX 1.17.0 与 ORT 1.20.1。外部表情模型路径只对读图评分进程生效。

每步用独立 screen 会话，退出码写入同名 `.exit`。下表中的命令记录本次实验，已有产物无需重跑。首批故障处理绑定当时的 Git 对象、计划摘要、输出清单与中断点，不能拿其他样本套用。

| 日志 `$logs/*.log` | 实际阶段 |
| --- | --- |
| `prepare` | `python -u -m "$pkg.generate" prepare fixed52`。锁定原始图册、输入和代理 |
| `render` | 版本 `9cf8c95` 的 `render fixed52`。25 份网络输出已落盘后中断，输入回读问题保留在此 |
| `adopt` | `python -u -m "$pkg.generate" adopt paired52`。版本 `2ebc31e` 验证旧调用与尝试日志，只导入已存的三项网络输出 |
| `continue52` | `python -u -m "$pkg.generate" render paired52`。首批仅做回贴，其余 27 张各换脸一次 |
| `seal` | `python -u -m "$pkg.generate" seal paired52`。重新检查每次调用和落盘结果，复算回贴并封存 |
| `blind` | `python -u -m "$pkg.blind" make paired52`。左右平衡的 52 题页面。AI 答卷锁定和解码后才查看正式分数 |
| `measure`、`measure64` | `PYTHONPATH="$PYTHONPATH:/root/autodl-tmp/m3_external_assets/vendor_v2:/root/autodl-tmp/m3_external_assets/timm0916" python -u -m "$pkg.score" paired52`。前次末批浮点校验中止，第二次复核 M1 满批路径后归档 |
| `report` | `python -u -m "$pkg.report" paired52`。使用已保存的预测，按历史随机 32 和诊断 20 分组 |
| `export` | `python -u -m "$pkg.export" paired52`。从封存文件生成逐图复查包，引用已锁定的 AI 答卷 |
| `input_audit` | `python -u -m "$pkg.audit" paired52`。单独复验 33 张代理编码、目标原图归属与眼部权重，不调用换脸模型 |
| `test` | `python -m ruff check src tests scripts`、`python -m pytest -q -o addopts='' tests/test_lp_e0*.py` 与全库 pytest |

修正后的普通生成流程按 `prepare → render → seal` 处理全新运行名。`render` 只复用完整的 `forward.npz`，有尝试标记但无完整输出就记失败。封存后拒绝生成。`adopt` 只用于上述唯一一次历史接续。该入口没有 384 张或 Test 模式。

### 离线复核和待评答卷

本地目录已就绪。核验程序只使用 Python、Pillow 和 NumPy，逐项验证新导出、历史图块、原生掩码与混合、盲看图条、图库排序、逐图事件和按身份重采样的区间。`checks/` 保存复核摘要、两个分组 CSV 和眼镜失败对照图。遇到同名不同内容文件会停止。

```bash
cd /home/sulawesi/facial-/facial-m2
umask 077
run=outputs/reports/val/hyperswap_e0/paired52
python -m scripts.portrait_val.e0.verify "$run" outputs/reports/val/liveportrait_anon/clean
python -m scripts.portrait_val.e0.viewer "$run/inspection" 1b3eaed76896aa093c93a84c56e55e485c94a3cc423a318505d569e0fbd9b510
```

参加人评时只看 `outputs/reports/val/paired_review_52/blind.html`。选择左图、右图、平手或难判断，分别记录画面自然度与动作保真度。可导出草稿后重新导入。只接受完整的同图册答卷，前端只写本机存储。AI、人工两种答卷不能互换。历史答卷 `ballots/model01.json` 的 `kind` 为 `ai`。当前没有人工答卷。

收到人工完整答卷后，可在本地执行 `python -m scripts.portrait_val.e0.blind lock outputs/reports/val/paired_review_52 "$run/ballots/human01.json" human /path/to/completed.json`。保存输出的答卷 SHA-256。仅在被授权后将锁定的答卷放到算力机相同相对位置，再在算力机运行 `python -m "$pkg.blind" reveal paired52 "$sha" human01 human "$run/ballots/human01.json"`。`$sha` 为前一步打印的摘要。程序在核对完整性之后才读取远端解码表，写入 `reviews/human/human01/`。使用不同的记录名区分多人答卷，解码表不进入评阅页面。

<a id="anontokyo-dpp"></a>

## ANONTOKYO D++

[结果、定义与取舍](results/M2_LIVEPORTRAIT_DPP.md) · [训练配置](../../configs/anonymizer/liveportrait_dpp.json) · [分阶段入口](../../scripts/portrait_val/run_dpp_panel.sh)

仍在 `/root/autodl-tmp/facial-m2` 的 `codex/geoanon`，使用 `autodl-face-homework-4080s`。目录均为相对该工作树的路径。下文名称对应归档。已有封条的目录只读。先检查核验命令和现有文件。重建相同名称需要独立的空实验目录和相同版本的依赖。使用 `DPP_TAG` 可以单独重跑生成及成品评测，训练和辅助缓存仍使用原名。

```bash
cd /root/autodl-tmp/facial-m2
set -euo pipefail
umask 077
git status -sb
git rev-parse HEAD
nvidia-smi
df -h /root/autodl-tmp
screen -ls || true
source scripts/geoanon/environment.sh
export PATH=/root/miniconda3/bin:$PATH PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
pkg=scripts.portrait_val.dpp
base=outputs/reports/val/liveportrait_anon
data=data/processed/liveportrait_anon
ckpt=checkpoints/anonymizer/liveportrait_anon
logs=outputs/logs/liveportrait_anon
assets=/root/autodl-tmp/m3_external_assets
panel=scripts/portrait_val/run_dpp_panel.sh
bash "$panel" check
```

训练阶段的检查项沿用[LivePortrait-Anon](#liveportrait-anon)。在专用持久化 screen 中使用独占新日志，使用实际训练环境运行 Ruff、目标测试与全量 pytest。先确认路径和 GPU 空闲，再安排单个 GPU 阶段，独立延迟测量时也不要跑密集 CPU 任务。下面的 `dpp_stage` 在当前 screen 内前台执行，完成后保留退出码。可以在另一个终端运行 `tail -f`。

```bash
function dpp_stage() (
    set -euC
    local job=$1
    shift
    test ! -e "$logs/$job.log"
    test ! -e "$logs/$job.exit"
    exec >"$logs/$job.log" 2>&1
    trap 'echo $? >"$logs/$job.exit"' EXIT
    date -u
    git rev-parse HEAD
    "$@"
    date -u
)
python -m ruff check src tests scripts
python -m pytest -q -o addopts="" tests/test_dpp*.py
python -m pytest -q -o addopts=""
```

### 从原图按 V 序号复现

已有模型、训练封条、已转换的关键点模型、辅助教师、校准文件、预筛及代理缓存时，使用[独立重跑入口](../../scripts/portrait_val/dpp/infer.py)。[受限预筛入口](../../scripts/portrait_val/dpp/draw16_infer.py)复用同一套原图检查，另限定 Draw16 的代理清单。下列四行是独立示例，可选其中一条。每次换新任务名。仅按 `splits.csv` 的 Val 和原有几何文件的存在性确定 V 顺序，并核对整批 2,604 行签名。传 0 至 2603 的整数，勿传开发集行号。图册 `V0347` 对应参数 `347`，批量可继续追加不同的 V。

```bash
dpp_stage run_example_scout python -m "$pkg.infer" example_scout ScoutOld 347 1269
dpp_stage run_example_union python -m "$pkg.infer" example_union Union 347 1269
dpp_stage run_example_pair python -m "$pkg.infer" example_pair FixedLegacy 347 1269
dpp_stage run_example_draw python -m "$pkg.draw16_infer" example_draw 347 1269
```

- 实际输入仅为原图文件和 V。每张重新定位，重建 256 画布和支持区，执行候选预算、独立成品检查及排序。对其他实验的 `outputs` 文件另设打开保护。未读历史赢家、几何文件内容或正式结果。固定 16 代理仍按 V 复现原种子。两个入口共支持 16 个可运行方案，排除历史 D+ 和依赖历史赢家的两个 Same。
- 落盘 PNG 位于 `outputs/val/anonymized/liveportrait_anon/dpp_infer_<任务名>/Vxxxx.png`。独立核对 PNG 及支持区外像素后，在 `$base/dpp_infer_<任务名>/complete.json` 保留校验值、实际预算和 `review`。该字段是成品仍触发 [rank.extend](../../scripts/portrait_val/dpp/rank.py) 的提示，不改变胜者，也不代表正式验证结果。即使为 false 也不能据此认定匿名安全。
- 每个任务只初始化一次。在原始 16 代理上用 eager，快速路径与 ScoutOld 使用 CUDA Graph，Cascade 和 Union 用下文 compact 的解码配置。这是单图复现入口，第一张包含初始化和按需录图，不把总时间当成稳态单图开销。没有找到脸或其他检查失败会中止，保留已生成文件和原计划。正式全量生成、恢复和评分仍用后续的封存入口。

<details>
<summary>复核 16 个方案与封存成品是否逐像素一致</summary>

仅用于独立的空命名空间。先逐个生成，本步不读取归档。顺序含一张普通原图与历史七张。随后在生成进程之外读取封存成品，检查所有对照的原图顺序、方法、模型与代码摘要、文件权限和像素。第二步需要主面板、单项对照、追加方案和受限预筛的两批候选均已封存。

```bash
for arm in ScoutOld Union FixedLegacy ScoutEye Fast Legacy Scout Cascade FixedBalanced Balanced Refined Private FixedPrivate Expression FixedExpression; do
  python -u -m "$pkg.infer" "raw_${arm,,}" "$arm" 0 347 1269 2023 2165 2131 255 252
done
python -u -m "$pkg.draw16_infer" raw_draw16 0 347 1269 2023 2165 2131 255 252
```

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
from scripts.portrait_val.anon import contract as c
c.protect()
import numpy as np
from pathlib import Path
from scripts.portrait_val.protocol import check, digest, load_png, read, write

arms = "ScoutOld Union FixedLegacy ScoutEye Fast Legacy Scout Cascade FixedBalanced Balanced Refined Private FixedPrivate Expression FixedExpression Draw16".split()
indices = [0, 347, 1269, 2023, 2165, 2131, 255, 252]
assert len(arms) == len(set(arms)) == 16
assert len(indices) == len(set(indices)) == 8
sources = {}
verified = {}
for arm in arms:
    run = 'dpp_infer_raw_' + arm.lower()
    root = c.local(c.BASE / run)
    result = read(root / "complete.json")
    check(root / "plan.json", result["plan"])
    plan = read(root / "plan.json")
    fixed = arm.startswith("Fixed")
    model = "dpp_fixed" if fixed else "dpp_main"
    assert plan["arm"] == arm and plan["model"] == model
    assert plan["v"] == indices and plan["split"] == "val"
    check(c.CKPT / model / "best.pt", plan["best"])
    for name, sha in plan["code"].items():
        check(Path("scripts/portrait_val/dpp") / name, sha)
    group = {
        "Draw16": "draw", "Union": "route", "Cascade": "route", "ScoutOld": "route",
        "ScoutEye": "scouteye", "Scout": "scout", "Fast": "fast",
    }.get(arm, "fixed" if fixed else "std")
    if group not in sources:
        bank = {}
        for part in ("dev", "more"):
            old = c.local(c.BASE / f"dpp_{group}_{part}")
            signed = read(old / "frozen.json")
            check(old / "selection.json", signed["selection.json"])
            for row in read(old / "selection.json")["items"]:
                i = row["full_index"]
                if i in indices:
                    assert i not in bank
                    bank[i] = row
        assert set(bank) == set(indices)
        sources[group] = bank
    for i, item in zip(indices, result["results"], strict=True):
        file = c.local(c.IMAGES / run / f"V{i:04}.png")
        assert (item["v"], item["png"]) == (i, file.name)
        assert (file.stat().st_mode & 0o777) == 0o600
        actual = load_png(file, item["sha256"])
        ref = sources[group][i][arm.removeprefix("Fixed")]
        expected = load_png(ref["png"], ref["sha256"])
        assert np.array_equal(actual, expected)
    verified[arm] = digest(root / "complete.json")
dest = c.local(c.BASE / "dpp_infer_check")
dest.mkdir(exist_ok=False)
write(dest / "complete.json", dict(n=len(arms)*len(indices), matches=verified))
print("Matched", len(verified), len(verified)*len(indices))
PY
```

</details>

### 重建训练数据和辅助模型

保留 D+ 的 `train_clean`、`model_clean`、`ferplus_v1`、`dp_clean` 与 `val_clean`，保留原 64 个代理和 D+ 依赖。关键点导出器需要两个独立 wheel，只按需在数据盘隔离安装。导出器自行加入 `vendor`，不在训练或推理全局修改 Python 搜索路径。

```bash
tools="$data/dpp_tools"
mkdir -p "$tools"
python -m pip download --no-deps --only-binary=:all: --dest "$tools" tflite==2.18.0 ai-edge-litert==1.4.0
(
    cd "$tools"
    sha256sum -c <<'HASH'
3f01fa53ad2ca1504a45829c0f9e0594e22dfea7371e9e2977ac67a5096a81a7  ai_edge_litert-1.4.0-cp312-cp312-manylinux_2_17_x86_64.whl
a49a4316530377c597bb272176c12d5d3c4453640118b068c93a8c3cc6c5c2c1  tflite-2.18.0-py2.py3-none-any.whl
HASH
)
python -m pip install --no-index --no-deps --find-links "$tools" --target "$tools/vendor" tflite==2.18.0 ai-edge-litert==1.4.0
dpp_stage run_pool bash scripts/portrait_val/run_anon.sh pool dpp_full --train 25332 --val 768
dpp_stage run_extend bash scripts/portrait_val/run_dpp.sh extend dpp_full dpp_train
dpp_stage run_cache bash scripts/portrait_val/run_anon.sh cache dpp_train
dpp_stage run_mesh bash scripts/portrait_val/run_dpp.sh mesh dpp_mesh
dpp_stage run_motion bash scripts/portrait_val/run_dpp.sh response dpp_probe63
dpp_stage run_features bash scripts/portrait_val/run_dpp.sh targets dpp_train feedback_v2
dpp_stage run_bank python -u -m "$pkg.bank" dpp_bank
dpp_stage run_priors env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 python -u -m "$pkg.priors" dpp_risk_train
dpp_stage run_ridge bash scripts/portrait_val/run_dpp_forecast.sh dpp_forecast
```

按[跨组重复核查](#复核数据内容是否跨组重复)复算，把 `cache.inputs("train_clean")` 换成 `cache.inputs("dpp_train")`，同时把预期训练数 10240 改为 25332。全量去重后的六个最小汉明距离依次为 6、6、6、10、8、6，文件与画布 SHA-256 无交集。此检查不向训练提供 Pins 特征。

构建前缀缓存、教师反馈和岭回归时使用 `complete.json` 及分片 SHA-256。重新导出可能产生不同的序列化摘要。模块中的校验值对应已核准的归档，不应为通过检查而跳过断言。若要独立重建，先逐张核对划分、代理、验证集和数值，再以新的实验记录绑定新摘要。

### 主训练与独立诊断

```bash
dpp_stage run_probe bash scripts/portrait_val/run_dpp.sh fit smoke dpp_probe
dpp_stage run_fit bash scripts/portrait_val/run_dpp.sh fit fit dpp_main --probe dpp_probe
# 仅在已有 last.pt 且没有 complete.json 时使用恢复入口
# dpp_stage run_resume bash scripts/portrait_val/run_dpp.sh fit resume dpp_main --probe dpp_probe
bash "$panel" check
dpp_stage run_correct bash "$panel" correct
dpp_stage run_inputs bash "$panel" inputs
dpp_stage run_eye_check python -u -m "$pkg.validate_correction" dpp_eyes --eyes
dpp_stage run_limits env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.headroom" dpp_headroom
```

每 400 个优化步骤及完整轮次保存恢复状态。核对 `history.json`、`best.pt`、`last.pt`、优化器和冻结模型摘要。`correct` 在内部验证测全脸修正。`--eyes` 专门检验保留其余部位代价的 35% 眼部修正。生成入口只采用通过准入的眼部修正版。`inputs` 在固定权重下屏蔽输入列。以下历史诊断独立执行，五套评测器的额外 Python 路径仅对离线评测生效。

```bash
dpp_stage run_sources bash scripts/portrait_val/run_dpp.sh sources dpp_sources
dpp_stage run_teacher env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.diagnose" groups dpp_groups
dpp_stage run_upper env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.diagnose" oracle dpp_upper
dpp_stage run_base env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_act_base
```

### 先封存后评分

```bash
dpp_stage run_dev_smoke bash "$panel" smoke-dev
# 查看 dpp_{std,fast,scout}_dev/preview.jpg 和逐项日志
dpp_stage run_dev_rest bash "$panel" rest-dev
dpp_stage run_dev_score bash "$panel" score-dev
dpp_stage run_latency bash "$panel" latency
dpp_stage run_dev_actions bash "$panel" actions-dev
```

`smoke-dev` 先处理历史七例和固定抽样。仅在检查控制区域、排序、模型和图像后继续。阶段中断时用新日志名重跑同一生成阶段，已发布行按配置、选择、图片摘要逐项校验后复用。若代码或输入变更，必须在新前缀下重新开始。评分或计时输出采用独占新目录，未完成的输出不能当作封存结果。

```bash
dpp_stage run_more_smoke bash "$panel" smoke-more
dpp_stage run_more_rest bash "$panel" rest-more
dpp_stage run_more_score bash "$panel" score-more
dpp_stage run_more_actions bash "$panel" actions-more
dpp_stage run_review bash "$panel" review
dpp_stage run_potential env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.potential" dpp_potential_all dpp_full
```

补集沿用开发集的生成配置、顺序和实现，按父封条核对。开发集、补集和合并后的全量结果分别位于 `$base/dpp_dev/evaluation/`、`$base/dpp_full/evaluation/` 和 `$base/dpp_full/evaluation/census/`。动作误差表位于 `$base/dpp_mov_full/evaluation/`，分组、代理与实际预算位于 `$base/dpp_audit/evaluation/`。`potential` 只在全部成品评分后读取候选，保留汇总，不输出逐候选正式得分或选择答案。

单卡生成补集时，也可以把 `rest-more` 替换为以下三条独立命令。先完成三组 `smoke-more`。第一条在一个 screen 中运行，后两条在另一个 screen 中顺序运行。它们有相同的生成入口、环境、父封条和样本顺序，各写各的输出目录。先查看空闲显存和其他任务，余量不足时使用串行入口。并行产物中记录的逐图时间受另一进程影响，仅用于核算生成作业。延迟比较必须独立运行。

```bash
dpp_stage run_more_std python -u -m "$pkg.generate" rest dpp_std_more refined --prior dpp_std_dev
dpp_stage run_more_fast python -u -m "$pkg.generate" rest dpp_fast_more fast --prior dpp_fast_dev
dpp_stage run_more_scout python -u -m "$pkg.generate" rest dpp_scout_more scout --prior dpp_scout_dev
```

仅在三条命令都成功且三个 `frozen.json` 都存在时执行 `score-more`。其中 `refined` 只用于本轮已通过 `dpp_eyes` 准入的配置，必须和开发集保持一致。

### 学习预筛后的同代理动作修正

ScoutEye 沿用 Scout 的代理顺序、分批规则和独立代价，使用与 Refined 相同的眼部准入规则。生成阶段只读封存的父候选与操作记录，用于每张生成并完成选择后逐一复核。开发集要求 `dpp_scout_dev` 已封存，补集要求 `dpp_scout_more` 和 `dpp_scouteye_dev` 已封存。两个 `eye_score` 入口分别等待 `dpp_dev` 和 `dpp_full` 的正式评分结束，新增一列正式评分，复用并核对 D+、Scout 的封存结果。

```bash
dpp_stage run_eye_dev_smoke python -u -m "$pkg.eye_stage" smoke dpp_scouteye_dev --parent dpp_scout_dev
dpp_stage run_eye_dev_rest python -u -m "$pkg.eye_stage" rest dpp_scouteye_dev --parent dpp_scout_dev
dpp_stage run_eye_dev_score env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.eye_score" dpp_eye_dev dpp_scouteye_dev dpp_dev
dpp_stage run_eye_dev_actions env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_eye_act_dev --run dpp_eye_dev
dpp_stage run_eye_dev_actions1 env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_eye_mov_dev dpp_eye_act_dev
```

核对冒烟的背景、眼部、变换、代理和成品摘要后继续。同一个阶段恢复时沿用原参数和目录，改用新的 screen 及日志名称。独立计时使用已录制图的真实重跑，不要与其他作业并行。

```bash
dpp_stage run_eye_more_smoke python -u -m "$pkg.eye_stage" smoke dpp_scouteye_more --parent dpp_scout_more --prior dpp_scouteye_dev
dpp_stage run_eye_more_rest python -u -m "$pkg.eye_stage" rest dpp_scouteye_more --parent dpp_scout_more --prior dpp_scouteye_dev
dpp_stage run_eye_more_score env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.eye_score" dpp_eye_full dpp_scouteye_more dpp_full --prior dpp_eye_dev
dpp_stage run_eye_more_actions env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_eye_act_more --run dpp_eye_full
dpp_stage run_eye_more_actions1 env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_eye_mov_full dpp_eye_act_dev dpp_eye_act_more
dpp_stage run_eye_review env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.review" dpp_eye_audit dpp_eye_full dpp_eye_act_dev dpp_eye_act_more
dpp_stage run_eye_time python -u -m "$pkg.eye_stage" latency dpp_scouteye_dev --timing dpp_eye_times
```

`dpp_eye_full/evaluation/census/` 中有 D+、Scout 和 ScoutEye 全量对照，`dpp_eye_mov_full/evaluation/` 中有对应的动作误差。图册用 `--eye-pair dpp_eye_full` 追加这条路径，若只重跑主面板则去掉此选项并选用 Scout。

`dpp_eye_audit/evaluation/` 单列每个身份的泄露风险分布、同身份内与跨身份的代理复用率、侧脸子集和计算量。修正只增加成品数。赢家若位于第 5 槽，按它继承的 Scout 槽位归属首批或扩展批次，避免高估扩展收益。

### 尾部动作与独立 AU 的对应关系

在 [动作复核](../../scripts/portrait_val/dpp/expression_audit.py) 中，按原图原生检测的量选出双眼平均开合最低、最高的一成，以及左右差、可见时水平偏移、外眉高低差、张嘴和收唇最大的各一成。对比方向符号和误差，按身份配对复算独立 Py-Feat AU 与动作误差下降量的相关性。只读取已封存的正式汇总和局部测量，输出分组统计。两列快速路径及其他成品都完成动作测量后执行。

```bash
dpp_stage run_direction_dev env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.expression_audit" dpp_direction_dev --dev
dpp_stage run_direction_full env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.expression_audit" dpp_direction_full
```

### 按风险追加固定候选

在主面板观察到身份代价退化后，增加一个旧排序对照和两个预算对照。两个生成入口都在隔离模式运行，先重开并核对已经封存的 Scout 和固定候选，不用修正槽。两组选择全部落盘才开始新增列的正式评分。离线重组用于固定样本，实测由独立的 `cascade_time` 从原始文件生成。

```bash
dpp_stage run_route_dev env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.cascade" dpp_route_dev
dpp_stage run_route_more env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.cascade" dpp_route_more --prior dpp_route_dev
dpp_stage run_route_probe python -u -m "$pkg.cascade_time" dpp_route_probe --smoke
dpp_stage run_route_score env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.cascade_score" dpp_route_eval dpp_route_dev
dpp_stage run_route_full env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.cascade_score" dpp_route_full dpp_route_more --prior dpp_route_eval
dpp_stage run_route_act1 env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_route_act_dev --run dpp_route_eval
dpp_stage run_route_act2 env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_route_act_more --run dpp_route_full
dpp_stage run_route_mov env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_route_mov_full dpp_route_act_dev dpp_route_act_more
dpp_stage run_route_time python -u -m "$pkg.cascade_time" dpp_route_times
```

`dpp_route_full/evaluation/census` 的六列依次为 D+、Legacy、Scout、ScoutOld、Cascade、Union。表中成品可回溯至各自的父目录。计时阶段单独占卡，轮换真实执行三种预算。先把预筛和固定路径涉及的布局都预热并锁定，再逐张从文件解码。Cascade 未达到触发条件时完全跳过 16 人搜索。

<details>
<summary>按原图表情、教师分歧和同一身份复算追加方案的成败变动与代理复用</summary>

仅在两批正式结果都封存后执行。与重对齐 TAR 统计分离，重复使用同一身份只统计代理一致的无序图对，排除对角线。只保留组计数和总体复用率。

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import csv
import numpy as np
from scripts.portrait_val.anon import contract as c
from scripts.portrait_val.dpp import cascade, diagnose, report, review, sources
from scripts.portrait_val.motion_metrics import transitions
from scripts.portrait_val.protocol import check, digest, read, write

dest = c.local(c.BASE / "dpp_route_breakdown" / "evaluation")
dest.parent.mkdir(exist_ok=False)
dest.mkdir(exist_ok=False)
_, rows = sources.rows()
names = ["Dplus", *cascade.ARMS]
seals, pieces, trials = {}, [], []
for key in ("dpp_route_eval", "dpp_route_full"):
    stamp = c.BASE / key / "evaluation/completion.json"
    seals[key] = digest(stamp)
    data, _ = report.verified(key)
    np.testing.assert_array_equal(data["columns"], names)
    pieces.append(data)
    run, = read(stamp.parent.parent / "frozen.json")["runs"]
    _, items = cascade.reopen(run)
    for j, arm in enumerate(names[1:], 1):
        np.testing.assert_array_equal(data["png_sha256"][:, j], [t[arm]["sha256"] for t in items])
    trials.extend(items)
panel = {k: np.concatenate([p[k] for p in pieces]) for k in (
    "full_index", "paths", "labels", "pred_cls", "original_classes", "top1_hit", "cosine"
)}
np.testing.assert_array_equal(panel["paths"], [t["input"] for t in rows])
np.testing.assert_array_equal(panel["full_index"], [t["full_index"] for t in rows])
np.testing.assert_array_equal(np.sort(panel["full_index"]), np.arange(2604))
aux = diagnose.source_info("dpp_sources", panel["full_index"])
y = panel["original_classes"][:, 0]
pred = panel["pred_cls"][:, :, 0]
hit = panel["cosine"] >= report.TAU
joint = (pred == y[:, None]) & ~hit & ~panel["top1_hit"]
groups = {k: y == j for j, k in enumerate(report.CLASSES)}
groups.update(diagnose.strata(aux))
groups["hard"] = np.isin(y, [report.CLASSES.index(k) for k in report.HARD])
groups["all"] = np.ones(len(y), bool)
with (dest / "changes.csv").open("x") as f:
    writer = csv.writer(f)
    writer.writerow(["group","arm","n","kept","rescued","lost","won_joint","lost_joint"])
    for k, mask in groups.items():
        assert mask.sum() >= 45
        for j, arm in enumerate(names):
            info = transitions(y, pred[:, 0], pred[:, j], mask)
            a, b = joint[:, [0, j]].T
            writer.writerow([k, arm, info["n"], info["after"], info["rescued"], info["lost"],
                             (mask & ~a & b).sum(), (mask & a & ~b).sum()])
with (dest / "repeat.csv").open("x") as f:
    writer = csv.writer(f)
    writer.writerow(["arm","n","same","other","effective","largest","at_least_half"])
    for j, arm in enumerate(names[1:], 1):
        proxies = np.array([t[arm]["proxy"] for t in trials])
        t = review.exposure(panel["labels"], proxies, hit[:, j])
        writer.writerow([arm, t["subjects"], t["same"]["fraction"], t["other"]["fraction"],
                         t["effective"], t["largest"], t["at_least_half"]])
for key, sig in seals.items():
    check(c.BASE / key / "evaluation/completion.json", sig)
write(dest / "complete.json", dict(scores=seals, sha256={
    f.name: digest(f) for f in dest.glob("*.csv")
}))
PY
```

</details>

### 只取消 ViT 语义折减

[固定基础系数配置](../../configs/anonymizer/liveportrait_dpp_fixed_vit.json)与主配置只有 `semantic_floor` 不同。先检验输入统计，再独立做冒烟、训练、内部复算。配对使用各自内部验证最好的权重。两次训练的总损失尺度不同，比较时用主配置统一重算。

```bash
fixed=configs/anonymizer/liveportrait_dpp_fixed_vit.json
dpp_stage run_profile env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.supervision" profile dpp_profile
dpp_stage run_fixed_smoke bash scripts/portrait_val/run_dpp.sh fit smoke dpp_fixed_probe --config "$fixed"
dpp_stage run_fixed_train bash scripts/portrait_val/run_dpp.sh fit fit dpp_fixed --probe dpp_fixed_probe --config "$fixed"
dpp_stage run_fixed_pair python -u -m "$pkg.supervision" compare dpp_semantic
```

在相同开发图像上保留十六代理预算和完整对照。固定系数组不另加同代理动作修正。`paired_control` 只合并双方已封存的 Same、Legacy、Balanced、Expression 和 Private 及一份逐图核对相同的 D+。`Fixed` 前缀表示使用固定 ViT 基础系数。

```bash
dpp_stage run_fixed_preview python -u -m "$pkg.generate" smoke dpp_fixed_dev standard --model dpp_fixed
dpp_stage run_fixed_images python -u -m "$pkg.generate" rest dpp_fixed_dev standard --model dpp_fixed
dpp_stage run_fixed_score env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.score" dpp_fixed_eval dpp_fixed_dev
dpp_stage run_fixed_compare env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.paired_control" dpp_fixed_pair dpp_dev dpp_fixed_eval
```

固定权重在开发集的五列主 ECR 点估计均上升，同一代理对照的四难类区间也支持继续查验。保留开发集封条，沿用全部选择器、预算及第 5 轮权重。补集冒烟后运行其余部分。下列合并程序只读已评分的两批结果，按两侧封条逐一校验来源。重算的开发集 summary、paired、confusion 三份 CSV 均须与原单项对照字节一致。

```bash
dpp_stage run_fixed_actions env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_fixed_act_dev --run dpp_fixed_eval
dpp_stage run_fixed_motion env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_fixed_mov_dev dpp_fixed_act_dev
dpp_stage run_fixed_more_probe python -u -m "$pkg.generate" smoke dpp_fixed_more standard --model dpp_fixed --prior dpp_fixed_dev
dpp_stage run_fixed_more_images python -u -m "$pkg.generate" rest dpp_fixed_more standard --model dpp_fixed --prior dpp_fixed_dev
dpp_stage run_fixed_more_score env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.score" dpp_fixed_full dpp_fixed_more --prior dpp_fixed_eval
dpp_stage run_fixed_census env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.paired_census" dpp_fixed_census
dpp_stage run_fixed_more_actions env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_fixed_act_more --run dpp_fixed_full
dpp_stage run_fixed_more_motion env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_fixed_mov_full dpp_fixed_act_dev dpp_fixed_act_more
dpp_stage run_fixed_album env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.paired_album" dpp_fixed_album
```

`$base/dpp_fixed_census/evaluation` 保存补集汇总，子目录 `dev` 和 `census` 分别保存 384 张与完整有效 Val 的汇总。`changes.csv` 使用实际张数。开发集其余指标仍有设计权重。配对图册需要已有的 `dpp_act_base`、`dpp_act_dev` 和 `dpp_act_more`。程序用同一原图的同一槽位核对两套候选身份和成品摘要，单独报告配对动作误差和重复代理率。图册不显示额外修正槽。

### 快速路径的真实重跑

原始 `latency` 阶段的基准为种子 42 固定的 32 张。独立启动，模型常驻，按图轮换预算顺序。模型计时从内存中已有画布与几何开始，GPU 前后同步。另一只时钟额外包含读取原图、几何和把赢家编码为内存 PNG。为核验而解码归档、写多候选日志、离线评分都在两个时钟之外。峰值为 Torch 分配量。分开报告模型加载、预热和正式样本。

```bash
dpp_stage run_graph_probe python -u -m "$pkg.graph_latency" dpp_graph_smoke dpp_fast_dev dpp_scout_dev --smoke
dpp_stage run_graph_latency python -u -m "$pkg.graph_latency" dpp_graph_times dpp_fast_dev dpp_scout_dev
```

CUDA Graph 使用单卡单流和冻结参数。预热时检查每个布局的输出与原调用一致，预热后遇到新布局立即报错。每次重新输入张量，复制输出以免后续重放覆盖旧值。复核包括初稿和成品个数、扩展决定、已适配候选、赢家编号和全部赢家像素。若核对失败，保留该次日志并单列差异，不能把加速时间套到原指标上。

最后用[原文件重跑](../../scripts/portrait_val/dpp/file_latency.py)核对实际开销。这个入口不读缓存几何来生成图像。先读取原图并重做 MediaPipe 检测、画布和蒙版，再运行全部阶段，直至新 PNG 刷入磁盘。只有计时结束后才对比旧几何、成品、代价和候选。参考封条是启动条件，首次检查文件可能已使操作系统的文件缓存变热。每条路径单图处理，逐行轮换执行次序。`smoke` 和 `dev` 要求三条快速路径均已封存，`val` 另要求补集封存。完整 Val 中随机抽取 128 张时先按 V 序号排序，以种子 42 无放回抽样。

```bash
dpp_stage run_file_smoke python -u -m "$pkg.file_latency" dpp_file_smoke smoke
dpp_stage run_file_dev python -u -m "$pkg.file_latency" dpp_file_dev dev
dpp_stage run_file_val python -u -m "$pkg.file_latency" dpp_file_val val
```

在同一个原文件入口重测 D+ 和固定预算的 D++。D+ 单独加载历史模型，两个新版固定预算则轮换执行。每次都从磁盘原图重新检测，并在计时结束后逐一核对 16 张成品及额外修正槽。重测与历史独立计时均保留。

```bash
dpp_stage run_old_probe python -u -m "$pkg.file_control" baseline dpp_file_old_probe --smoke
dpp_stage run_std_probe python -u -m "$pkg.file_control" fixed dpp_file_std_probe --smoke
dpp_stage run_old_latency python -u -m "$pkg.file_control" baseline dpp_file_old
dpp_stage run_std_latency python -u -m "$pkg.file_control" fixed dpp_file_std
```

实测同时记录整卡占用。每个进程从加载到退出期间，以 `nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 250` 独立采样，进程完成后结束该采样器。远端 `dpp_speed_device/{eye,old,std,dev,val}.csv` 分别对应 ScoutEye 预缓存、历史 D+ 重测、两个 16 代理版本、三条快速路径的 32 张和 128 张。每个文件第一列的最大值是本次观察到的 MiB 峰值，可能漏掉不足 250 ms 的瞬时分配。Torch 分配和保留量另见各自的 `latency.json`。

<details>
<summary>配对计算文件级均值、低于一秒的比例和耗时比</summary>

下列统计只在四个原文件测量均完成后离线运行。计时样本按图等权，用同一组身份抽样重算均值和均值比。扩展分组只作描述，两个组的输入难度不同。

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import numpy as np
from scripts.portrait_val import direct384 as direct
from scripts.portrait_val.anon import contract as c
from scripts.portrait_val.motion_metrics import Paired, estimate
from scripts.portrait_val.protocol import check, digest, read, write

full, dev, _ = direct.inputs()
order = np.array([*dev, *sorted(set(range(len(full))) - set(dev))])
np.testing.assert_array_equal(np.sort(order), np.arange(2604))
summary, hashes = {}, {}
for split, parts in [('dev', ['old', 'std', 'dev']), ('val', ['val'])]:
    sample = (np.asarray(direct.RANDOM) if split == 'dev' else
              np.argsort(order)[np.random.default_rng(42).choice(2604, 128, replace=False)])
    ids = [full[i].label for i in order[sample]]
    boot = Paired(ids, np.ones(len(ids)))
    ms, rates, phases = {}, {}, {}
    for part in parts:
        root = c.local(c.BASE / ('dpp_file_' + part))
        trial = read(root / 'latency.json')
        hashes[part] = digest(root / 'latency.json')
        check(root / 'plan.json', trial['plan'])
        np.testing.assert_array_equal(read(root / 'plan.json')['indices'], sample)
        for arm, rows in trial['rows'].items():
            assert arm not in ms and len(rows) == len(ids)
            assert all(t['same_result'] and t['same_slot'] and
                       t['same_candidates'] == t['adapted'] for t in rows)
            t = np.array([r['io_ms'] for r in rows])
            assert (t > 0).all()
            ms[arm] = boot.ratio(t)
            np.testing.assert_allclose(ms[arm][0], trial['summary'][arm]['with_io']['mean_ms'])
            rates[arm] = estimate(boot.ratio(t < 1000))
            extra = np.array([r['expanded'] for r in rows])
            phases[arm] = [float(t[m].mean()) if m.any() else None for m in (~extra, extra)]
    summary[split] = dict(
        n=len(ids), identities=boot.n, means={a: estimate(v) for a, v in ms.items()},
        subsecond=rates, regular_expanded=phases,
        relative={a: estimate(ms['Dplus'] / v) for a, v in ms.items()} if split=='dev' else {},
        eye_penalty=estimate(ms['ScoutEye'] - ms['Scout']),
    )
out = c.local(c.BASE / 'dpp_speed_pairs')
out.mkdir(exist_ok=False)
write(out / 'results.json', summary)
write(out / 'complete.json', dict(files=hashes, sha256=digest(out / 'results.json')))
PY
```

</details>

### 补齐固定排序和同一批 128 张的计时

增加固定十六代理的三个实际输出列以及固定语义的四列，使用同一批 32 张开发原图。原 D+ 与追加搜索各自再独立运行 128 张文件测试。追加搜索必须同时提供补集与开发集封条。新冒烟特意覆盖两个分组。定时期间只运行被测程序与显存采样，不与训练或图册任务重叠。

```bash
dpp_stage run_file_add_probe python -u -m "$pkg.file_control" additional dpp_file_add_probe --smoke
dpp_stage run_fixed_timer_probe python -u -m "$pkg.file_control" ablation dpp_file_fixed_probe --parent dpp_fixed_dev --smoke
dpp_stage run_old128_probe python -u -m "$pkg.file_control" baseline dpp_file_more_old_probe --val --smoke
dpp_stage run_route128_probe python -u -m "$pkg.cascade_time" dpp_route_more_probe --more dpp_route_more --smoke
dpp_stage run_solo_probe python -u -m "$pkg.cascade_time" dpp_solo_probe --profile scout --more dpp_route_more --smoke
dpp_stage run_compact_probe python -u -m "$pkg.cascade_time" dpp_compact_probe --profile compact --smoke
dpp_stage run_file_add python -u -m "$pkg.file_control" additional dpp_file_add
dpp_stage run_fixed_timer python -u -m "$pkg.file_control" ablation dpp_file_fixed --parent dpp_fixed_dev
dpp_stage run_old128 python -u -m "$pkg.file_control" baseline dpp_file_more_old --val
dpp_stage run_route128 python -u -m "$pkg.cascade_time" dpp_route_more_times --more dpp_route_more
dpp_stage run_solo python -u -m "$pkg.cascade_time" dpp_solo --profile scout --more dpp_route_more
dpp_stage run_compact python -u -m "$pkg.cascade_time" dpp_compact --profile compact
```

`--profile scout` 只跑 ScoutOld，在 128 张上记录独立进程的显存。另用 `--profile compact` 重跑 32 张三条路径，保留六个冻结子网的图重放，解码器走普通前向计算。所有批量、候选、质量校验、预热和时钟边界不变。设备采样另存于 `dpp_add_device/{additional,fixed32,old128,route128,solo128,compact32}.csv`。下面的扩展版同时核验早期与后续计时目录以及这两次不同显存配置的输出。原始文件只读，均值比一律用同组 D+ 和当前方案的均值相除。

<details>
<summary>重算两批原图的配对区间</summary>

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import numpy as np
from scripts.portrait_val import direct384 as direct
from scripts.portrait_val.anon import contract as c
from scripts.portrait_val.motion_metrics import Paired, estimate
from scripts.portrait_val.protocol import check, digest, read, write

full, dev, _ = direct.inputs()
order = np.array([*dev, *sorted(set(range(len(full))) - set(dev))])
np.testing.assert_array_equal(np.sort(order), np.arange(2604))
summary, hashes = {}, {}
for split, parts in [('dev', ['old', 'std', 'dev', 'add', 'fixed', 'route_times']), ('val', ['val', 'more_old', 'route_more_times'])]:
    sample = (np.asarray(direct.RANDOM) if split == 'dev' else
              np.argsort(order)[np.random.default_rng(42).choice(2604, 128, replace=False)])
    ids = [full[i].label for i in order[sample]]
    boot = Paired(ids, np.ones(len(ids)))
    ms, rates, phases = {}, {}, {}
    for part in parts:
        prefix = 'dpp_' if part.startswith('route_') else 'dpp_file_'
        root = c.local(c.BASE / (prefix + part))
        trial = read(root / 'latency.json')
        hashes[part] = digest(root / 'latency.json')
        check(root / 'plan.json', trial['plan'])
        key = 'tests' if part.startswith('route_') else 'indices'
        np.testing.assert_array_equal(read(root / 'plan.json')[key], sample)
        for arm, rows in trial['rows'].items():
            assert arm not in ms and len(rows) == len(ids)
            assert all(t['same_result'] and t['same_slot'] and
                       t['same_candidates'] == t['adapted'] for t in rows)
            t = np.array([r['io_ms'] for r in rows])
            assert (t > 0).all()
            ms[arm] = boot.ratio(t)
            np.testing.assert_allclose(ms[arm][0], trial['summary'][arm]['with_io']['mean_ms'])
            rates[arm] = estimate(boot.ratio(t < 1000))
            extra = np.array([r['expanded'] for r in rows])
            phases[arm] = [float(t[m].mean()) if m.any() else None for m in (~extra, extra)]
    summary[split] = dict(
        n=len(ids), identities=boot.n, means={a: estimate(v) for a, v in ms.items()},
        subsecond=rates, regular_expanded=phases,
        relative={a: estimate(ms['Dplus'] / v) for a, v in ms.items()},
        eye_penalty=estimate(ms['ScoutEye'] - ms['Scout']),
    )
    tag, profile = ('compact', 'compact') if split == 'dev' else ('solo', 'scout')
    route = read(c.local(c.BASE / ('dpp_' + parts[-1])) / 'latency.json')
    root = c.local(c.BASE / ('dpp_' + tag))
    alt = read(root / 'latency.json')
    plan = read(root / 'plan.json')
    check(root / 'plan.json', alt['plan'])
    assert plan['profile'] == profile and not plan['smoke']
    hashes[tag] = digest(root / 'latency.json')
    np.testing.assert_array_equal(plan['tests'], sample)
    arms = ['ScoutOld'] if split == 'val' else ['ScoutOld', 'Cascade', 'Union']
    assert sorted(alt['rows']) == sorted(arms)
    comparison = {}
    for arm in arms:
        rows = alt['rows'][arm]
        for first, second in zip(route['rows'][arm], rows, strict=True):
            assert second['same_slot'] and second['same_result']
            assert second['same_candidates'] == second['adapted']
            assert all(first[k] == second[k] for k in (
                'png', 'attempted', 'adapted', 'expanded', 'second'))
        values = boot.ratio([r['io_ms'] for r in rows])
        comparison[arm] = dict(mean=estimate(values), delta=estimate(values - ms[arm]),
                               speedup=estimate(ms['Dplus'] / values))
    summary[split]['memory_profile'] = comparison
out = c.local(c.BASE / 'dpp_speed_matrix')
out.mkdir(exist_ok=False)
write(out / 'results.json', summary)
write(out / 'complete.json', dict(files=hashes, sha256=digest(out / 'results.json')))
PY
```

</details>

### 复查眼部细节、投影和贴回边界

先完成主面板、ScoutEye 与追加搜索的两批正式评测和局部测量。[投影核验](../../scripts/portrait_val/dpp/surface.py)读取已封存图像，复用此前六列投影，再补六列。只保存组均值和区间，不把结果传回在线排序器。

```bash
dpp_stage run_surface_probe env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.surface" dpp_surface_probe --smoke
dpp_stage run_surface env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.surface" dpp_surface
```

<details>
<summary>按真实槽号复核旧代价合选的眼区填充情况</summary>

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
from scripts.portrait_val.anon import contract as c, four
from scripts.portrait_val.dpp import cascade, review
from scripts.portrait_val.protocol import digest, write

dest = c.local(c.BASE / "dpp_route_eyes" / "evaluation")
dest.parent.mkdir(exist_ok=False)
dest.mkdir(exist_ok=False)
rows = {name: [] for name in cascade.ARMS}
stamps = {}
for suffix in ("dev", "more"):
    run = "dpp_route_" + suffix
    _, trials = cascade.reopen(run)
    stamps[run] = digest(c.BASE / run / "frozen.json")
    first, other = [four.rows("dpp_" + mode + "_" + suffix) for mode in ("scout", "std")]
    for t, a, b in zip(trials, first, other, strict=True):
        assert t["full_index"] == a["full_index"] == b["full_index"]
        group = a["proposals"] + b["proposals"][:16]
        assert len(group) == t["size"] + 16
        for name in rows:
            record = group[t["choices"][name]]
            assert record["sha256"] == t[name]["sha256"]
            rows[name].append(record)
assert all(len(values) == 2604 for values in rows.values())
summary = {k:review.selected(v) for k,v in rows.items()}
write(dest / "results.json", summary)
write(dest / "complete.json", dict(seals=stamps, sha256=digest(dest/"results.json")))
PY
```

</details>

<details>
<summary>只用独立量检查现有预算内是否能替换眼区细节不足的赢家</summary>

在对应的 Scout 与十六人候选已封存后执行。拒绝读取评测目录。只记录每个可用性条件的总数，不创建新决策。

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
from scripts.portrait_val.anon import contract as c
c.protect()
from scripts.portrait_val.anon import four
from scripts.portrait_val.dpp import cascade
from scripts.portrait_val.protocol import write, digest

def hollow(p):
    return any(x["visible"] >= 16 and 4*x["filled"] >= x["visible"] for x in p["eyes"])

def flag(p):
    return hollow(p) or p["local"]["eye_gap"] > 0.45

def valid(p):
    return (not flag(p) and p["local"]["presence"] >= .75
            and p["independent"]["tracked"] and not p["independent"]["fallback"])

out = c.local(c.BASE / "dpp_guard_check")
out.mkdir(exist_ok=False)
stats = {arm: dict(n=0, warning=0, hollow=0, alternative=0, old=0, multi=0, local=0)
         for arm in cascade.ARMS}
refs = {}
for split in ("dev", "more"):
    names = ["dpp_" + k + "_" + split for k in ("route","scout","std")]
    for key in names:
        refs[key] = digest(c.BASE / key / "frozen.json")
    _, choices = cascade.reopen(names[0])
    packs = [four.rows(t) for t in names[1:]]
    for t, a, b in zip(choices, *packs, strict=True):
        assert t["full_index"] == a["full_index"] == b["full_index"]
        first, extra = a["proposals"], b["proposals"][:16]
        assert len(first) == t["size"] and len(extra) == 16
        all_items = first + extra
        for arm, counts in stats.items():
            pool = (extra if arm == "Legacy" else all_items if arm == "Union"
                    or (arm == "Cascade" and t["extra"]) else first)
            picked = all_items[t["choices"][arm]]
            assert picked in pool and picked["sha256"] == t[arm]["sha256"]
            counts["n"] += 1
            if not flag(picked): continue
            counts["warning"] += 1
            counts["hollow"] += int(hollow(picked))
            good = [v for v in pool if valid(v)]
            old = [v for v in good if v["cost"]["privacy"] <= picked["cost"]["privacy"]]
            multi = [v for v in old if v["scores"]["risk"] <= picked["scores"]["risk"]]
            local = [v for v in multi if v["local"]["error"] <= picked["local"]["error"]]
            for key, values in zip(("alternative","old","multi","local"),
                                   (good, old, multi, local), strict=True):
                counts[key] += int(bool(values))
assert all(t["n"] == 2604 for t in stats.values())
write(out / "results.json", stats)
write(out / "complete.json", dict(files=refs, sha256=digest(out / "results.json")))
PY
```

</details>

### 受控图册与离线缺陷筛查

等待 `actions-more` 和完整评分落盘。`--focus` 和 `--fast` 选择查看器的两个默认列，实际候选和分数均已锁定。解压后直接打开 `index.html`，也可打开单文件 `quick.html`。含原图的人脸资料只放在受控环境，勿提交 Git 或公开托管。

```bash
dpp_stage run_album bash "$panel" album --full-zip --focus Refined --fast ScoutEye --eye-pair dpp_eye_full --route-pair dpp_route_full
(cd "$base/dpp_album" && sha256sum -c SHA256SUMS)
dpp_stage run_route_album env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.album" dpp_route_album dpp_full dpp_route_mov_full dpp_route_act_dev dpp_route_act_more --focus Union --fast ScoutOld --eye-pair dpp_eye_full --route-pair dpp_route_full --full-zip
(cd "$base/dpp_route_album" && sha256sum -c SHA256SUMS)
```

可选的离线检查只读取完整无损包和本地模型。使用 [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)，数据盘缓存为 `$data/dpp_vqa_8b`。源自[发布方的 ModelScope 仓库](https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct)，修订 `1610d9f98460d59272cd9963efdf92f0cd3c8dc9`。该模型不用于训练、选择、匿名化或任何正式表情评分。只用原生 Transformers、BF16 和 safetensors，无需安装仓库代码。在打开图像前校验资产清单、文件长度、全部 SHA-256 和图册封条。运行时关闭联网加载、远端代码与遥测，并在 Python 审计钩子中拒绝套接字连接。

```bash
# 已有归档只需要这两项检查
sha256sum "$data/dpp_vqa_8b/complete.json"
python - <<'PY'
from scripts.portrait_val.dpp import visual_check as qc
qc.verify_model(qc.c.DATA / "dpp_vqa_8b")
PY
dpp_stage run_fields_probe python -u -m "$pkg.field_check" dpp_fields_smoke --smoke
dpp_stage run_visual python -u -m "$pkg.field_check" dpp_visual
dpp_stage run_inspection env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.inspection" dpp_inspection
dpp_stage run_route_visual python -u -m "$pkg.field_check" dpp_route_visual --album dpp_route_album
dpp_stage run_route_inspection env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.inspection" dpp_route_inspection --visual dpp_route_visual --album dpp_route_album
```

两条 inspection 命令各自核对对应图册、任务顺序和交换前后的记录。两套检查目录中的 `results.json` 按组汇总两侧同时判有、同时判无、同时看不清和换位不一致的次数。解析失败不计作正常。历史七例和其余逐项提示在受控文件 `dpp_inspection/review.md` 和 `dpp_route_inspection/review.md`，内含返回完整图册和七例总览的相对链接。它只供复查，先完成盲评再阅读。

重建时只向全新目录下载 `chat_template.json`、`config.json`、`generation_config.json`、`merges.txt`、`model.safetensors.index.json`、`preprocessor_config.json`、`tokenizer.json`、`tokenizer_config.json`、`video_preprocessor_config.json`、`vocab.json` 和四个 `model-0000?-of-00004.safetensors`。下载阶段不读任何实验数据，与推理分开。以下步骤根据文件重构清单并核对已审定的摘要。仅在没有原清单的情况下使用。

```bash
python - <<'PY'
import hashlib
import json
from scripts.portrait_val.dpp import visual_check as qc
folder = qc.c.local(qc.c.DATA / "dpp_vqa_8b")
files = {p.name: {"size": p.stat().st_size, "sha256": qc.digest(qc.c.local(p))}
         for p in folder.iterdir() if p.is_file()}
data = {"model": qc.MODEL, "revision": qc.REVISION, "files": files}
blob = json.dumps(data, sort_keys=True, indent=2).encode()
assert hashlib.sha256(blob).hexdigest() == qc.MANIFEST
with (folder / "complete.json").open("xb") as stream:
    stream.write(blob)
PY
```

历史编号为开发集零基位置，`V` 对应完整有效 Val 的零基位置。程序始终把参照放左边，隐藏版本名，两次交换中、右列。两次都有同一标记才列为复查线索。解析失败和不确定均不充当阴性证据。检查的是自动筛查的可重复性，仍需人工判断自然度。

原始自由格式冒烟 `python -u -m "$pkg.visual_check" dpp_visual_smoke --smoke` 解析失败，保留在 `dpp_visual_smoke`，不再作为正式入口。复查六份回复的格式，零份含完整 A、B 标签，只有两份数字总数符合预期。改为[逐项检查](../../scripts/portrait_val/dpp/field_check.py)，保留原图、双向顺序、抽样和八个问题，只改变每次提问的范围与允许输出的符号。每项同时输入两种左右排列，固定一个空格分隔，两个数字都允许从 0、1、2 中独立生成，分别表示未见问题、明确提示、无法判断。贴回前后只查前六项。任一字段无法解析均不算通过冒烟。该项是独立机器筛查，不能替代人工打分。

### 匿名列双选复核

[双列目检](../../scripts/portrait_val/dpp/paired_view.py)使用完整图册中的全量随机 32 张，每张原图分别与两条展示路径比较，另有 16 道控制题。题目按固定种子分配，A、B 两侧机会相同。分开测动作相似与画面自然，同一来源的两个比较至少相隔 32 个题号。人工与机器各自独立，不共用答卷。

```bash
dpp_stage run_blind env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.paired_view" pack dpp_blind
dpp_stage run_choice_probe python -u -m "$pkg.paired_view" smoke dpp_choice_smoke
dpp_stage run_choice python -u -m "$pkg.paired_view" compare dpp_choice
dpp_stage run_route_blind env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.paired_view" pack dpp_route_blind --album dpp_route_album
dpp_stage run_route_choice_probe python -u -m "$pkg.paired_view" smoke dpp_route_choice_smoke --album dpp_route_album --parent dpp_route_blind
dpp_stage run_route_choice python -u -m "$pkg.paired_view" compare dpp_route_choice --album dpp_route_album --parent dpp_route_blind
```

人工版仅需各自的 `pack`。受控目录下解压 `$base/dpp_blind/paired.zip` 或 `$base/dpp_route_blind/paired.zip`，打开 `questions.html`。可离线保存进度。先完成并保存答卷，最后再载入 `key.json` 查看汇总，页面不会上传文件。各自的 `smoke` 和 `compare` 复用已核验的离线模型，对同一对图交换两侧各运行一次。模型的原始选择和汇总在 `$base/dpp_choice/` 和 `$base/dpp_route_choice/`，相同偏好、持平、无法判断、交换不一致、格式失败分别计数。汇总中的 `baseline` 为 D+，`other` 为本次对照列。相同图出现稳定偏好计为 `false_preference`。不将机器偏好解释为人工测评。

首套默认比较 Refined 与 ScoutEye 各自相对 D+ 的变化，追加套对应 Union 与 ScoutOld。两套使用相同的随机输入和控制题，不能当成两份独立的 32 张样本。请保留各自文件夹，避免同名文件互相覆盖。

### 在原十六人中执行预筛

[Draw16](../../scripts/portrait_val/dpp/draw16.py) 只改变 ScoutOld 可选择的代理集合。承接 [ScoutOld 的封存和评分](#按风险追加固定候选)。在本轮主面板与追加搜索复核之后前瞻设置新的扩量条件，提交 `6469a1e`。沿用 `dpp_main` 与 `dpp_forecast`、原有 64 人标准化统计和独立排序。每张只允许按 V 的原始随机数规则抽出的 16 人进入预筛。原始 prior、屏蔽后 prior、首轮选择、完整候选和最后的选择都记录在受控目录。

已知历史数据上的预检只跑 CPU，不调用正式评测栈。核对 384 张的原预筛清单并确认新限制生效。下列命令仅在没有对应产物的新目录执行。

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
from scripts.portrait_val.anon import contract as c
c.protect()
import numpy as np
from scripts.portrait_val.anon import four, partners
from scripts.portrait_val.dpp import bank, draw16, rank, sources
from scripts.portrait_val.protocol import digest, write
full, rows = sources.rows()
plan = draw16.plan_for(rows[:384], None)
assert len(full) == 2604 and plan["n"] == 384 and len(plan["smoke"]) == 11
proxies = bank.load()
observed = []
for old, row in zip(four.rows("dpp_scout_dev"), rows[:384], strict=True):
    i = row["full_index"]
    assert old["full_index"] == i and old["mode"] == "scout"
    assert rank.replay(old, i, None, proxies) == old["choices"]
    masked = draw16.restrict(old["prior"], i)
    order = rank.ordered(proxies, masked, 16)
    assert set(order) == set(partners.partners(i))
    overlaps = [len(set(order[:n]) & set(old["shortlist"][:n])) for n in (4, 8)]
    observed.append(overlaps)
root = c.local(c.BASE / "dpp_draw_precheck")
root.mkdir(exist_ok=False)
write(root / "complete.json", dict(
    n=len(observed), code=digest(draw16.__file__), smoke=len(plan["smoke"]),
    overlap=np.mean(observed, axis=0).tolist(),
))
PY
```

生成程序先在 11 张冒烟图上逐图检查支持区、背景、重新计算的代理顺序与选择，并写入受控预览。后续可在没有其他写入时用同一 `rest` 命令和新的日志名恢复未封存的结果。检查 384 张封条后进入[独立评分](../../scripts/portrait_val/dpp/draw16_score.py)。开发决策在 `$base/dpp_draw_eval/evaluation/check.json`。仅当原七个目标全部达标且同身份图对代理复用率严格低于 8% 时，才会运行补集。条件按未舍入值判断。评测进程只向执行者报告汇总决定，图像生成从未读取该文件。

```bash
dpp_stage run_draw_smoke python -u -m "$pkg.draw16" smoke dpp_draw_dev
dpp_stage run_draw_rest python -u -m "$pkg.draw16" rest dpp_draw_dev
dpp_stage run_draw_score env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.draw16_score" dpp_draw_eval dpp_draw_dev
dpp_stage run_draw_measure env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_draw_act_dev --run dpp_draw_eval
dpp_stage run_draw_mov env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_draw_mov_dev dpp_draw_act_dev
dpp_stage run_draw_clk_probe python -u -m "$pkg.draw16_time" dpp_draw_time_probe dpp_draw_dev --smoke
```

`predictions.npz` 与局部测量保留 D+ 和新增列。汇总表从旧封条取回 ScoutOld 的既有结果，核对历史 D+、身份、权重、图库、参考特征和阈值后，再在相同的身份重采样中加上 ScoutOld。成品复用比例由两套独立的生成记录核对。

补集沿用已通过开发条件的配置。以下命令逐项核对前序退出码和摘要后再运行。

```bash
dpp_stage run_draw_more_smoke python -u -m "$pkg.draw16" smoke dpp_draw_more --prior dpp_draw_dev
dpp_stage run_draw_more_rest python -u -m "$pkg.draw16" rest dpp_draw_more --prior dpp_draw_dev
dpp_stage run_draw_full env PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" python -u -m "$pkg.draw16_score" dpp_draw_full dpp_draw_more --prior dpp_draw_eval
dpp_stage run_draw_measure_more env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.measure" dpp_draw_act_more --run dpp_draw_full
dpp_stage run_draw_mov_full env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.movement" dpp_draw_mov_full dpp_draw_act_dev dpp_draw_act_more
dpp_stage run_draw_val_probe python -u -m "$pkg.draw16_time" dpp_draw_time_val_probe dpp_draw_dev --more dpp_draw_more --smoke
```

同图计时依赖前面补测的 D+ 和 ScoutOld。单卡独占，先执行[原文件重跑](../../scripts/portrait_val/dpp/draw16_time.py)并记录整卡采样，再配对复算。

```bash
report="$base"
python - "$report/dpp_draw_device" "$pkg" <<'PY'
import sys,subprocess,os
from pathlib import Path
root=Path(sys.argv[1])
assert root.resolve()==Path.cwd()/root
root.mkdir(exist_ok=False)
plan=[('draw32','draw16_time dpp_draw_time_dev dpp_draw_dev'),('draw128','draw16_time dpp_draw_time_val dpp_draw_dev --more dpp_draw_more')]
for k,s in plan:
    with (root/f'{k}.csv').open('xb') as f:
        sampler=subprocess.Popen(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits','-lms','250'],stdout=f)
        try:
            args=(sys.argv[2]+'.'+s).split()
            subprocess.run([sys.executable,'-u','-m',*args],check=True)
        finally:
            if sampler.poll() is None:
                sampler.terminate()
            sampler.wait()
PY
```

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import numpy as np
from scripts.portrait_val import direct384 as direct
from scripts.portrait_val.anon import contract as c
from scripts.portrait_val.motion_metrics import Paired, estimate
from scripts.portrait_val.protocol import check, digest, read, write

full, dev, _ = direct.inputs()
order = np.array([*dev, *sorted(set(range(len(full))) - set(dev))])
summaries, hashes = {}, {}
for split, old, scout in [("dev", "file_old", "route_times"), ("val", "file_more_old", "route_more_times")]:
    ids = (np.asarray(direct.RANDOM) if split == "dev" else
           np.argsort(order)[np.random.default_rng(42).choice(2604, 128, replace=False)])
    boot = Paired([full[i].label for i in order[ids]], np.ones(len(ids)))
    rates = {}
    for tag, arm in [(old, "Dplus"), (scout, "ScoutOld"), ("draw_time_"+split, "Draw16")]:
        root = c.local(c.BASE / ("dpp_" + tag))
        hashes[tag] = digest(root / "latency.json")
        raw = read(root / "latency.json")
        check(root / "plan.json", raw["plan"])
        plan = read(root / "plan.json")
        key = "indices" if arm == "Dplus" else "tests"
        np.testing.assert_array_equal(plan[key], ids)
        rows = raw["rows"] if arm == "Draw16" else raw["rows"][arm]
        assert len(rows)==len(ids)
        assert all(r["same_result"] and r["same_slot"] and r["same_candidates"] == r["adapted"]
                   for r in rows)
        rates[arm] = boot.ratio([r["io_ms"] for r in rows])
        np.testing.assert_allclose(rates[arm][0], raw["summary"][arm]["with_io"]["mean_ms"])
    summaries[split] = dict(
        n=len(ids), subjects=boot.n, mean=estimate(rates["Draw16"]),
        delta=estimate(rates["Draw16"] - rates["ScoutOld"]),
        speedup=estimate(rates["Dplus"] / rates["Draw16"]),
        subsecond=estimate(boot.ratio([r["io_ms"] < 1000 for r in rows])),
    )
dest = c.local(c.BASE / "dpp_draw_speed")
dest.mkdir(exist_ok=False)
write(dest / "results.json", summaries)
write(dest / "complete.json", dict(inputs=hashes, sha256=digest(dest / "results.json")))
PY
```

[图册 D](../../scripts/portrait_val/dpp/draw16_album.py) 在全量正式评分后即可单独运行。它只导出精选图，两个预筛器各自的成品及赢家按真实槽号展开。包内的 `goals.csv` 按三种样本范围复算基本目标的配对抽样分布，`teachers.csv` 给出两位独立教师的分组均值和配对差。

```bash
dpp_stage run_draw_book env CUDA_VISIBLE_DEVICES="" python -m "$pkg.draw16_album" dpp_draw_album --full
```

### 一次取回四套精选图册和两套盲评

合并包保留各自原始文件的全部字节，增加离线入口和可在浏览器查看的复查清单。只在获授权的环境保存和解压。已有包先用结果页中的外部 SHA-256 核对，解压至独立空目录，再在解压目录内运行 `sha256sum --quiet -c SHA256SUMS`。打开最外层 `index.html`，需要盲评时先完成两套问卷。对照 C 另含十六代理下的两套训练结果。对照 D 比较相同快速路径在完整代理库与受限候选池中的变化。[同图速览](../../scripts/portrait_val/dpp/cross_view.py)只读取已签名的 A、C 索引，核对相同分组、原图、D+ 代理和眼口裁切坐标后，在浏览器内直接显示两套图册的对应列。

<details>
<summary>从已封存的图册、问卷和复查清单构建合并包</summary>

```bash
CUDA_VISIBLE_DEVICES="" python - "$base" <<'PY'
import hashlib, html, json, os, re, sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile
from scripts.portrait_val.dpp import cross_view

os.umask(0o077)
root = Path(sys.argv[1])
assert root == Path("outputs/reports/val/liveportrait_anon")
dest = root / "dpp_delivery"
assert dest.resolve() == Path.cwd() / dest
dest.mkdir(exist_ok=False)
target = dest / "review.zip"
sha = lambda blob: hashlib.sha256(blob).hexdigest()
def get(p):
    assert p.resolve() == Path.cwd() / p and p.is_file()
    return p.read_bytes()
def metadata(p):
    return json.loads(get(p / "complete.json"))
home = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>ANONTOKYO D++ · 离线复核</title>
<style>
:root{color-scheme:light dark;--key:light-dark(#086358,#83dac6);--line:light-dark(#ccd9d6,#36534f)}
body{font:16px/1.7 system-ui,sans-serif;max-width:53rem;margin:auto;padding:clamp(16px,5vw,58px)}
h1{font-size:clamp(26px,5vw,42px);line-height:1.2;margin:8px 0} small,strong{color:var(--key)}
h2{font-size:20px;margin:0}a{color:var(--key);text-underline-offset:.22em;padding:10px 0;display:inline-block}
nav{display:flex;gap:0 1.5em;flex-wrap:wrap}section{border-top:1px solid var(--line);padding:20px 0}
p{max-width:47rem;margin:8px 0 14px} summary{cursor:pointer;font-weight:600;padding:12px 0}
</style>
<main><small>ANONTOKYO D++　/　PINS VAL</small><h1>动作与合成质量复核</h1>
<p>此包含可识别的人脸。只在受控环境内解压和查看，保留完整目录。需要盲评时请先完成两套答卷，避开下方的方案名和机器复查意见。</p>
<section><h2>01　先独立判断动作和自然度</h2>
<p>每套 80 题，可保存进度。两套题复用同一批 32 张原图。提交整套答案后，在答卷中选择同一目录的 key.json 查看统计。</p>
<nav><a href="dpp_route_blind/questions.html">答卷 A</a><a href="dpp_blind/questions.html">答卷 B</a></nav></section>
<section><h2>02　复查原图、D+ 和新成品</h2>
<p>无需盲评时可直接展开。图册 A、B 各有 14 列，图册 C 有 12 列，图册 D 有 4 列。使用左右键切换样本，按空格放大眼口。开发编号以 # 开头，全量编号以 V 开头。</p>
<details><summary>显示四套无损图册和历史七例</summary>
<nav><a href="compare.html"><strong>同图速览 · 最佳三项和快速版</strong></a></nav>
<p>直接并排看 Original、D+、FixedLegacy 和 ScoutOld。速览读取下方 A 和 C 的共同分组，无需额外获取图片。</p>
<strong>Union 与 ScoutOld</strong>
<nav><a href="dpp_route_album/album/index.html">图册 A · 290 张</a><a href="dpp_route_album/album/historical.png">历史七例 A</a></nav>
<strong>Refined 与 ScoutEye</strong>
<nav><a href="dpp_album/album/index.html">图册 B · 291 张</a><a href="dpp_album/album/historical.png">历史七例 B</a></nav>
<strong>语义权重对照，同一批 16 个代理</strong>
<nav><a href="dpp_fixed_album/album/index.html">图册 C · 两次训练</a><a href="dpp_fixed_album/album/historical.png">历史七例 C</a></nav>
<strong>保持计算方式，改变候选池</strong>
<nav><a href="dpp_draw_album/album/index.html">图册 D · 受限预筛</a><a href="dpp_draw_album/album/historical.png">历史七例 D</a></nav>
<p>图册从不同方案选取案例。四难类、遮挡、眼镜、视线和贴回对照在分组菜单。图册 A、B、C 的全量 2,604 张另见对应的 complete.zip。图册 D 仅含全量抽样。</p>
</details></section>
<section><h2>03　最后核查容易遗漏的细节</h2>
<p>机器复查清单按左右互换后的共同提示整理。没有提示仍可能存在缺陷。各组先核查历史七例，再复核随机、困难动作与投影层。清单中的编号可在相应图册跳转。</p>
<nav><a href="dpp_route_inspection/review.html">复查清单 A</a><a href="dpp_inspection/review.html">复查清单 B</a></nav></section>
</main></html>"""
fingerprints = {}
with ZipFile(target, "x", compression=ZIP_STORED) as out:
    def put(name, data):
        assert re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
        assert ".." not in name and not name.startswith("/") and name not in fingerprints
        fingerprints[name] = sha(data)
        out.writestr(name, data)
    def transfer(archive, signature, prefix):
        assert sha(get(archive)) == signature
        with ZipFile(archive) as src:
            assert not src.testzip() and len(set(src.namelist())) == len(src.namelist())
            for f in src.namelist():
                put(prefix + "/" + f, src.read(f))
    put("index.html", home.encode())
    for tag, total in [("dpp_route_", 290), ("dpp_", 291)]:
        album, blind, check = [root / (tag + k) for k in ("album", "blind", "inspection")]
        stamp = metadata(album)
        assert stamp["compact"] == total and stamp["full"] == 2604
        sums = get(album / "SHA256SUMS")
        assert sha(sums) == stamp["hashes"]
        signed = dict(line.split()[::-1] for line in sums.decode().splitlines())
        transfer(album / "review.zip", signed["review.zip"], album.name + "/album")
        b = metadata(blind)
        assert b["n"] == 80
        transfer(blind / "paired.zip", b["export"], blind.name)
        audit = metadata(check)
        notes = get(check / "review.md")
        assert sha(notes) == audit["notes"] and audit["album"] == signed["complete.zip"]
        put(check.name + "/review.md", notes)
        rows = [line[1:-1].split("|") for line in notes.decode().splitlines()
                if line.startswith("| ") and line.endswith(" |")]
        assert len(rows) == audit["n"] + 2 and all(len(r) == 5 for r in rows)
        head = home.split("<main>")[0].replace("离线复核", "双向机筛清单")
        doc = [head, '<style>table{border-collapse:collapse;font-size:14px;width:100%}'
               'td,th{padding:.55em;border:1px solid var(--line);text-align:left}'
               'tr:first-child{color:var(--key)}div{overflow:auto}table{min-width:40em}'
               '</style><main><a href="../index.html">回到复核目录</a><h1>双向机筛清单</h1>',
               '<p>先独立完成匿名答卷。以下是自动提示，出现分歧或看不清的项目列为待查。'
               '请在图册输入 V 编号复查，前七例各有两条成品对照。</p>',
               f'<a href="../{album.name}/album/index.html">打开对应图册</a><div><table>']
        for i, row in enumerate([rows[0], *rows[2:]]):
            cell = "td" if i else "th"
            doc.append("<tr>" + "".join(
                f"<{cell}>{html.escape(t.strip())}</{cell}>" for t in row) + "</tr>")
        doc.append("</table></div></main></html>")
        put(check.name + "/review.html", "".join(doc).encode())
    fixed = root / "dpp_fixed_album"
    stamp = metadata(fixed)
    assert 32 <= stamp["compact"] <= stamp["full"] == 2604
    sums = get(fixed / "SHA256SUMS")
    assert sha(sums) == stamp["hashes"]
    signed = dict(line.split()[::-1] for line in sums.decode().splitlines())
    transfer(fixed / "review.zip", signed["review.zip"], fixed.name + "/album")
    draw = root / "dpp_draw_album"
    d = metadata(draw)
    assert 32 <= d["compact"] <= d["n"] == 2604
    transfer(draw / "review.zip", d["export"], draw.name + "/album")
    page, shared = cross_view.page(root, fingerprints)
    put("compare.html", page)
    for link in re.findall(r'href="([^"]+)"', home):
        assert link in fingerprints
    listing = "".join(f"{v}  {k}\n" for k, v in sorted(fingerprints.items()))
    put("SHA256SUMS", listing.encode())
with ZipFile(target) as src:
    assert not src.testzip() and src.namelist() == list(fingerprints)
    assert all(sha(src.read(k)) == v for k, v in fingerprints.items())
assert (target.stat().st_mode & 0o777) == 0o600
summary = dict(n=len(fingerprints), shared=shared, size=target.stat().st_size, sha256=sha(get(target)))
(dest / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
PY
```

</details>

### 同一原身份的代理复用

在图册和快速路径的两批选择清单都封存后，运行[复用复算](../../scripts/portrait_val/dpp/reuse.py)。只用原图清单与独立生成的选择记录，在 V 顺序核对两套图册共有列。第二次需要 `dpp_fixed_album` 完成。两次的 `stage.csv` 应相同。每张从实际集合内等概率独立抽一位时的重复率可由代理概率向量内积直接求期望，无须产生新图。

```bash
dpp_stage run_repeat_probe env CUDA_VISIBLE_DEVICES="" python -m "$pkg.reuse" dpp_reuse_stages --main-only
dpp_stage run_repeat env CUDA_VISIBLE_DEVICES="" python -m "$pkg.reuse" dpp_reuse
cmp "$base/dpp_reuse_stages/stage.csv" "$base/dpp_reuse/stage.csv"
```

`repeat.csv` 是真实代理选择，`stage.csv` 是各阶段条件期望。两表都用身份重采样，排除同图自身配对。表中 `same` 和 `other` 按图对加权，`gap` 为两者之差，`macro_same` 对能组成图对的身份等权。变化相对实际 D+。这些信息只用于封存后的关联风险诊断。

### 追加方案的投影与眼部复查

固定语义五列及 Draw16 使用单独的封存结果。必须等两批正式评分和两批动作测量全部完成。下列操作只对已封存结果作事后汇总。不要在独立计时期间运行。前两条命令各自按当前归档的真实名称输出，其中固定语义的列名未带 Fixed 前缀。最后两条命令统一加上前缀。先对 16 张做冒烟，再覆盖 2,604 张。

```bash
dpp_stage run_fixed_audit env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.review" dpp_fixed_audit dpp_fixed_full dpp_fixed_act_dev dpp_fixed_act_more
dpp_stage run_draw_audit env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.review" dpp_draw_audit dpp_draw_full dpp_draw_act_dev dpp_draw_act_more
dpp_stage run_late_probe env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.surface" dpp_surface_late_probe --followup --smoke
dpp_stage run_late_check env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.surface" dpp_surface_late --followup
```

`dpp_{fixed,draw}_audit/evaluation/{selected,groups}.csv` 为眼部缺口和大侧脸等分组测量。`dpp_surface_late/evaluation/surface.csv` 包括合成前后的变化和相对 D+ 的边界阶差偏离。未重跑生成或改变候选选择。

### 多种比较下的身份区间

在全部 10 个正式评分目录封存后运行。程序只读原始的两批评分，不读取速率汇总后再拼区间。16 个独立可运行方案与 D+ 配对，另两列同代理诊断不进入比较集合。所有计算在 CPU 上完成，落盘的 `bands.csv` 只有方案级统计。

```bash
dpp_stage run_bands env CUDA_VISIBLE_DEVICES="" python -u -m "$pkg.robustness" dpp_joint_bands
```

核对 `$base/dpp_joint_bands/evaluation/complete.json` 的十份来源摘要、2,604 张、105 个身份、48 项比较和 CSV 校验值。固定 TAR、主 ECR 及同图三项的差与原有区间须与同一批配对表一致。

### 核对实验清单

每个原始目录仍是其自身的封存单位。另在训练、评测、导出、设备测试都已退出后，汇总本轮的运行日志与主要文件。现有归档只需要核对命令，在项目根目录执行。

```bash
sha256sum "$base/dpp_release/complete.json"
sha256sum --quiet -c "$base/dpp_release/SHA256SUMS"
```

`runs.csv` 记录缓存、模型和报告的入口文件、长度与 SHA-256，`jobs.csv` 包括已留下退出码的作业，保留重试前失败的尝试。清单只检查所列文件。分片缓存和逐图像素仍由各阶段的专用入口验证。主干评测的 `frozen.json`、`completion.json` 与各次最佳、最终权重均单列。下列生成命令仅用于新归档，在单独终端执行，不占用 GPU。

```bash
python - "$base" "$data" "$ckpt" "$logs" dpp_release <<'PY'
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

reports, cache, models, logs = map(Path, sys.argv[1:5])
dest = reports / sys.argv[5]
assert re.fullmatch(r"dpp_release[a-z0-9_]*", dest.name)
assert dest.resolve() == Path.cwd() / dest
dest.mkdir(exist_ok=False)

def sha(file):
    assert not file.is_absolute() and file.resolve() == Path.cwd() / file
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

entries = {}
with (dest / "jobs.csv").open("x") as f:
    out = csv.writer(f)
    out.writerow(["job", "exit", "log_sha256"])
    for code in sorted(logs.glob("dpp_*.exit")):
        path = code.with_suffix(".log")
        if path.exists() and code.stem != dest.name:
            entries[path] = sha(path)
            entries[code] = sha(code)
            out.writerow([code.stem, int(code.read_text()), entries[path]])

keep = set("plan.json complete.json completion.json config.json check.json history.json frozen.json "
           "selection.json smoke.json best.pt last.pt latency.json saturation.json "
           "bank.npz ridge.npz mesh.pt manifest.json cache.json census.json "
           "pool.json report.json teacher.json profile.json upper.json protocol.json "
           "results.json movement.json SHA256SUMS review.zip complete.zip paired.zip "
           "quick.html index.html questions.html review.md key.json flags.json responses.json".split())
with (dest / "runs.csv").open("x") as f:
    out = csv.writer(f)
    out.writerow(["root", "experiment", "file", "bytes", "sha256"])
    for base in (cache, models, reports):
        for folder in sorted(base.glob("dpp_*")):
            if not folder.is_dir() or folder.name.startswith("dpp_release"):
                continue
            for sub in ("", "evaluation", "evaluation/census", "evaluation/dev",
                        "album", "cache_v2", "feedback_v2"):
                local = folder / sub
                if not local.is_dir():
                    continue
                for file in sorted(local.iterdir()):
                    if file.name in keep or file.suffix == ".csv":
                        entries[file] = sha(file)
                        out.writerow([str(base), folder.name, str(file.relative_to(folder)),
                                      file.stat().st_size, entries[file]])
for item in ("runs.csv", "jobs.csv"):
    entries[dest / item] = sha(dest / item)
with (dest / "SHA256SUMS").open("x") as f:
    for file, signature in sorted(entries.items()):
        f.write(f"{signature}  {file}\n")
info = dict(head=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
            n=len(entries), checksum=sha(dest / "SHA256SUMS"))
(dest / "complete.json").write_text(json.dumps(info, indent=2) + "\n")
print(info)
PY
```
