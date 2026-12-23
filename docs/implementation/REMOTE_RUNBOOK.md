# 远端运行备忘

## 环境

- SSH：`ssh -F ~/.ssh/config autodl-face-homework-4080s`；旧 `autodl-face-homework` 别名保留
- 原项目及历史归档位于 `/root/autodl-tmp/facial-recog-homework`。
- M2-cGAN 开发在 `/root/autodl-tmp/facial-m2-cGAN`，详见[工作树约定](../../AGENTS.md#git-worktree-与源码隔离)。
- Python：`/root/miniconda3/bin/python`，当前已验证版本 3.12.3
- 当前 GPU：RTX 4080 SUPER，驱动报告显存 32 GiB
- 数据盘：`/root/autodl-tmp`，当前项目运行产物均放在该盘

以下安装命令只用于首次准备独立环境。已有共享环境保留原可编辑安装，切换工作树时按下文重设 `PYTHONPATH`。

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

## cGAN 表情引导扩容

本地 `~/facial-/facial-m2-cGAN` 与算力机同名工作树使用 `codex/m2-cgan-expression-scale`。在已配置的算力机上，只需导出本页开头的缓存和临时目录变量。主环境需要 `generative`、`eval`、`expression` 三组依赖，以及[已登记的教师文件](reference/EXTERNAL_DEPENDENCIES.yaml)。训练同时加载 LibreFace、CASIA、ViT 和 Glint，生成时无需 Glint。运行前检查工作树、空闲显存与磁盘。每次启动先从本工作树实际导入训练模块。以下两项检查只核对源码和数据，不启动训练。

```bash
set -e
cd /root/autodl-tmp/facial-m2-cGAN
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg
git status -sb
git rev-parse HEAD
python -m scripts.train.check_cgan_worktree
variant=expression_scale
python -m scripts.train.cgan_expression_scale check --variant "$variant"
```

`check_cgan_worktree` 打印解释器并核对当前目录和实际导入的源码文件。`check` 核对训练清单、有效几何、seed 42 划分顺序和代理校准文件。

- 算力机链接原项目的四份原始数据、三份划分、两套几何缓存、MediaPipe、LibreFace、M1/M3 权重及 CASIA 代理校准。用 `find data checkpoints -type l -printf '%p -> %l\n'` 查看链接，用 `readlink -e` 核对实际目标。不要重建共享文件。CASIA 权重复用 `TORCH_HOME`，ViT 与 Glint 沿用 YAML 指定的数据盘路径。
- 历史 v6、v8 和七组扩容模型的推理权重放在 `checkpoints/frozen/<模型目录名>/best.pt`，用 `--checkpoint` 显式指定。原始历史、PNG 和报告仍在原项目，未链接至新工作树。新训练写本树独立目录，禁止覆盖已有模型。仅新训练或正式复现才执行以下启动步骤。
- 完整复现历史配对还依赖 v6、v8 的原始训练记录、历史 PNG 和报告。全流程针对备齐这些输入的独立环境。先复现 `expression_scale` 的 Val，再依次改用 `expression_balance`、`expression_fidelity`、`expression_privacy`、`expression_glint`、`expression_adversarial`、`expression_contour` 和 `expression_deep_discriminator`。后续组的配对区间依赖之前各组的 Val 逐图预测。
- `expression_deep_discriminator` 的训练权重在本树 `checkpoints/anonymizer/cgan_expression_deep_discriminator/`。三档评测从原项目按需复制了 v6/v8 权重与训练记录、v6 验证图和联合报告、冻结外部评测清单与原图及 v6 预测、前七组的配对报告和逐图预测。复制件沿用相对路径，只读校验，未将本树输出目录链接回原项目。

首次训练提交 `5959ac6` 使用数据盘 `tmp/run_expression_scale.sh`，正式 batch 冒烟脚本为 `tmp/expression_scale_smoke.py`。分支内的复训入口 `scripts/train/cgan_expression_scale.py` 适用于保留依赖和历史基线的全新计算目录。它要求工作树干净且本实验的 smoke、checkpoint、生成和报告目录均不存在，先跑两步 batch 96 并检查两份权重，再从头训练 40 轮。日志用独占写入。下例在后台重新检查导入，失败时立即退出。

```bash
mkdir -p outputs/logs
screen -dmS "m2_cgan_${variant}" bash -c '
  set -eC
  cd /root/autodl-tmp/facial-m2-cGAN
  test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
  export PATH="/root/miniconda3/bin:$PATH" PYTHONPATH="$PWD/src:$PWD"
  exec >"outputs/logs/m2_cgan_${1}.log" 2>&1
  git status -sb
  git rev-parse --show-toplevel HEAD
  python -m scripts.train.check_cgan_worktree
  exec python -u -m scripts.train.cgan_expression_scale train --variant "$1"
' _ "$variant"
```

检查 `outputs/reports/validation/cgan_${variant}_training/process_exit.json` 为成功退出。先在独立目录完成 Val 冒烟，复核训练历史、最佳与末轮 checkpoint，再逐像素比较原生和配对推理。正式评测保留 v6、v8 权重、历史图像及报告，用于验证重放。单独复评五套表情模型的子进程使用隔离版 timm，其余命令用项目环境。

```bash
set -e
python -u -m scripts.eval.cgan_expression_scale smoke --split val --variant "$variant"
split=val
python -u -m scripts.eval.compare_cgan_v4_v5 --comparison "${variant//_/-}" --split "$split"
python -u -m scripts.eval.cgan_expression_scale joint --split "$split" --variant "$variant"
python -u -m scripts.eval.cgan_expression_scale summary --split "$split" --variant "$variant"
assets=/root/autodl-tmp/m3_external_assets
PYTHONPATH="$PWD/src:$PWD:$assets/vendor_v2:$assets/timm0916" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -u -m scripts.eval.external.cgan_expression_scale --split "$split" --variant "$variant"
python -m scripts.eval.external.cgan_expression_scale --split "$split" --variant "$variant" --diagnostics-only
python -u -m scripts.eval.cgan_expression_scale quality --split "$split" --variant "$variant"
python -u -m scripts.eval.cgan_expression_scale latency --split val --variant "$variant"
```

### 可选的 Test 与十一档曲线

本次表情引导扩容的结果仅覆盖三档 Pins Val。以下 Test、十一档 Val 和 Buffalo S 复核均未执行。

验收 Val 并固定候选后，仅对该候选将 `split=val` 改为 `split=test`，执行至 `quality`。Test 无需重复 smoke 和计时。每一步只运行一次。验证结果保存在 `outputs/reports/validation/cgan_${variant}_paired_val/`，Test 目录去掉末尾 `_val`。同名匿名图目录使用 `outputs/anonymized_` 前缀。报告中 `comparison.json` 为配对差及区间，`external/comparison.json` 为跨表情评测器复核，`external/strong_diagnostics.json` 仅用已归档的预测核对强档交集和各身份差异，`quality/results.json` 包含 Clean-FID 与单独再检测结果。生成 manifest 的计时只涵盖 G 和融合，主计时取 `latency/`。

固定最终模型后，以下命令只在 Val 补充 11 档曲线，另开 `cgan_${variant}_curve_val` 目录。三档选模合同保持不变。脚本先以 256 张原生生成核对扩展档位，完整评测时再核对 0、0.5、1 三档的 PNG 和逐图预测。报告单列十一点评测的单调率和满足 v6 双重身份上限的最小正 alpha。

```bash
set -e
python -u -m scripts.eval.cgan_expression_scale smoke --split val --variant "$variant" --val-curve
python -u -m scripts.eval.compare_cgan_v4_v5 --comparison "${variant//_/-}" --split val --val-curve
for action in joint summary quality; do
  python -u -m scripts.eval.cgan_expression_scale "$action" --split val --variant "$variant" --val-curve
done
```

### 冻结后的独立身份复核

只在最终候选完成三档 Test 和五模型复核后，使用已登记的 Buffalo S 权重做额外的身份评测。该编码器未用于本支 cGAN 的训练、代理分配、选模或阈值调优。读取已落盘的 Test 原图与成品，按外部表情评测存档逐文件校验哈希，和主评测共用画布与原图五点变换。按每个身份平均 Pins Train 的单位向量并归一化作为闭集底库。只在 Val 原图上按与 M1 相同的规则标定 FAR 1% 阈值。两套识别器任一通过的比例单列，该并集没有 1% 的标称 FAR。

算力机使用独立环境已有的 CPU 版 ONNX Runtime 1.20.1。把主环境包目录放在前面，保持主环境的 NumPy 和图像处理版本。执行后，原始分数与汇总将保存在 Test 报告的 `external/buffalo_s.{npz,json}`。不保存新识别器的原始特征向量。

```bash
ort=/root/autodl-tmp/geoanon/diagnostic_assets/crop_env/lib/python3.12/site-packages
PYTHONPATH="$PWD/src:$PWD:/root/miniconda3/lib/python3.12/site-packages:$ort" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python -u -m scripts.eval.external.cgan_identity_transfer --variant "$variant"
```

### cGAN 视觉伪影诊断

先看[结果与口径](results/M2_CGAN_VISUAL_ARTIFACTS.md)。下载[单文件 HTML](results/M2_CGAN_VISUAL_ARTIFACTS.html)后在浏览器打开，六张固定样本的全部展示图和随机组汇总无需 SSH。查看全部 134 张的原始阶段输出和分区明细时，使用算力机的 M2 工作树。

```bash
cd /root/autodl-tmp/facial-m2-cGAN/outputs/reports/diagnostics/cgan_artifacts_6fc3c56_seed42
cat verification.json
sha256sum files.csv
```

将清单哈希与 `verification.json` 中的 `inventory_sha256` 比对。此目录为冻结归档，直接读取已有文件。

- `index.html` 为完整图册入口，配合相邻的 `inputs/`、`stages/`、`plates/` 和 `profiles/`。例如 `stages/F01/balance/a1/rgb.npz` 内含原始生成、未截断的调色值、截断值、正式融合及无调色融合。
- `selection.json`、`samples.csv`、`capture.json` 和 `color_and_parity.csv` 记录样本与代理、配置和权重哈希、重放精度及原归档核对。统计表在 `metrics/`，取点坐标与亮度在 `profiles/scanlines.csv`。
- 已配置诊断查看器的本地工作树可运行 `python3 ~/facial-/facial-m2-cGAN/outputs/reports/diagnostics/cgan_artifacts_6fc3c56_seed42/code/view.py`，打开打印的本机网址，按 Ctrl+C 关闭。该脚本位于两端的独立归档，普通 Git 检出不含此脚本。

## 常用命令

M2-cGAN 工作树已使用共享划分和几何缓存，跳过下方的数据初始化命令。下列训练命令保留用于历史复现。已有正式目录不得覆盖，重新训练时需改为独立目录。日常查看模型与结果请用[模型索引](reference/MODEL_AND_EVALUATION_INDEX.md)，复现历史主对照时使用后文[当前 v6 入口](#当前-v6-冻结权重复现)。CLI 的历史默认 v3 不作为主结果推荐。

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

当前主结果使用 `cgan_alpha_v6_contour_decay/best.pt`（epoch 21），对应配置必须显式指定。请先在 M2-cGAN 工作树按[表情引导扩容](#cgan-表情引导扩容)设置环境并通过导入检查。辅助身份校准仍来自配置中的 `cgan_alpha_v1/auxiliary_calibration.pt`，AU 教师和 M1/M3 权重保持冻结。以下示例在同一仓库根目录运行，在新目录完成三档 Test 生成及联合评测；已存在的目录会使子 shell 停止。

```bash
(
  set -e
  test ! -e outputs/reproductions/cgan_v6_best_test
  python -m facial_recog.cli.generate_cgan \
    --config configs/anonymizer/cgan_alpha_v6_contour_decay.yaml \
    --checkpoint checkpoints/frozen/cgan_alpha_v6_contour_decay/best.pt \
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

  python -m facial_recog.cli.eval_joint --config outputs/reproductions/cgan_v6_best_test/reports/joint.yaml
)
```

此流程只复现 v6 best 的三点 Test，不产生新的质量或训练证据。完整四检查点 Test 用 `compare_cgan_structure_rgb.py`；Val 用下一节的独立配置。换 split 时同时修改生成、联合配置、质量配置及参考缓存，不能仅改目录名。

## cGAN Val 补齐

本节仅复现冻结的 v6 与结构/RGB 模型 best/last，表情引导扩容见[单独入口](#cgan-表情引导扩容)。先运行独立 GPU 冒烟，再冻结资产和启动正式生成：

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

同步时先核对本地与远端工作树，只同步源码、配置、测试、文档和必要的 Git 元数据；禁止覆盖 `data/`、`checkpoints/`、`outputs/`。两份 `docs/proposals/project_proposal.{pdf,tex}` 已在 `main` 的 `69561ab` 提交，随主分支同步。主分支验收包含代码与已验证分支的差异检查、严格配置、Markdown 链接及文档命令检查；代码未变化时沿用已完成的 282 项测试和 GPU 验收记录。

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
