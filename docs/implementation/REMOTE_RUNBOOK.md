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

## M3+ v1 独立实验

### 只读核验已有归档

原实验的[提交对应关系](results/M3_PLUS_V1_RESULTS.md#提交溯源)和下列 SHA-256 均指向同一次训练。原始产物保留在原项目根目录。`codex/m3-plus` 的独立工作树位于 `/root/autodl-tmp/facial-m3`，用于 M3 开发。原始数据、划分、几何缓存和冻结权重按需通过软链接共享，按只读输入使用。新实验的 checkpoint、日志和报告独立存放。

以下命令在算力机上读取原归档，用新工作树的 `verify` 在 CPU 核验两份权重、40 轮历史、配置和样本哈希。`-P` 避免优先导入原目录的代码。核验不训练、不预测、不写报告。

<details>
<summary>核对 21 个文件的 SHA-256 和 checkpoint 元数据</summary>

```bash
(
  set -e
  cd /root/autodl-tmp/facial-recog-homework
  sha256sum --check <<'SHA'
a27d952a56ae7c0d984a0bbe0a5f25c715d148356e23158f5f9cc3a34c34d0a6  data/processed/fer2013/splits.csv
9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c  data/raw/ferplus/fer2013new.csv
3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b  data/raw/ferplus/fer2013-kaggle.csv
6fa21f8d88da1d698876a145f70884403d90bbc66bf3198f93d100128a48f1cd  checkpoints/fer/m3_plus_v1/best.pt
56e0c7e93a4f6a93129fcc37944d7f6ab2f5578863772effac68dfa02b82301d  checkpoints/fer/m3_plus_v1/last.pt
106b3cf34a27494f547ad288380683f589164e3e7f5827cf978743dd79a4662a  checkpoints/fer/m3_plus_v1/history.json
f4e8770caecc43644d02353aa42c3625c0af4ad357e53d833f1d5c63d1d56d1d  outputs/logs/m3_plus_v1.log
1634789d352680eb4b0abee67a21d0263becf6d379b55be8f7f515e620989709  outputs/logs/m3_plus_v1_smoke.log
d0719f842940fe18acc69661e35b1e4396689fb2a826536e4693b052719207d6  outputs/logs/m3_plus_v1_eval.log
9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa  outputs/logs/m3_plus_v1.exit
fcaff0a091340747fe3c6e257669b36e5ee14093b4b1da846f95cd6c982b4d89  outputs/reports/fer/m3_plus_v1/audit/alignment.csv
f91255dc12ed43dbe66c244de28898f0c4c44e2130b3880637cf9e11a5309cac  outputs/reports/fer/m3_plus_v1/audit/audit.json
45717e0be55ce2231c730a3d9563de8a33d9d818b93e3416f153ed74df94f0f9  outputs/reports/fer/m3_plus_v1/audit/samples.csv
95a9c75de23e21832f2600e34a87341dd3d6402a051f6882533e103f56f44d75  outputs/reports/fer/m3_plus_v1/by_label.json
0a51657d1df782a3e22cfceb2a6b2d006d6e3d3df3f99de0b8350c81e8fdf1b5  outputs/reports/fer/m3_plus_v1/smoke.json
1de4f27809a524023e7365e9d99e93298157f837d53a224f0442d84974cb9de5  outputs/reports/fer/m3_plus_v1/training.json
24f9023a2fdf7d3d9d11622eae0c6e751a126415c0219d84a2010b23cee5b56f  outputs/reports/fer/m3_plus_v1/test/calibration.csv
252b263c82c8903d4f5b9c19c24176a2a70f1d72e19a3906a817fa35cb65464b  outputs/reports/fer/m3_plus_v1/test/calibration.png
c59c778460fc587ae96a4f9989c8bd4712f93ecf53698400496a66703b9d2b4f  outputs/reports/fer/m3_plus_v1/test/predictions.csv
c410098b922722716babe30279203ee128871ff04310becbf8b11db261046697  outputs/reports/fer/m3_plus_v1/test/summary.json
1f3d9de23e153bcccc9fd5d0321593ea311639976080bd5a9207effedbb3ebdb  outputs/reports/val/m3_external_v2/predictions/fer_test.npz
SHA
  code=/root/autodl-tmp/facial-m3
  cmp configs/fer/m3_plus_v1.yaml "$code/configs/fer/m3_plus_v1.yaml"
  PYTHONPATH="$code/src:$code" CUDA_VISIBLE_DEVICES="" \
    /root/miniconda3/bin/python -B -P -m scripts.train.m3_plus verify
)
```

</details>

### 在全新目录复现实验

下列命令记录原实验流程。请从独立的项目根目录开始，保留已有归档目录供只读核验。当前 `facial-m3` 已链接历史 `m3_plus_v1/best.pt`，不可在此目录原名重跑。复现时新的提交号会写入新产物。

先导出本页开头的数据盘环境变量，安装项目的 `data`、`eval`、`dev` 依赖。在全新实验目录复现时，保留原 FER JPEG、`splits.csv` 及冻结 M3 归档，将[两份指定 CSV](decisions/M3_PLUS_V1_PROTOCOL.md#数据来源与行序)放到 `data/raw/ferplus/`。不要重建划分。审计、训练和评测入口会拒绝覆盖各自的已有产物。

```bash
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
git status -sb
git rev-parse HEAD
python -m scripts.preprocess.audit_ferplus
python -m ruff check src tests scripts
python -m pytest -q tests/test_ferplus.py tests/test_ferplus_eval.py tests/test_config.py
python -m pytest -q
mkdir -p outputs/logs
set -C
python -u -m scripts.train.m3_plus smoke --workers 4 >outputs/logs/m3_plus_v1_smoke.log 2>&1
```

核对 `outputs/reports/fer/m3_plus_v1/audit/audit.json` 已通过，Train / Val / Test 为 25,435 / 2,645 / 6,584，跨集合重复为零。检查 `smoke.json` 和冒烟日志中 batch 128 的有效更新。下一步从 ImageNet 初始化，使用干净工作树并记录提交。固定配置在 [m3_plus_v1.yaml](../../configs/fer/m3_plus_v1.yaml)。

```bash
screen -dmS m3_plus_v1 bash -c '
  set -C
  python -u -m scripts.train.m3_plus train --workers 4 >outputs/logs/m3_plus_v1.log 2>&1
  code=$?
  echo "$code" >outputs/logs/m3_plus_v1.exit
  exit "$code"
'
```

等训练退出后再核对 40 轮记录和两份 checkpoint。已有训练产物可单独运行 `verify`。评测只读使用 `outputs/reports/val/m3_external_v2/predictions/fer_test.npz` 及 `outputs/reports/fer/` 下冻结的 `scratch_r18_cbam_regularized_v2_test.json` 和 `pretrained_r34_imagenet_v1_test.json`。

```bash
test "$(cat outputs/logs/m3_plus_v1.exit)" = 0 &&
  python -m scripts.train.m3_plus verify &&
  python -u -m scripts.eval.m3_plus --workers 4 &&
  python -m scripts.eval.m3_plus_by_label
```

审计、训练核验和逐图评测均在 `outputs/reports/fer/m3_plus_v1/`。最后一步只读取已有的预测，生成按原硬标签分组的 `by_label.json`。正式权重在 `checkpoints/fer/m3_plus_v1/`，冒烟目录另加 `_smoke`。该流程不调用 M2，也不修改联合评测配置。见[独立结果](results/M3_PLUS_V1_RESULTS.md)。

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
