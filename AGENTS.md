# 项目工作惯例

本文件适用于整个仓库。实现方向以 `docs/proposals/技术方案_v2.md` 为基线，但已验证的代码、配置和实验结果优先于早期路线描述。

## 本地与远端边界

- 当前主算力别名为 `autodl-face-homework-4080s`，原项目目录为 `/root/autodl-tmp/facial-recog-homework`。按下表选择开发工作树。
- 旧别名 `autodl-face-homework` 必须保留；不要擅自覆盖、删除或改指向。
- 源码、配置、测试和文档在本地与算力远端各保留一份。修改验证后应同步两端，并检查远端 Git 工作树。
- 数据集、几何缓存、checkpoint、匿名图和评测原始产物只保存在算力远端，不同步回本地，也不纳入 Git。
- 不在仓库或日志中保存 SSH 密码、私钥或其他凭据；远端连接使用专用公钥。

## Git Worktree 与源码隔离

本机项目根目录为 `~/facial-/`，各工作树与提交材料并列存放。算力机仍使用 `/root/autodl-tmp/`，连接后核对实际分支。

| 用途 | 本地 | 算力机 | 当前分支 |
|---|---|---|---|
| M2（非 cGAN）开发 | `~/facial-/facial-m2` | `/root/autodl-tmp/facial-m2` | `codex/geoanon` |
| M2-cGAN 开发 | `~/facial-/facial-m2-cGAN` | `/root/autodl-tmp/facial-m2-cGAN` | `codex/m2-cgan-expression-scale` |
| M3 / M3+ 开发 | `~/facial-/facial-m3` | `/root/autodl-tmp/facial-m3` | `codex/m3-plus` |
| 提交版 | `~/facial-/facial-submission` | 仅本地 | `submission/final` |

- 本机 `~/facial-/ANONTOKYO-submit/` 保存提交包和验收记录，`~/facial-/ANONTOKYO-report/` 保存含人脸的私有备课材料。不要把备课目录打入提交包。
- 网站、压缩包与备份分别位于 `~/facial-/site/`、`~/facial-/site.zip`、`~/facial-/facial-recog-site-backups/`。两份 `Group07_*.pptx`、项目计划书和技术方案对比报告在 `~/facial-/` 根目录。
- 本机 `~/facial-/facial-recog-homework` 与算力机 `/root/autodl-tmp/facial-recog-homework` 当前均检出 `main`。算力机原项目继续提供共享输入和历史归档。同步前用 `git -C /root/autodl-tmp/facial-recog-homework rev-parse refs/heads/main` 核对主分支，并确认实际检出的分支。
- 传统匿名化、ControlNet 和后续非 cGAN 的 M2 开发使用 `facial-m2`，cGAN 使用 `facial-m2-cGAN`，M3 / M3+ 使用 `facial-m3`。源码修改、提交、测试、训练和评测均在两端对应的专用工作树内进行。目录名区分大小写。各工作树共享 Git 对象和分支引用，工作目录、暂存区和忽略文件各自独立。
- 开始前用 `git worktree list`、`git status -sb`、`git rev-parse --show-toplevel HEAD` 确认位置和版本。使用 `git -C <工作树>` 明确操作对象。不要为了切分支而改动其他会话的工作树。移动前检查进程和未提交内容，使用 `git worktree move`，之后复核软链接和环境变量。
- 算力端仅按需链接原项目的原始数据、固定划分、几何缓存及冻结权重。软链接可写，按只读输入使用，禁止就地重建、覆盖或清理。用 `readlink -f` 检查目标。新实验使用独立目录，禁止整体链接 `checkpoints/`、`outputs/` 或复用已冻结的实验名。模型下载缓存沿用下节的数据盘环境变量。
- 临时评测树 `tmp/m3_external_evaluators` 和 `tmp/cgan_m3_evaluator` 曾将全部或部分输出链接回原项目。写入前用 `realpath -m` 检查具体目标（包括日志、报告和权重），确认位于本树独立目录。检查输入链接时同时用 `test -e` 验证目标存在。
- 对失效登记先执行 `git worktree prune --dry-run --verbose`。清理前确认路径、分支、进程、未提交和忽略文件。临时目录或分离 HEAD 也可能含有未提交工作。
- 共享 Python 环境的可编辑安装可能仍指向其他工作树。不要在共享环境反复执行 `pip install -e .` 切换项目。算力机的 Miniconda 默认导入原项目。训练、测试和评测前先进入目标工作树根目录，执行 `export PYTHONPATH="$PWD/src:$PWD"`，在同一 shell 中运行 `python -m`。非交互 SSH 会话还需显式设置下文的 PATH 和缓存变量。**每次训练（含冒烟、续训）前，必须在实际启动训练的同一个 shell、同一个 Python 环境中核对真实导入路径。** 使用 `screen` 时把检查放进后台启动脚本，任一项失败立即停止。在其他工作树或使用其他入口时替换目录和模块名。

### M2（非 cGAN）训练前检查

算力机 `facial-m2` 通过相对软链接读取原项目的以下输入，路径与现有配置一致。

- `data/raw/` 下的 CelebA-HQ、Pins、FER2013、FER+，以及 `data/processed/` 下前三者的 `splits.csv` 和 CelebA-HQ、Pins 的 `geometry/`。需要重建时另设本树路径。
- `checkpoints/external/` 下的 SD 1.5、MediaPipe 和 LibreFace，以及 `checkpoints/face_id/`、`checkpoints/fer/` 下冻结的 M1、M3 和 M3+ 评测器 `best.pt`。
- `checkpoints/anonymizer/controlnet_v1/best` 和 `checkpoints/anonymizer/controlnet_organs512/best` 是共享权重，只供初始化或推理。禁止向这两个实验目录写入或续训。新实验显式指定本树独立的 `--checkpoint-dir`，日志、生成图和报告写入本树 `outputs/`。用 `realpath -m` 逐项核对最终路径，尤其是 `best` 子目录。

以下以 `python -m facial_recog.cli.train_controlnet` 为例。先导出下节的缓存变量，把检查放在启动脚本内、训练命令之前，并记入同一日志。更换训练入口时同步调整模块清单，包含实际使用的训练脚本。检查失败立即停止。

```bash
set -e
cd /root/autodl-tmp/facial-m2
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git branch --show-current)" = codex/geoanon
git status -sb
git rev-parse HEAD
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
python - <<'PY'
from importlib import import_module
from pathlib import Path
import sys

root = Path.cwd().resolve(strict=True)
print("python", sys.executable, "cwd", root)
for name in (
    "facial_recog", "facial_recog.core.config", "facial_recog.datasets.anonymizer",
    "facial_recog.preprocessing.face_geometry", "facial_recog.models.anonymizer.controlnet",
    "facial_recog.trainers.controlnet", "facial_recog.cli.train_controlnet",
):
    path = Path(import_module(name).__file__).resolve(strict=True)
    print(name, path)
    base = root if name.startswith("scripts.") else root / "src"
    expected = base.joinpath(*name.split("."))
    if path not in (expected.with_suffix(".py"), expected / "__init__.py"):
        raise SystemExit(f"源码路径不符，停止启动训练: {path}")
PY
```

### M2-cGAN 训练前检查

先导出下节的数据盘缓存变量，在算力机执行下列只读检查。使用 `set -e` 的启动脚本，训练命令放在检查通过之后。每次新开 shell、切换工作树或更换解释器都要重做。在 `screen` 内重新设置目录和 `PYTHONPATH`，让检查、训练使用同一个 `python -m` 环境，并将检查结果写入训练日志。以下命令仅在 `facial-m2-cGAN` 工作树执行。后台启动示例见该树[远端运行手册](docs/implementation/REMOTE_RUNBOOK.md)的“cGAN 表情引导扩容”一节。

```bash
set -e
cd /root/autodl-tmp/facial-m2-cGAN
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
git status -sb
git rev-parse HEAD
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
python -m scripts.train.check_cgan_worktree
```

- 检查会打印解释器、当前目录和模块的真实 `__file__`。包、配置、数据集、模型、训练器和 CLI 必须来自本树的 `src/facial_recog/`，训练脚本必须来自本树的 `scripts/`。路径不符或导入失败立即中止。新入口应加入检查清单。数据检查 `python -m scripts.train.cgan_expression_scale check` 单独执行，不能替代源码检查。
- 算力机上的数据、划分、几何缓存、外部模型、M1/M3 评测权重和 `checkpoints/anonymizer/cgan_alpha_v1/auxiliary_calibration.pt` 通过相对软链接共享。禁止对共享校准文件运行 `--recalibrate`。需要重新校准时显式指定新的本树路径。
- 历史 v6、v8 和七组表情引导模型的 best 位于 `checkpoints/frozen/<模型目录名>/best.pt`，只用作输入。新权重放在 `checkpoints/anonymizer/<新实验名>/`，日志和评测结果写入本树的 `outputs/`。写入前用 `realpath -m` 确认输出路径解析后仍在当前工作树内。保持训练输出、临时冒烟目录、Python 字节码和测试缓存独立。

### M3 / M3+ 训练前检查

以下示例仅在 `facial-m3` 工作树执行。先导出下节缓存变量，检查后使用同一 Python 环境启动训练。

```bash
set -e
cd /root/autodl-tmp/facial-m3
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
git status -sb
git rev-parse HEAD
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
python - <<'PY'
from importlib import import_module
from pathlib import Path
import sys

root = Path.cwd().resolve()
print("python", sys.executable, "cwd", root)
for name in ("facial_recog", "facial_recog.core.config", "scripts.train.m3_plus",
             "facial_recog.trainers.ferplus"):
    path = Path(import_module(name).__file__).resolve(strict=True)
    expected = root / ("scripts" if name.startswith("scripts.") else "src/facial_recog")
    print(name, path)
    if not path.is_relative_to(expected):
        raise SystemExit(f"源码来自其他工作树，停止启动训练: {path}")
PY
```

## 远端存储与运行环境

- 系统盘不可扩容。大文件、模型缓存和临时训练文件必须放到 `/root/autodl-tmp`。
- 远端长期使用以下路径：

  ```bash
  export HF_HOME=/root/autodl-tmp/.cache/huggingface
  export TORCH_HOME=/root/autodl-tmp/.cache/torch
  export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
  export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
  export TMPDIR=/root/autodl-tmp/tmp
  ```

- 不要把大型 smoke checkpoint 或模型副本写到系统 `/tmp`。清理磁盘前先用 `du`、`lsof` 和进程列表确认目标，只删除已解析出的精确目录。
- 网络下载确实受阻时，可在远端显式执行 `source /etc/network_turbo`；不要默认依赖它。

## Git 约定

- 开始修改前检查 `git status`，保留用户已有修改和未跟踪文件。
- `docs/proposals/project_proposal.pdf` 与 `docs/proposals/project_proposal.tex` 已按用户要求在 `main` 提交（`69561ab`）。提案在 `main` 维护。
- 使用显式文件列表暂存，避免 `git add .`。按类别提交代码/测试、配置和文档；可独立修复的问题尽量一项一提交。
- 提交信息统一使用 `类型: 中文描述` 格式：类型前缀保留英文小写（如 `feat`、`fix`、`docs`、`test`、`refactor`、`chore`），英文冒号后空一格，描述使用中文，可保留必要的技术名词；例如 `feat: 添加 AU 空间调制`、`docs: 更新训练评测结果`。
- 提交前运行相应检查。推送前用 `git ls-remote origin` 和算力机的分支引用核对基线，确认能快进。推送后逐分支比对本机、GitHub 和算力机的提交哈希。算力机已检出的分支在对应干净工作树内用 `git merge --ff-only` 同步。
- 远端迁移若丢失 `.git`，可从本地同步 Git 元数据，但不得覆盖数据、checkpoint 或 outputs；恢复后检查 `safe.directory`、HEAD、origin 和工作树状态。

## 实现与配置要求

- 运行时 YAML 必须走严格 schema。新增字段必须真正接入实现和测试；未知字段、无效值及不支持组件应立即报错，不得静默忽略。
- 新实验使用独立的 checkpoint、output 和 report 目录，不覆盖历史产物。旧错误口径的模型和报告只能标记为 legacy，不能冒充修复后的正式结果。
- 正式 M2 图像统一使用几何缓存的 `256×256` canvas、`inner_face_mask` 和显式坐标转换；不得退化为中心椭圆或混用原图坐标。
- 正式生成和评测按 `splits.csv` 选择集合。Pins 联合比较使用具有几何缓存的共同 Test 子集，并固定冻结的 scratch M1/M3 评测器。
- 缩小图像时启用抗混叠；FER 灰度链路保持“灰度化 → 抗混叠缩放 → CLAHE”的顺序。

## 验证顺序

仅修改文档时检查差异、相对链接和涉及的命令。同步工作树规范时，在本机和算力机分别用 `cmp` 将 `facial-m2`、`facial-m2-cGAN`、`facial-m3` 的 `AGENTS.md` 与 `main` 的版本逐一比对。代码和配置变更按下列顺序验证。

1. 本地先做可用的静态检查，如 `compileall`、配置加载和 `git diff --check`。
2. 在算力远端运行 Ruff 和与修改直接相关的目标测试。
3. 目标测试通过后运行完整 pytest；测试数量会随仓库变化，不要硬编码旧数量作为唯一标准。
4. 涉及 GPU 的修改先使用独立 smoke 目录，并用正式 batch size 做至少一步显存冒烟；出现 OOM 时再降低 batch 或使用梯度累积。
5. 每次训练前在实际启动环境核对 Git 工作树、Python 导入路径、配置、数据数目和输出目录。正式训练使用 `screen` 后台运行，日志写到 `outputs/logs/`，并记录训练提交。
6. 训练结束后先核验 history、best/last checkpoint 和关键状态字段，再生成小规模或三档结果；只有报告需要时再补完整稠密扫描和质量评测。

常用远端检查：

```bash
/root/miniconda3/bin/python -m ruff check src tests scripts
/root/miniconda3/bin/python -m pytest -q
```

## 评测和结论

- 训练 loss、内部 Val、Pins 外部隐私指标、ECR、FID 和人脸再检测率是不同口径，不得互相替代。
- 比较实验必须保持数据子集、几何画布、评测 checkpoint 和采样点一致；三点评测与十一点评测的逐样本单调率不能直接混用。
- 没有显著提升时明确记录“修复实验定义但性能基本持平”，不要把正确性修复包装成模型升级。
- 原始 JSON/CSV/PNG 以远端 `outputs/reports/` 为准；文档只保存可追溯的摘要和产物路径。

## 文档结构与命名

- `docs/implementation/` 根目录只保留持续维护的入口文档：
  - `README.md`：分类索引。
  - `STATUS.md`：当前状态、限制和下一步；文件名不附日期。
  - `PROCESS_LOG.md`：按阶段追加的过程记录；文件名不附日期。
  - `REMOTE_RUNBOOK.md`：远端运行环境和命令备忘。
- 专项文档按用途分类：
  - `docs/implementation/results/`：训练、评测和消融结果。
  - `docs/implementation/decisions/`：路线选择、问题分析和修复决策。
  - `docs/implementation/reference/`：依赖资产等参考登记。
  - `docs/implementation/archive/`：不再更新的历史快照。
- 持续更新的文档不得在文件名中加入日期。日期仅保留在冻结的历史快照文件名或正文记录中。
- 新增专项文档时使用稳定、可识别的模块名和用途名，例如 `M2_CORE1_V3_ADA_RESULTS.md`，避免把创建日期当作主要分类。
- 移动或重命名文档后，必须用 `rg` 清理旧路径引用，并验证仓库内全部相对 Markdown 链接可解析。

## 文档更新流程

- 完成一项重要修复或正式实验后，至少检查并按需更新：
  - `docs/implementation/PROCESS_LOG.md`
  - `docs/implementation/STATUS.md`
  - `docs/implementation/README.md`
  - `results/` 中对应的结果文档
  - `decisions/` 中对应的问题或路线文档
- 文档保持简洁但应包含：数据边界、配置/提交、best epoch、关键指标、与旧结果的同口径差异、限制和远端产物路径。
- 在文档和最终汇报中区分“已验证”“正在运行”“尚未补跑”，不要把计划写成已完成。
