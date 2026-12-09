# M2-Core-1 v4：AU 保持实验

记录日期：2026-12-09。当前状态：**30 轮训练、三档联合评测及 AU 一致性诊断已完成，best epoch 26**。AU 误差下降，独立 M3 的总体 ECR 小幅上升，同时相同 alpha 下身份泄露增加；不能认定整体优于 v3。

本页保留 v3/v4 历史随机代理实验。后续与 v5 的比较重新生成了相同代理配对的 v4 图片，结果见 [v5 配对验收](M2_CORE1_V5_AU_CONDITIONING_RESULTS.md)；两套代理策略下的数字不能混作同一对照。

## 配置、数据与版本

- 代码提交：`9a01e98`；正式训练提交（含配置）：`8ab43f4ad63156a3b77da6d436fbbf2509fc2035`；分支 `codex/m2-au-preservation`。随后文档提交不改变此次训练代码。
- [训练配置](../../../configs/anonymizer/cgan_alpha_v4_au.yaml) SHA-256：`78559b0461d7114605d20f916afe59bc8915869e29051cd57645ca53a4541056`。
- 保留 v3 的五项损失、正确 ADA 统计、seed 42、batch 96、30 epochs、G/D BF16；新增冻结 FP32 RepVGG 教师，原始连续 AU 的 mean L1 权重为 8。详见 [设计决策](../decisions/M2_CORE1_AU_PRESERVATION.md)。从头训练，不续训 v3。
- CelebA-HQ Train 共 26,941 张几何有效图，59 张缺失几何按既有规则跳过；固定内部划分为 Train 25,441 / Val 1,500，drop_last 后每轮训练 25,440 张（265 steps）。官方 Test 未用于训练或选权重。
- 启动前扫描全部 26,941 份几何与对应图片：画布均为 256×256、AU 四边形均有效；沿用 v1 身份代理校准，q50=0.1157、q95=0.3510。
- 设备：`autodl-face-homework-4080s`，RTX 4080 SUPER（驱动报告 32 GiB），Python 3.12.3、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130、timm 1.0.9。

## 已验证

本机仅执行静态编译、配置加载和 diff 检查；模型、梯度、单元测试与 GPU 验证全部在远端。

| 检查 | 结果 |
|---|---|
| Ruff / 目标测试 / 完整 pytest | 全部通过 / 66 passed / 104 passed |
| 权重加载 | SHA-256 一致，362 个 state-dict 项严格匹配，参数 9,688,948 |
| 梯度与冻结 | 原图目标无梯度；生成分支有有限非零梯度；教师参数无梯度，参数与 BN buffers 不变 |
| 翻转与尺度 | 图像和四边形同步翻转；保留负的原始 AU 输出；BF16 外层下教师仍输出 FP32 |
| 旧行为和续训 | 原五项损失保留；旧配置可用；AU 合同改变或开关不一致时拒绝续训 |
| 正式 batch 冒烟 | batch 96，1 个训练 step + 24 张 Val，预览、best/last、history 与 AU 元数据均有效 |
| 冒烟显存 | peak allocated 7.645 GiB，peak reserved 10.354 GiB，无 OOM |

冒烟 Train raw AU 为 0.070513、加权为 0.564104；Val raw AU 为 0.052712、加权为 0.421697。它们只证明端到端执行和数值有效，不是模型效果。

首轮权重依据 16 张训练样本的初始化梯度诊断：alpha=0/1 时加权 AU 梯度范数约为加权轮廓项的 24%，为原总损失的 9%–10%。尚未进行权重消融，不能称为最优值。

## 正式训练完成

启动时间为 **2026-12-09 19:10:40 +08:00**。原 screen 会话 `m2_cgan_v4_au` 已正常结束。history 完整包含 30 轮，共 7,950 updates；best 为第 26 轮（6,890 updates）。G/D 参数与全部训练/验证指标均有限，best/last 的 AU 合同、ADA 版本、数据数量及历史最优值一致。纯训练累计 3,499.35 秒（58.32 分钟），验证累计 136.15 秒，不含预览与保存开销。

| 指标 | best：epoch 26 | last：epoch 30 |
|---|---:|---:|
| Train total | 7.07310 | 7.03984 |
| Val total | 7.17378 | 7.23936 |
| Val raw AU L1 | 0.028961 | 0.028994 |
| Val weighted AU | 0.231691 | 0.231948 |
| Val target identity cosine | 0.838249 | 0.839319 |
| ADA probability | 0.244992 | 0.448512 |

v4 total loss 新增 AU 项，不能直接用其数值与 v3 total 判断优劣。第 30 轮未覆盖 best。正式三档使用第 26 轮 best，并继续固定原有身份校准。

## Pins Test 三档验收

使用 best 生成 alpha=0/0.5/1 三档，共 7,755 张。逐图核验均为 256×256 PNG，均采用缓存内脸掩码；每档 2,585 张，与 [v3](M2_CORE1_V3_ADA_RESULTS.md) 的样本集合完全一致，同样跳过 6 张缺失几何图。[联合评测](../../../configs/eval/joint_cgan_alpha_v4_au.yaml) 在 20:28:47 +08:00 完成，运行代码为 `933242b`（相对训练提交仅增加文档）。

M1/M3 分别固定为 scratch best epoch 69/49；同一 geometry canvas、TTA、batch 和 Val FAR=1% 阈值 `0.3777791306581295`。核验确认原图评测结果及 FAR 标定与 v3 完全一致，原图 Top-1 为 85.73%。

| alpha | v3 Top-1 ↓ | v4 Top-1 ↓ | 差值 pp | v3 ECR ↑ | v4 ECR ↑ | 差值 pp |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 32.88% | 34.97% | +2.09 | 47.93% | 48.39% | +0.46 |
| 0.5 | 16.71% | 19.69% | +2.98 | 42.51% | 44.87% | +2.36 |
| 1.0 | 4.10% | 5.34% | +1.24 | 41.04% | 42.75% | +1.70 |

| alpha | v3 → v4 配对余弦 ↓ | v3 → v4 TAR@Val FAR=1% ↓ | v3 → v4 Macro-ECR ↑ |
|---:|---:|---:|---:|
| 0.0 | 0.4966 → 0.5035 | 65.88% → 67.35% | 34.56% → 31.84% |
| 0.5 | 0.3487 → 0.3763 | 43.33% → 46.92% | 31.39% → 31.43% |
| 1.0 | 0.1797 → 0.2102 | 15.71% → 21.39% | 30.59% → 30.87% |

三点聚合配对余弦 Spearman 仍为 -1.0；逐样本完全单调率从 65.84% 升到 66.73%（+0.89 pp），相邻转移违例率从 18.94% 降到 18.49%。只适用于这三个采样点。

总体 ECR 的收益并不均匀：alpha=1 时，按原图 M3 预测类别分组的 happy 保持率从 69.82% 升至 77.42%，fear 从 20.97% 降至 14.52%，sad 从 46.75% 降至 39.22%。Macro-ECR 仅增加 0.28 pp，不能解释成所有表情都改善；这些类别来自模型预测，并非 Pins 表情真值。

## 同一 AU 教师的一致性诊断

在上述相同 Pins 图片上，使用训练时冻结的 FP32 RepVGG、原图几何和相同可微预处理，对原图及 v3/v4 的已保存 PNG 分别计算原始 12 AU 输出。以下为对原图输出的 mean L1，不做截断或物理强度换算。它衡量训练教师的一致性，不是独立 AU 标注准确率，也不替代 M3 的 ECR。

| alpha | v3 raw AU MAE ↓ | v4 raw AU MAE ↓ | 相对下降 | 误差降低的样本比例 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.041697 | 0.040255 | 3.46% | 53.93% |
| 0.5 | 0.052181 | 0.043152 | 17.30% | 66.19% |
| 1.0 | 0.069143 | 0.049809 | 27.96% | 77.14% |

alpha=1 的 12 个 AU 平均误差均下降；例如 AU1 从 0.14003 降到 0.07734，AU26 从 0.09778 降到 0.04914。alpha=0 并非各 AU 均改善。原图教师输出范围约 `[-0.10254, 0.85239]`，再次确认必须保留原始连续输出而非假定其严格位于 `[0,1]`。

## 结论与限制

- AU 保持损失在当前三点实验中达到降低教师输出差异的目的，尤其在高 alpha 下；独立 M3 的总体 ECR 也有小幅改善。
- 同 alpha 下隐私指标变差，alpha=1 的配对 TAR 上升 5.69 pp，Macro-ECR 收益很小。当前是隐私—效用权衡变化，尚不能宣称 Pareto 改善或以 v4 全面替代 v3。
- alpha=0 Top-1 从 32.88% 升至 34.97%，但仍远低于原图 85.73%，未解决原身份重建端点问题。
- 本实验只有 seed 42、lambda=8，未做多种子、权重消融或等隐私水平对比；后续调参应使用验证集，不能把本次 Test 反馈用于选择模型后继续称其为未触碰 Test。
- [质量配置](../../../configs/eval/quality_cgan_alpha_v4_au.yaml) 已备好，Clean-FID、再检测率、11 点扫描和可视质量尚未验收；可微边界裁剪近似的影响也未做全量消融。ControlNet 未接入 AU。

## 远端产物

以下均相对于 `/root/autodl-tmp/facial-recog-homework`，不下载到本机，不纳入 Git：

```text
checkpoints/external/libreface/repvgg_disfa_all.pt
outputs/reports/validation/cgan_alpha_v4_au/{preflight,gradient_probe,gpu_smoke}.json
outputs/reports/validation/cgan_alpha_v4_au/{training_completion,generation_verification,joint_comparison,pins_au_comparison}.json
outputs/reports/validation/cgan_alpha_v4_au/pins_au_predictions.npz
checkpoints/smoke/cgan_alpha_v4_au_batch96/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v4_au_20261209.log
outputs/logs/m2_cgan_v4_au_acceptance_20261209.log
outputs/logs/m2_cgan_v4_au_diagnostic_20261209.log
checkpoints/anonymizer/cgan_alpha_v4_au/{best.pt,last.pt,history.json}
outputs/anonymized_cgan_alpha_v4_au/cgan_alpha{0,0p5,1}/
outputs/reports/joint/m2_core1_cgan_alpha_v4_au.{json,csv,png}
outputs/reports/quality/m2_core1_quality_v4_au.{json,csv}      # 待评测
```

训练和评测进程均已正常退出，GPU 已释放。启动/验收脚本位于远端 `/root/autodl-tmp/tmp/run_m2_cgan_v4_au{,_acceptance,_diagnostic}.sh`，明确设置数据盘缓存和 TMPDIR。AU 诊断脚本为远端 `/root/autodl-tmp/tmp/compare_cgan_v4_au.py`，本地仅保留脚本副本 `/tmp/compare_cgan_v4_au.py`；模型、预测数组及原始报告未下载。
