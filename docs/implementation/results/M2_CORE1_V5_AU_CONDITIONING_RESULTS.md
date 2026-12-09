# M2-Core-1 v5：AU 条件实验

记录日期：2026-12-09。状态：**30 轮训练、检查点核验及与 v4 的同代理三点评测完成，best epoch 21**。AU 一致性三档均改善，但中间档隐私变差、强匿名端独立 ECR 略降，不构成全面提升。

本页固定使用原训练规则选出的 epoch 21。后续按用户要求对 epoch 21 best 与 epoch 30 last 的单独复核见 [检查点比较](M2_CORE1_V5_CHECKPOINT_COMPARISON.md)，不改写本页历史结果。

## 版本、数据与配置

- 分支 `codex/m2-au-conditioned-v5`；代码/测试提交 `f29f8a3`，正式训练提交 `c846a60d68e605332e9f740db4e0d30003d13606`。后续文档提交不改变训练实现。
- [训练配置](../../../configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml) SHA-256：`46b3bb0e287371e9dae3068a7f9cd702780fa08755bed6247d5c5e716045400c`。
- 从随机初始化训练，seed 42，batch 96，30 epochs；G/D 使用 BF16，冻结的 LibreFace RepVGG 保持 FP32。教师与身份校准沿用 v4 已核验资产。
- CelebA-HQ Train 几何有效 26,941 张，缺失 59 张；固定 Train 25,441 / Val 1,500。drop_last 后每轮 25,440 张、265 updates。Val 每张图都评估 alpha=0/0.5/1，共 4,500 对。
- 新增独立的 12 维 AU 条件 MLP 与逐解码块调制；RGB 轮廓损失只在 alpha=0 使用；AU loss 权重仍为 8，并作用于所有 alpha。详细边界见 [设计决策](../decisions/M2_CORE1_AU_CONDITIONING.md)。
- 设备为 `autodl-face-homework-4080s` 的 RTX 4080 SUPER（驱动报告 32 GiB）；缓存与临时文件均位于 `/root/autodl-tmp`。

## 已验证

本地仅静态编译、配置加载与 diff 检查；模型和测试均在远端。

| 检查 | 结果 |
|---|---|
| Ruff / 目标测试 / 完整 pytest | 全部通过 / 85 passed / 123 passed |
| 条件通路 | 独立身份/AU 条件均能影响输出并传回梯度；旧架构 state-dict 兼容 |
| 轮廓门控 | alpha=0 有轮廓梯度；alpha=0.5/1 的轮廓项及其梯度为零；AU 仍覆盖全部样本 |
| 代理与验证 | 路径选择不依赖顺序/分批/RNG；每张验证图覆盖所有 alpha，原图 AU 复用 |
| 配置与恢复 | 非法组件/范围/seed 失败；改变条件、轮廓或验证合同拒绝续训 |
| GPU 冒烟 | batch 96，192 张训练图、2 updates；48 张 Val×3 档；预览、best/last、history 有效 |
| 教师与新分支 | 教师参数/buffers 不变，AU 条件为 detached FP32；AU 编码器两步后发生更新 |
| 显存 | peak allocated 7.577 GiB，peak reserved 9.500 GiB，无 OOM |
| 真正生成入口复核 | 同一 smoke checkpoint/48 张内部 Val/三档，144 张生成 PNG 与验证结果逐像素完全一致 |

冒烟 train total 17.4231，Val 均衡 total 9.7977，Val raw AU 0.069877。上述数字仅验证执行、条件链路和口径，不用于判断模型性能。

## 正式训练完成

启动时间 **2026-12-09 21:00:28 +08:00**，screen 会话 `m2_cgan_v5_au_conditioned`。启动前本地、GitHub 和远端均对齐到训练提交，远端工作树干净，数据数量、权重 hash 与独立输出目录通过预检。

history 完整包含 30 轮、7,950 updates；best 为第 21 轮（5,565 updates），last 为第 30 轮。G/D、优化器状态与全部历史指标均有限，best/last 的 AU 合同、条件合同、ADA 版本、样本数和最优值与 history 一致。每轮 Val 均有 1,500×3 对，alpha=0.5/1 的轮廓和重建项始终为零，汇总等于三档均值。纯训练累计 3,406.59 秒（56.78 分钟），验证 225.68 秒，不含预览和保存开销。

| 指标 | best：epoch 21 | last：epoch 30 |
|---|---:|---:|
| Train total | 6.78648 | 6.63800 |
| Val 均衡 total | 3.11827 | 3.29922 |
| Val raw AU L1 | 0.023240 | 0.022526 |
| Val weighted AU | 0.185922 | 0.180208 |
| Val target identity cosine | 0.819577 | 0.830360 |
| ADA probability | 0.000768 | 0.323328 |

best 按预先配置的均衡 total 选择，不按 Test 或 AU 单项选择；last 的 AU 单项更低不改变本次选模。与 v4 的 total 口径不同，不能用数值大小直接判断提升。三档外部评测使用 v4 epoch 26 与 v5 epoch 21。

## 同代理配对评测方法

评测代码/配置提交 `37f5135` / `08c4f17`。新增独立 [配对脚本](../../../scripts/eval/compare_cgan_v4_v5.py)，不修改训练代码、checkpoint 或旧生成产物。每张 Pins Test 原图只计算一次身份特征和代理向量，以 v5 的路径/seed=42 规则选择候选；同一 alpha 的两个模型接收完全相同的 Slerp 条件张量。v4 仅在本次受控评测中覆盖历史随机代理策略，原有模型合同仍严格核验。

新增 [v4](../../../configs/eval/joint_cgan_v4_paired_v4_v5.yaml)、[v5](../../../configs/eval/joint_cgan_v5_paired_v4_v5.yaml) 独立配置。远端 Ruff、18 项条件/AU/联合目标测试、60 项配置测试和 125 项完整测试通过；batch 96 的六组配对冒烟通过，v5 的 96×3=288 张 PNG 与正式推理入口逐像素一致。全部模型运行和测试均在 4080s，本机只执行静态检查。

正式评测于 2026-12-09 22:11:55 +08:00 启动。两版均重生成共同的 2,585 张图×3 档，保存逐图代理编号、原图身份特征和 AU 目标；生成 PNG 重新读回后使用同一 FP32 RepVGG 和原图几何计算 raw AU MAE。联合评测继续固定 scratch M1/M3 与 Val FAR=1% 阈值，不使用旧 v4 随机代理 PNG 作配对对照。

22:17:24 +08:00 全部生成/联合评测完成。共 15,510 张 256×256 PNG，六份 manifest 的逐图代理编号与样本顺序完全一致，每档均跳过相同的 6 张缺失几何图。M1/M3 为 epoch 69/49，原图基准与历史 v4 完全相同（Top-1 85.73%），Val FAR=1% 阈值均为 `0.3777791306581295`。配对文件 SHA-256 为 `94cb99182cb0e1637906896f110ad94ffe80484ea86c2688836c926b55bcb22c`，best checkpoint SHA-256 为 v4 `4f5d094ebccf25e58c73dd61ea1fbd22761e3c8d7a1f466877fd21c28c3c8adf`、v5 `f660f3093ef0853e26467aeab34fb28404df1471c7b73eead1cb6c9c887985bc`。

## 配对 AU 保持

以下是训练教师在原图与实际 PNG 上的原始连续输出 mean L1，不截断、不乘 5；它衡量同教师一致性，并非独立 AU 真值准确率。原图输出范围为约 `[-0.10255, 0.85240]`。

| alpha | 配对 v4 raw AU MAE ↓ | v5 raw AU MAE ↓ | 相对下降 | 误差降低的样本比例 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.040255 | 0.032938 | 18.18% | 68.05% |
| 0.5 | 0.042903 | 0.031029 | 27.67% | 73.27% |
| 1.0 | 0.049391 | 0.035408 | 28.31% | 76.29% |

alpha=0/0.5 的 12 个 AU 平均误差均下降；alpha=1 有 10/12 个下降，AU2、AU5 分别微升约 0.000033、0.000028，不能声称各维全部改善。alpha=1 的 AU4 从 0.11734 降到 0.07205，AU25 从 0.09831 降到 0.05847。

按 105 个身份整组配对 bootstrap（5,000 次、seed 42、图像加权平均），AU MAE 差值 v5−v4 的 95% 区间三档分别为 `[-0.008133,-0.006552]`、`[-0.012787,-0.011022]`、`[-0.014942,-0.013076]`。这些区间描述本次样本的不确定性，不覆盖重新训练的种子变动，也不把教师一致性变成 AU 真值验证。

## 配对隐私与独立表情评测

以下 v4 均为本次相同代理配对重生成的结果，不能与旧 v4 随机代理表格混用。匿名化时 Top-1/TAR 越低表示身份泄露越少；alpha=0 的目标是原身份重建，应单独解释。

| alpha | v4 → v5 Top-1 ↓ | 差值 pp | v4 → v5 TAR@Val FAR=1% ↓ | 差值 pp |
|---:|---:|---:|---:|---:|
| 0.0 | 34.97% → 37.21% | +2.24 | 67.35% → 67.93% | +0.58 |
| 0.5 | 19.77% → 22.67% | +2.90 | 46.96% → 51.88% | +4.91 |
| 1.0 | 6.19% → 5.84% | −0.35 | 21.01% → 20.46% | −0.54 |

| alpha | v4 → v5 ECR ↑ | 差值 pp | v4 → v5 Macro-ECR ↑ | v4 → v5 配对余弦 ↓ |
|---:|---:|---:|---:|---:|
| 0.0 | 48.39% → 51.57% | +3.17 | 31.84% → 33.64% | 0.5035 → 0.5175 |
| 0.5 | 44.68% → 48.32% | +3.64 | 31.82% → 32.95% | 0.3760 → 0.4001 |
| 1.0 | 43.02% → 42.48% | −0.54 | 30.72% → 28.90% | 0.2149 → 0.2058 |

alpha=1 的表情变化并不均匀：按原图 M3 预测分组，happy 保持率从 79.70% 降到 67.54%，fear 从 27.42% 降到 8.06%；angry 从 3.50% 升到 16.50%，neutral 从 19.14% 升到 29.78%。这些是预测一致性，不是 Pins 表情真值准确率。

三点聚合配对余弦 Spearman 两版仍为 −1.0，但逐样本完全单调率从 **65.34% 降至 61.16%（−4.18 pp）**，相邻转移违例率从 19.61% 升至 21.35%。平均曲线单调不代表每张图都可稳定控制。

## 结论与限制

- 独立 AU 条件、轮廓门控与新选模协议这一组合，在三档均降低同教师 AU 误差。尚不能单独归因于 AU 输入，亦不证明身份—表情已经完全解耦。
- alpha=0.5 表情保持上升，但 Top-1/TAR 同时上升，隐私明显付出代价。alpha=1 隐私指标仅小幅改善，ECR 和 Macro-ECR 反而下降；未证明隐私改善具有统计显著性，不应宣称整体 Pareto 改善或直接替代 v4。
- alpha=0 的身份重建有所改善，但 Top-1 37.21% 仍远低于原图 85.73%；原身份端点问题没有解决。三点逐样本单调性也有退步。
- 仅一个训练 seed，未做独立 AU 条件/轮廓门控消融或等隐私水平比较；AU 评价使用同一个训练教师。后续权重与模型选择应使用内部 Val，本次 Test 已用于分析，不能再称为未触碰 Test。
- Clean-FID、再检测率、稠密 alpha 扫描和完整推理延迟本轮未补跑，不能据此判断视觉质量改善。原图轮廓、mask 和外脸仍含身份信息，独立条件分支本身不会保证消除这些信息。

## 远端产物

均相对于 `/root/autodl-tmp/facial-recog-homework`，模型、图片和原始报告不下载本地、不纳入 Git：

```text
outputs/reports/validation/cgan_alpha_v5_au_conditioned/{preflight,gpu_smoke,validation_inference_parity}.json
outputs/reports/validation/cgan_alpha_v5_au_conditioned/{smoke_val_manifest.csv,expected_val_pixels.json}
checkpoints/smoke/cgan_alpha_v5_au_conditioned_batch96/{best.pt,last.pt,history.json}
outputs/smoke/cgan_alpha_v5_au_conditioned_parity/
outputs/logs/m2_cgan_v5_gpu_smoke.log
outputs/logs/m2_cgan_v5_au_conditioned_20261209.log
checkpoints/anonymizer/cgan_alpha_v5_au_conditioned/{best.pt,last.pt,history.json}
outputs/anonymized_cgan_v4_v5_paired/{v4,v5}/cgan_alpha{0,0p5,1}/
outputs/reports/joint/m2_core1_cgan_{v4,v5}_paired_v4_v5.{json,csv,png}
outputs/reports/validation/cgan_v4_v5_paired/{training_completion,proxy_pairing,pins_au_comparison,joint_comparison}.json
outputs/reports/validation/cgan_v4_v5_paired/paired_predictions.npz
outputs/reports/validation/cgan_v4_v5_paired_smoke/{training_completion,proxy_pairing,pins_au_comparison,verification}.json
outputs/smoke/cgan_v4_v5_paired/
outputs/smoke/cgan_v5_paired_cli_parity/
outputs/logs/m2_cgan_v4_v5_paired_eval.log
outputs/reports/quality/m2_core1_quality_v5_au_conditioned.{json,csv}      # 待评测
```

正式启动脚本位于远端 `/root/autodl-tmp/tmp/run_m2_cgan_v5_au_conditioned.sh`，冒烟脚本为 `/root/autodl-tmp/tmp/cgan_v5_gpu_smoke.py`。本机仅保留脚本副本 `/tmp/cgan_v5_gpu_smoke.py`。

配对评测入口已纳入仓库；远端启动和汇总脚本分别为 `/root/autodl-tmp/tmp/run_cgan_v4_v5_paired_eval.sh`、`/root/autodl-tmp/tmp/summarize_cgan_v4_v5_paired.py`，本地 `/tmp` 仅保留脚本副本。训练和评测均已结束，GPU 已释放。原始模型、PNG 和预测数组均未下载。
