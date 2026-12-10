# M2-Core-1 v5：best / last 检查点复核

记录日期：2026-12-09。状态：**选模记录、两份检查点完整三档评测及 best 全量重放均核验完成**。没有发现保存或加载错误；last 在匿名档的隐私指标略好，但 AU 与总体 ECR 略差，不能据此认定原 best 被全面误选。

## 选模规则与保存核验

v5 的 `best.pt` 为 epoch 21、5,565 updates，`last.pt` 为 epoch 30、7,950 updates。对全部 30 轮 history 重建加权验证总分，误差均低于 2e-6；历史最小总分位于第 21 轮，与 checkpoint 的 epoch、global_step 和 best loss 一致。best/last 参数、优化器状态、指标、AU 合同和条件合同均通过核验。

保存逻辑见 [训练器](../../../src/facial_recog/trainers/cgan.py)：当三档等权平均的 `validation.total` 严格下降时保存 best，每轮保存 last。没有发现把 last 当作 best、保存轮次错位或误加载同一文件的问题。

| 验证分项 | best：epoch 21 | last：epoch 30 | last−best |
|---|---:|---:|---:|
| 总损失 | 3.118269 | 3.299219 | +0.180950 |
| 对抗项（权重 1） | −0.336542 | −0.043250 | +0.293291 |
| 其余加权项合计 | 3.454810 | 3.342469 | −0.112341 |
| 身份项×8 | 1.443386 | 1.357122 | −0.086263 |
| 轮廓项×12 | 1.394307 | 1.382183 | −0.012124 |
| 重建项×20 | 0.429834 | 0.421694 | −0.008140 |
| 推远项×4 | 0.001362 | 0.001262 | −0.000100 |
| AU 项×8 | 0.185922 | 0.180208 | −0.005714 |

last 的所有非对抗分项都低于 best；去掉对抗项后，30 轮的最低分位于第 30 轮。raw AU 单项最低轮为 28，不能将 last 称为 AU 单项最优。best 获胜来自更低的对抗项：验证使用各轮当时的判别器，它也随训练改变，因而这个总分不是固定评测器下的任务质量分数。

这说明“遵照当前规则正确保存”与“任务指标最佳”是两件事。此次保留训练规则与两份文件，通过额外 Test 诊断检查其效果，不依据 Test 覆盖或重命名 best。

## 配对测试设置

- 评测代码提交 `a98177e`，正式代码/配置提交 `43951bb`。训练实现和训练配置沿用 `c846a60`。
- [配对脚本](../../../scripts/eval/compare_cgan_v4_v5.py) 增加 `--comparison v5-best-last`，显式加载 `best.pt` / `last.pt`；加载前核对审计 SHA-256，加载后核对 epoch，分别保存实际文件名和 hash。
- best SHA-256：`f660f3093ef0853e26467aeab34fb28404df1471c7b73eead1cb6c9c887985bc`；last SHA-256：`9894c42b52d94aa1b7c6af328ecff1c8ed8ba59e97263afeb02ab02f68f2ec28`。
- 相同 Pins Test 2,585 张、相同缓存 256×256 canvas/内脸 mask、同一身份代理和原图 AU，alpha=0/0.5/1，两份模型均重新生成。M1/M3、TTA、FAR 阈值标定沿用前次实验。
- 新增 [best 评测配置](../../../configs/eval/joint_cgan_v5_best_paired.yaml) 与 [last 评测配置](../../../configs/eval/joint_cgan_v5_last_paired.yaml)，所有正式产物使用新目录。
- 本地仅静态编译、配置加载和 diff 检查。远端 Ruff、80 项目标测试及 127 项全量测试通过。batch 96 冒烟中，best 的 288 张图片与前次 best 一致，last 的 288 张图片与正式推理入口一致；六组代理编号完全相同，两个 checkpoint hash 不同。
- 正式 screen `m2_cgan_v5_best_last_eval` 于 2026-12-09 22:56:05 +08:00 启动。

23:01:27 +08:00 两组生成和联合评测完成，共 15,510 张 PNG。六组 manifest 的逐图代理、路径、掩码来源及几何口径一致，均跳过同样的 6 张缺失几何图。best 的全部 **7,755 张图片逐像素等于上次结果**，M1/M3 指标及 AU 预测数组也完全一致。两次评测的原图身份特征、代理向量和原图 AU 数组完全相同；配对文件 SHA-256 为 `94cb99182cb0e1637906896f110ad94ffe80484ea86c2688836c926b55bcb22c`。

身份/表情评测器仍为 scratch best epoch 69/49，原图基准和 Val FAR=1% 阈值 `0.3777791306581295` 完全一致。此次差异可定位于 epoch 21 与 epoch 30 的生成器权重，而不是换了一套代理或输入。

## 同教师 AU 一致性

用固定 FP32 RepVGG、原图缓存几何，对实际 PNG 重新读取后的像素计算原始连续 AU mean L1。数值是同教师一致性，不是独立 AU 标注准确率。

| alpha | best raw AU MAE ↓ | last raw AU MAE ↓ | last 相对变化 | last 误差更低的样本比例 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.032938 | 0.032617 | −0.98% | 52.30% |
| 0.5 | 0.031029 | 0.031521 | +1.58% | 46.11% |
| 1.0 | 0.035408 | 0.036033 | +1.77% | 44.18% |

last 在内部 CelebA-HQ Val 的 AU 单项更低，但在 Pins Test 的两个匿名档略高，不能由训练末期 Val 的分项下降推断 Test 一定更好。

按 105 个身份整组配对 bootstrap（5,000 次、seed 42、图像加权平均），AU MAE 差值 last−best 的 95% 区间三档分别为 `[-0.000475,-0.000172]`、`[0.000294,0.000680]`、`[0.000419,0.000838]`。它们只描述当前样本不确定性，不覆盖训练种子变化；AU 指标仍属于同教师诊断。

## 隐私、独立表情与单调性

下表均为 best → last。匿名档的 Top-1/TAR 越低表示身份泄露越少；alpha=0 是原身份重建端点，不能简单按匿名化目标判断。

| alpha | 身份 Top-1 ↓ | TAR@Val FAR=1% ↓ | 配对身份余弦 ↓ |
|---:|---:|---:|---:|
| 0.0 | 37.21% → 36.91% | 67.93% → 68.05% | 0.5175 → 0.5190 |
| 0.5 | 22.67% → 22.55% | 51.88% → 50.87% | 0.4001 → 0.3998 |
| 1.0 | 5.84% → 5.65% | 20.46% → 19.03% | 0.2058 → 0.2005 |

| alpha | ECR ↑ | 差值 pp | Macro-ECR ↑ | 差值 pp |
|---:|---:|---:|---:|---:|
| 0.0 | 51.57% → 50.44% | −1.12 | 33.64% → 35.88% | +2.24 |
| 0.5 | 48.32% → 48.16% | −0.15 | 32.95% → 34.65% | +1.71 |
| 1.0 | 42.48% → 42.09% | −0.39 | 28.90% → 28.11% | −0.79 |

alpha=0.5/1 的 TAR 分别下降 1.01/1.43 pp，隐私有所改善；总体 ECR 三档均略降，但低中档 Macro-ECR 提高，表情类别间仍有不同方向的变化。三点逐样本完全单调率从 61.16% 降至 60.12%（−1.04 pp），相邻转移违例率从 21.35% 升至 21.86%；聚合 Spearman 均为 −1.0。

## 是否误选与后续边界

- **没有发现保存/加载错误。** 第 21 轮严格符合原 Val total 最小规则，两个实际文件不同，best 全量重放完全复现。不能将 best 解释成所有任务指标均最优，但也没有证据表明 last 全面优于它。
- **last 是另一种权衡。** 匿名档身份泄露略少，同时 AU 和总体 ECR 略差，单调性退步；不因这次 Test 结果覆盖原 `best.pt`，两份文件和历史结果均保留。
- **选模规则确有局限。** 变化中的判别器影响了跨轮 total 排序。后续应在内部 Val 上预先规定固定任务指标和隐私约束，对抗分数单独记录；简单去掉对抗项也不能保证当前 Test 指标最好。
- **前次 v4/v5 的总体结论没有被推翻。** 使用 last 时，alpha=0.5 相比配对 v4 的 Top-1/TAR 仍高 2.79/3.91 pp；alpha=1 虽更隐私，但 ECR/Macro-ECR 仍低 0.93/2.61 pp。换 last 不能让 v5 成为全面升级。
- 仅同一训练种子的两个保存检查点，未扫描所有轮次，未补 FID/再检测率或完整推理延迟；没有据此声称隐私/ECR 的小幅差异具有统计显著性。Pins ECR 仍是模型预测一致性，而非表情真值准确率。

## 远端产物

以下均相对于 `/root/autodl-tmp/facial-recog-homework`，模型、图片及原始报告不下载、不纳入 Git：

```text
outputs/anonymized_cgan_v5_best_last/{best,last}/cgan_alpha{0,0p5,1}/
outputs/reports/joint/m2_core1_cgan_v5_{best,last}_paired.{json,csv,png}
outputs/reports/validation/cgan_v5_best_last/{training_completion,selection_audit,proxy_pairing,pins_au_comparison,checkpoint_comparison}.json
outputs/reports/validation/cgan_v5_best_last/paired_predictions.npz
outputs/reports/validation/cgan_v5_best_last_smoke/verification.json
outputs/smoke/cgan_v5_best_last/
outputs/smoke/cgan_v5_last_cli_parity/
outputs/logs/m2_cgan_v5_best_last_eval.log
```

远端启动脚本 `/root/autodl-tmp/tmp/run_cgan_v5_best_last_eval.sh`；选模分解与最终验收脚本分别为 `/root/autodl-tmp/tmp/audit_v5_selection.py`、`/root/autodl-tmp/tmp/summarize_v5_best_last.py`。本机 `/tmp` 仅保留脚本副本。

所有评测与核验进程已结束，GPU 已释放。训练代码、训练配置、best/last 和原有评测产物均保留。
