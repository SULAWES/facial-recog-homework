# M2-Core-1 v3 ADA 统计修复后结果（2026-12-09）

本次实验只修正 ADA 统计定义及其窗口累计方式，不改生成器、判别器、数据划分、损失权重或优化器。目标是恢复 `r_t=E[sign(D_train)]` 的正确语义，而不是预期模型性能显著提升。

## 训练

- 数据：CelebA-HQ 几何有效 Train，25,441 张训练、1,500 张内部验证。
- 配置：`configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml`，batch 96，30 epochs。
- best epoch 26：Val total `6.8521`，目标身份余弦 `0.8376`，ADA 概率 `0.3702`。
- epoch 30：Val total `6.9581`，目标身份余弦 `0.8390`，ADA 概率 `0.5737`。

旧 v2 的 best Val 为 `6.8442`，最终 ADA 概率为 `0.9984`。修复后验证损失基本持平，但增强概率不再被错误统计快速推到上限，说明修复改变了控制器语义，而没有带来明显的训练目标收益。

远端 Ruff 通过；ADA 相关测试 `45 passed`，全量测试 `83 passed`。RTX 4080 SUPER 32G 上正式 batch 96 冒烟无 OOM。

## Pins Test 三点评测

使用 best checkpoint 在 2,585 张共同 Test 子集生成 `alpha=0/0.5/1` 三档，共 7,755 张 256×256 PNG，并使用冻结的 scratch M1/M3 评测器。以下结果与旧 v2 base 三点评测同口径。

| alpha | v3 Top-1 ↓ | v2 Top-1 ↓ | 差值 pp | v3 配对余弦 ↓ | v3 ECR ↑ | v2 ECR ↑ | 差值 pp |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 32.88% | 32.50% | +0.39 | 0.4966 | 47.93% | 48.63% | -0.70 |
| 0.5 | 16.71% | 16.87% | -0.15 | 0.3487 | 42.51% | 43.60% | -1.08 |
| 1.0 | 4.10% | 4.37% | -0.27 | 0.1797 | 41.04% | 41.43% | -0.39 |

三点聚合配对余弦 Spearman 仍为 `-1.0`。逐样本完全单调率从 v2 的 `64.64%` 小幅升到 `65.84%`，相邻转移违例率从 `19.56%` 降到 `18.94%`。

## 结论

- 修复后隐私指标仅有小幅改善，ECR 略降，没有显著性能提升，符合预期。
- 主要收益是 ADA 轨迹和目标 `0.6` 重新具有正确、可解释的统计含义；不能把它包装成模型能力升级。
- `alpha=0` 的身份恢复仍远低于原图，端点语义问题没有解决。
- 旧 cap/slow/off 排序仍然无效；只有在需要重新研究 ADA 上限或速度时，才应按新统计定义重跑消融。
- 当前三点结果足以完成修复验收；11 点稠密扫描、Clean-FID 和再检测率可在最终报告需要时补跑。

远端产物：

```text
checkpoints/anonymizer/cgan_alpha_v3_ada_statfix/{best.pt,last.pt,history.json}
outputs/anonymized_cgan_alpha_v3_ada_statfix/cgan_alpha{0,0p5,1}/
outputs/reports/joint/m2_core1_cgan_alpha_v3_ada_statfix_3point.{json,csv,png}
```
