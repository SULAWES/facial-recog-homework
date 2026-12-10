# M2-Core-1：内脸跳接门控结果

记录日期：2026-12-10。当前代码、测试与 GPU 冒烟通过，训练、检查点审计与配对评测全部完成。门控降低强匿名端身份泄露，但表情保留明显退步，中间档几乎没有匿名化，不默认替换现有基线。

配置为 [cgan_full_rgb_gated_skips](../../../configs/anonymizer/cgan_full_rgb_gated_skips.yaml)，直接基线为完整 RGB 输入实验，只增加内脸跳接门控。G 4,568,003 / D 2,761,153 参数，Train 25,441 / Val 1,500，batch 96、BF16、seed 42、30 epochs。从头训练；[设计和限制](../decisions/M2_CORE1_GATED_SKIPS.md)。

## 训练前验证

本地编译、严格配置加载、diff 与 116 条相对文档链接检查通过。远端 Ruff、151 项目标测试和完整 218 项测试通过，仅既有 AnyIO 弃用提醒。验证了 alpha=0 前向逐值相同、alpha=1 四层内脸跳接抑制、外区跳接保持、深层原始内脸梯度存在、参数与初始化不变、全部训练/Val/预览入口传入正确 alpha，以及不兼容合同双向拒绝恢复。

GPU 冒烟采用正式 batch 96：192 张训练图 / 2 updates、48×3 对 Val；峰值 allocated/reserved 7.687/9.592 GiB。教师参数/buffers 不变、无梯度；AU 条件为 detached FP32、AU 编码器更新；checkpoint/优化器/scheduler 状态通过，144 张 Val 与原生生成 PNG 逐像素相同。代码提交 `6f05ce0`，配置提交 `86836c3`。

## 正式训练

训练提交 `588db75fe856a2ce499ce3fb9d658f7f279dd92b`，启动前本地、GitHub、算力远端一致，远端工作树干净。2026-12-10 18:47:21 +08:00 启动，screen 为 `m2_cgan_full_rgb_gated_skips`；评测等待 screen 为 `m2_cgan_full_rgb_gated_skips_eval`。配置 SHA-256 `b7e30a1f7fce1a2762cb7d77fa8bf339686170abb78cd98edd6bd2803014bd93`。训练结束后先审计，再完成 batch 96 评测冒烟、四检查点三档生成及联合评测。

首轮审计通过：265 updates / 25,440 张实际训练图 / 1,500×3 对 Val，best/last epoch 1 的 G/D、优化器、scheduler、AU 和门控合同均正确且有限。首轮 Val total 3.758928；alpha=0 重建误差 0.014781，alpha=1 辅助源身份余弦 0.244483。这些只是内部启动验证，不能替代外部结果。

## 完整训练审计

2026-12-10 19:49:36 +08:00 正常结束，退出码 0，共 7,950 updates。纯训练 3,436.84 秒、验证 227.29 秒；每轮实际训练 25,440 张、三档 Val 1,500×3 对，history、有限状态、优化器/scheduler、AU 与门控合同及逐项 loss 重建均通过。实际平均轮廓系数范围 6.246842–6.334768；三档仍为 12/5.25/3。

| 检查点 | epoch | updates | Val total | Val raw AU | SHA-256 |
|---|---:|---:|---:|---:|---|
| best | 15 | 3,975 | 1.482596 | 0.014184 | `b91ca430069669df7e05eb69814d4e740ae76f3415600a97249a02e6055b9c28` |
| last | 30 | 7,950 | 1.588213 | 0.012776 | `6397d0fb7b20a14a7fc8abb92a28edc206e8ee09449a241ab3dc84a975fbf172` |

best/last 的 alpha=0 重建误差为 0.005238/0.004549，alpha=1 辅助源身份余弦为 0.084451/0.083305。alpha=1 内部 AU 误差 0.035978/0.032103，均高于对应完整 RGB 检查点；这些内部指标不能替代冻结 M1/M3 的外部评测。完整 RGB best 为 epoch 21，门控 best 为 epoch 15；last 对 last 才是相同第 30 轮比较。

评测 batch 96 冒烟通过：四检查点×三档×96 张，共 1,152 张；门控 best/last 的 576 张与原生生成入口逐像素一致。峰值 allocated/reserved 为 3.027/5.205 GiB。正式配对生成与联合评测于 20:01:34 +08:00 完成，验收通过。

## 同口径外部结果

共同 Pins Test 2,585 图 / 105 身份，缓存 canvas 256；冻结 scratch M1 epoch 69 / M3 epoch 49，固定 source/proxy/AU 和三档 alpha。共 31,020 张输出均通过 manifest、样本、mask、坐标、checkpoint 和合同核验；完整 RGB 基线 15,510 张逐像素复现，所有隐私/效用指标完全复现。配对 SHA-256 为 `94cb99182cb0e1637906896f110ad94ffe80484ea86c2688836c926b55bcb22c`。本次训练和评测提交均为 `588db75`。

| 检查点 | alpha | AU MAE↓ | ECR↑ | Macro ECR↑ | Top-1 | 配对 TAR |
|---|---:|---:|---:|---:|---:|---:|
| full RGB best | 0 | 0.003550 | 94.27% | 90.34% | 84.80% | 99.81% |
| gated skips best | 0 | 0.001915 | 94.31% | 90.61% | 85.76% | 100.00% |
| full RGB best | 0.5 | 0.005799 | 91.26% | 86.18% | 82.40% | 97.72% |
| gated skips best | 0.5 | 0.005447 | 92.11% | 88.00% | 85.53% | 100.00% |
| full RGB best | 1 | 0.035058 | 54.12% | 43.74% | 14.31% | 41.04% |
| gated skips best | 1 | 0.054748 | 32.57% | 19.49% | 3.06% | 10.56% |
| full RGB last | 1 | 0.035372 | 55.36% | 42.25% | 12.73% | 37.52% |
| gated skips last | 1 | 0.055083 | 35.71% | 20.08% | 3.02% | 10.21% |

alpha=0 是自重建端点；匿名档 Top-1/TAR 越低表示隐私更强。门控 best 的零端点 Top-1 85.76%，接近原图 85.73%，没有原图旁路。强匿名端相对完整 RGB best：TAR -30.48 个百分点，ECR -21.55 个百分点，AU MAE 增加 56.17%；AU 差值身份簇 bootstrap 95% CI 为 [0.018280, 0.021133]，5,000 次重采样、seed 42。last 对 last 仍为同方向取舍：TAR -27.31 个百分点、ECR -19.65 个百分点、AU MAE 增加 55.72%。

相对已精确复现的 v6 best，门控 best 在 alpha=1 的 TAR 为 10.56% vs 21.62%，ECR 为 32.57% vs 48.12%，AU MAE 为 0.054748 vs 0.035518。它是更强隐私、较差表情的工作点，并未证明相同隐私下的效用提升。完整历史锚点见[完整 RGB 结果](M2_CORE1_FULL_RGB_INPUT_RESULTS.md)。

三点评测的逐样本单调率 best 从 67.16% 提高到 98.80%，last 从 65.26% 提高到 98.49%。但门控 alpha=0.5 的 TAR 为 100.00% / 99.88%，Top-1 为 85.53% / 85.26%，几乎保留原身份；alpha=1 才显著改变。高三点单调率不能等价为平滑、有效的连续控制，也不能与十一点口径混用。

## 选模与结论

门控 best 为 epoch 15；last 的非对抗 Val 总损失从 1.857101 降到 1.677963，却因对抗项增加 0.284755 而未成为 best。内部 AU 最低为 epoch 27，非对抗总损失最低为 epoch 30。外部 last 的强匿名 ECR 略高，但 AU 没有改善，故不能只用含移动 D 的总损失宣称 best 是全部任务的最优检查点。

已验证：完整 RGB 解除了输入信息瓶颈，跳接门控在强匿名端抑制了原身份，也带走表情细节。未验证：相同隐私下的效用提升、跨 seed 稳健性、FID/再检测质量和稠密 alpha 控制。保留两组描述性实验与配置，不把门控设为默认升级。本阶段尚未分离结构与 RGB 通路；后续已在独立[结构/RGB 实验](M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md)实现并完成 Test/Val，仍未全面改善性能。现有门控配置和产物不改写，cGAN 迭代已结束。

## 远端产物

全部原始产物保留算力远端 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_full_rgb_gated_skips/
checkpoints/smoke/cgan_full_rgb_gated_skips_batch96/
outputs/logs/m2_cgan_full_rgb_gated_skips{,_eval}.log
outputs/reports/validation/cgan_full_rgb_gated_skips{,_training,_eval_smoke,_paired}/
outputs/anonymized_cgan_full_rgb_gated_skips_paired/{full_rgb_best,full_rgb_last,gated_skips_best,gated_skips_last}/
outputs/reports/joint/m2_core1_cgan_*_skip_comparison.{json,csv,png}
```
