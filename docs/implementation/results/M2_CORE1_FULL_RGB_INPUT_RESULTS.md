# M2-Core-1：完整 RGB 输入结果

记录日期：2026-12-10。当前状态：30 轮训练、检查点审计、四检查点三档配对评测全部完成。完整输入恢复了自重建，但显著增加匿名档身份泄露，不能直接替换 v6。

## 配置与数据边界

- 分支 `codex/m2-full-rgb-input`；[配置](../../../configs/anonymizer/cgan_full_rgb_input.yaml) 以 v6 为基线，只增加 `model.rgb_input: full_rgb` 并修改实验名/独立路径。
- G 4,568,003 / D 2,761,153 参数；CelebA-HQ Train 25,441、内部 Val 1,500；batch 96、BF16、30 epochs、seed 42，从头训练。
- 三档 alpha=0/0.5/1；冻结 AU 教师、身份代理和全部损失沿用 v6。实验设计与兼容边界见 [决策](../decisions/M2_CORE1_FULL_RGB_INPUT.md)。

## 验证与运行

本地静态编译、严格配置加载、全部相对 Markdown 链接和 diff 检查已通过。远端 Ruff、132 项直接相关测试及完整 197 项测试通过（仅既有 AnyIO 弃用提醒）。batch 96 GPU 冒烟通过：192 张训练图、2 updates、48×3 对 Val；峰值 allocated/reserved 为 7.682/9.119 GiB。教师参数与 buffers 不变、AU 条件 detached FP32、AU 编码器更新，输入 hook 确认内脸 RGB 非零，G/D/优化器与 schema version 4 输入合同正确。144 张 Val/原生生成 PNG 逐像素一致。正式训练使用 screen `m2_cgan_full_rgb_input`，于 18:25:49 +08:00 正常完成，退出码 0；best epoch 21 / last epoch 30。训练提交 `178c6442fa97ba3133b55a0f16ccb35664a9f64f`；启动前三端一致、远端工作树干净。启动时间为 2026-12-10 17:22:35 +08:00。完成后审计及四检查点三档配对评测通过。

首轮 265 updates 与 25,440 张实际训练图已核验，Val 为 1,500×3 对；best/last 都为 epoch 1，有限状态、优化器 step、scheduler、输入/AU 合同与轮廓系数正确。首轮 Val total 4.646653，alpha=0 重建误差 0.021015、辅助身份余弦 0.925515，alpha=1 源身份余弦 0.633597。它们只是内部启动记录，不能替代外部评测。

## 完整训练与检查点审计

训练共 7,950 updates；纯训练 3,491.15 秒，验证 225.21 秒。history、每轮 25,440 张实际训练图及 1,500×3 对 Val、G/D/优化器有限状态、Adam step/scheduler、AU 与输入合同均通过。实际平均轮廓系数范围为 6.244295–6.360978，三档系数仍为 12/5.25/3，匿名档重建为零，总损失逐项重建正确。

| 检查点 | epoch | updates | Val total | Val raw AU | SHA-256 |
|---|---:|---:|---:|---:|---|
| best | 21 | 5,565 | 1.508507 | 0.010217 | `3facd8ee7ba628d12a3604a4851875b833693e5c5f5ff7160ea45360e6a694e9` |
| last | 30 | 7,950 | 1.719577 | 0.010177 | `fad486c89b6647302f7a99582a9c92c36e033b28f50a726e97eac073be0d46c5` |

配置 SHA-256 为 `41de1d76b75f0b126b1ec7cdaaaa5a799fc2c436b237013137c9d6477144f947`。训练及本次评测代码提交为 `178c644`。v6 best/last 也为 epoch 21/30，可分别进行同轮次比较。

评测 batch 96 冒烟生成四检查点×三档×96 张，共 1,152 张；完整 RGB best/last 的 576 张与原生生成入口逐像素一致。峰值 allocated/reserved 为 3.097/5.205 GiB。正式配对生成与联合评测已完成。

## 同口径外部结果

共同 Pins Test 2,585 图 / 105 身份；缓存 canvas 256、固定路径代理、冻结 scratch M1 epoch 69 / M3 epoch 49。四检查点共 31,020 张输出核验通过；v6 的 15,510 张输出逐像素复现，联合指标完全复现，source/proxy/AU 数组完全相同。

| 检查点 | alpha | AU MAE↓ | ECR↑ | Macro ECR↑ | Top-1 | 配对 TAR |
|---|---:|---:|---:|---:|---:|---:|
| v6 best | 0 | 0.028994 | 57.45% | 36.45% | 41.90% | 74.47% |
| full RGB best | 0 | 0.003550 | 94.27% | 90.34% | 84.80% | 99.81% |
| v6 best | 0.5 | 0.029377 | 52.50% | 33.92% | 22.75% | 53.31% |
| full RGB best | 0.5 | 0.005799 | 91.26% | 86.18% | 82.40% | 97.72% |
| v6 best | 1 | 0.035518 | 48.12% | 30.24% | 5.45% | 21.62% |
| full RGB best | 1 | 0.035058 | 54.12% | 43.74% | 14.31% | 41.04% |
| v6 last | 1 | 0.035879 | 48.24% | 30.88% | 5.96% | 20.97% |
| full RGB last | 1 | 0.035372 | 55.36% | 42.25% | 12.73% | 37.52% |

alpha=0 目标为自重建，Top-1 恢复到接近原图的 85.73%；匿名档 Top-1/TAR 越低才表示隐私更强。best 在 alpha=1 的 ECR 增加 6.00 个百分点，同时 TAR 增加 19.42 个百分点；last 也有相同取舍。alpha=1 AU 差值的身份簇 bootstrap 95% CI 为 [-0.001365, 0.000469]，未证明 AU 改善；此 CI 不代表跨训练 seed 的不确定性。三点逐样本单调率 best 从 68.16% 变为 67.16%，未改善控制性。

结论：原始内脸缺失确实是重建瓶颈；恢复 RGB 后出现明显身份复制，尤其 alpha=0.5 几乎没有匿名化。后续已独立检验随 alpha 衰减的内脸跳接，保留完整 RGB 深层编码；其强匿名隐私改善但表情明显退步，见[门控结果](M2_CORE1_GATED_SKIPS_RESULTS.md)。当前仅单 seed、三档评测；未补 FID、人脸再检测、十一档扫描或多 seed，不能声称相同隐私下效用提升。

## 独立远端产物

以下相对于 `/root/autodl-tmp/facial-recog-homework`，不下载数据、模型、图片或原始报告：

```text
checkpoints/anonymizer/cgan_full_rgb_input/{best.pt,last.pt,history.json}
checkpoints/smoke/cgan_full_rgb_input_batch96/
outputs/logs/m2_cgan_full_rgb_input.log
outputs/reports/validation/cgan_full_rgb_input/
outputs/reports/validation/cgan_full_rgb_input_training/
outputs/anonymized_cgan_full_rgb_input_paired/{masked_rgb_best,masked_rgb_last,full_rgb_best,full_rgb_last}/
outputs/reports/validation/cgan_full_rgb_input_paired/
outputs/reports/joint/m2_core1_cgan_*_input_comparison.{json,csv,png}
```
