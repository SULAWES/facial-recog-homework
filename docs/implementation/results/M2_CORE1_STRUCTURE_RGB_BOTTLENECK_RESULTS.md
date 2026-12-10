# M2-Core-1：结构跳接与 RGB 深层分离结果

记录日期：2026-12-10。实现、第三轮暂停门禁、30 轮训练、四检查点 Pins 配对评测与最终验收均已完成。结论是自重建身份保持改善，中间档表情收益伴随明显隐私代价，强匿名整体 ECR 基本持平、AU 略退步；不认定为全面升级，不替换 v6 主结果。

[设计与门禁](../decisions/M2_CORE1_STRUCTURE_RGB_BOTTLENECK.md)；[独立配置](../../../configs/anonymizer/cgan_structure_rgb_bottleneck.yaml)。本实验同时改变架构、连续 push、匿名档 Sobel 和 best 选模，不能作单变量归因。历史 v6 / full_rgb / gated_skips 配置与产物未修改。

## 配置与实现验收

- 结构分支 base 32，四层 skip 始终保留外脸 RGB、mask 和 contour；RGB semantic base 16，完整 RGB 仅进入 8×8 bottleneck，再作身份/AU AdaIN 调制。合同 version 6 拒绝与旧权重混用。
- G 参数 5,102,579，相比 v6 的 4,568,003 增加 534,576（11.70%）；D 仍为 2,761,153。
- 与 v6 相同的 CelebA-HQ Train 25,441 / Val 1,500、batch 96、BF16、seed 42、30 轮 scheduler；每轮训练 drop_last 后 25,440 图、265 updates，Val 每图三档共 4,500 对。
- 代码 `14c4551`、配置 `0e30b8d`，训练提交 `e1d0b3fd2c4d13415b426589e497bdff6ffbf25b`。配置 SHA-256：`253926877750959934005c2ef0a592d68973ba24e1a5459b440cbe8f4f781f26`。
- 训练前 178 项目标测试、完整 245 项测试通过；评测扩展后 Ruff、140 项目标测试、完整 263 项测试通过，仅既有 AnyIO 弃用提醒。本地编译、严格配置、相对 Markdown 链接与 diff 检查通过。
- 单测逐层确认 alpha=1 的四个 skip 对 contour 梯度非零、对固定 mask 内 RGB 梯度严格为零，bottleneck 内脸 RGB 梯度非零；复制原图时 alpha=0.5 push 严格为正。另验证匿名档 Sobel 为零、D 漂移不影响选模、门禁实际暂停和失败不可续训。
- 正式 batch 96 训练冒烟：192 图 / 2 updates、48×3 Val，峰值 allocated/reserved 7.758/9.689 GiB。两条编码分支均更新，AU 教师参数与 buffers 冻结、无梯度，AU 条件 detached FP32；144 张 Val/原生 CLI PNG 逐像素相同。

## 第三轮诊断：实际暂停后通过

20:23:43 +08:00 从头启动，20:30:09 正常退出于 3 epochs / 795 updates。用户固定的门禁是 alpha=0.5 source_cosine > 0.85，或 alpha=1 raw AU L1 高出同轮 v6 10% 即停。v6 第三轮强匿名 AU 为 0.034609240681，上限 0.038070164749。

| alpha | v6 source cos | 新 source cos | v6 target cos | 新 target cos | v6 raw AU | 新 raw AU |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.587039 | 0.629067 | 0.587039 | 0.629067 | 0.030621 | 0.026433 |
| 0.5 | 0.410940 | 0.451073 | 0.606507 | 0.619471 | 0.031612 | 0.028845 |
| 1 | 0.241770 | 0.272659 | 0.606825 | 0.591198 | 0.034609 | 0.031392 |

中间档 source 0.451073 < 0.85，强匿名 AU 比同轮 v6 低 9.30%，门禁通过。已先向用户汇报三档对比及局限，再于 20:32:30 恢复续训。v6 best/last 强匿名 AU 0.024355/0.023690 作为不同预算参考，未用于门禁。

实际连续上界为 alpha=0.5 时 0.675502、alpha=1 时 0.351004。第三轮中间档 raw push=0.001166，违反上界比例 3.20%；复制原图时该档 raw push 约 0.324498。原有恒零捷径已消除，但上界约束不等于外部匿名保证。

保留 `diagnostic_epoch_003.pt`，SHA-256 为 `afabde289d68b735d508a3c8bc8b7e72acd8ca0449141f81148ea677aba28e73`。退出记录、门禁和续训启动分别保存；scheduler 始终为 30 轮。标准 CLI resume 未保存 persistent worker 的全部随机状态，不声称与不中断训练逐位相同。

## 完整训练与选模

21:29:58 +08:00 正常完成 30 epochs / 7,950 updates；best 与 last 均为 epoch 30，生成器张量完全一致。G/D 优化器 step、有限状态、scheduler `T_max=30 / last_epoch=30`、数据计数、损失重建及合同均通过。

`val_non_adv_total=2.982375`，`Val total=2.890400`，ADA 最终 0.568320。固定非对抗指标选中 epoch 30；按旧动态 total 会选 epoch 23。raw AU 最低 epoch 28 仅作诊断，未据此重新选模。训练/Val 计算时长合计 3,521.0 / 226.2 秒。

| alpha | source cosine | target cosine | raw AU L1 |
|---|---:|---:|---:|
| 0 | 0.863472 | 0.863472 | 0.019352 |
| 0.5 | 0.562888 | 0.792881 | 0.020399 |
| 1 | 0.145235 | 0.862831 | 0.022635 |

最终 checkpoint SHA-256：

- best：`957e73b6dea4f050a72b4f804761905a74f0d340b790ee0542fb42cc00152561`
- last：`80fa52817df40401a99ba28166ec663a676fbb17596540837571cb72c9b6efd3`

## Pins Test 同口径配对结果

评测代码/测试 `3189067`，配置 `d0b6a04`，运行提交 `ed2d7a0`。21:31:05–21:42:27 +08:00 完成，独立 screen 已退出。先审计两种选模指标及三轮暂停/续训证据，再进行 batch 96 评测冒烟：四检查点共 1,152 张，新模型 best/last 的 576 张 PNG 与原生 CLI 完全一致，峰值 allocated/reserved 3.101/5.209 GiB。

正式比较使用共同 Test 2,585 图 / 105 身份，缺失几何的 6 图跳过；固定 256×256 canvas、缓存内脸掩码、同一 source/proxy/AU 输入与 alpha=0/0.5/1。冻结 scratch M1 epoch 69、M3 epoch 49，FAR=1% 的 Val 阈值为 0.3777791306581295。生成 31,020 张；v6 的 15,510 张历史 PNG 逐像素复现，历史 AU 数组及全部隐私/表情指标精确复现。新 best/last 的指标及 AU 数组也完全一致。

以下百分数均为 %；匿名档 Top-1/TAR 越低越好，ECR/Macro-ECR 越高越好，raw AU L1 越低越好。alpha=0 的身份识别保留用于诊断自重建，不当作匿名性能。

| 模型 | alpha | Top-1 | TAR | ECR | Macro-ECR | raw AU L1 |
|---|---:|---:|---:|---:|---:|---:|
| v6 best（21） | 0 | 41.90 | 74.47 | 57.45 | 36.45 | 0.028994 |
| v6 last（30） | 0 | 41.12 | 73.89 | 56.67 | 35.28 | 0.029773 |
| 新 best/last（30） | 0 | 53.77 | 88.74 | 58.49 | 40.76 | 0.028509 |
| v6 best（21） | 0.5 | 22.75 | 53.31 | 52.50 | 33.92 | 0.029377 |
| v6 last（30） | 0.5 | 22.86 | 53.27 | 53.19 | 33.72 | 0.029608 |
| 新 best/last（30） | 0.5 | 39.30 | 73.38 | 56.98 | 38.83 | 0.028493 |
| v6 best（21） | 1 | 5.45 | 21.62 | 48.12 | 30.24 | 0.035518 |
| v6 last（30） | 1 | 5.96 | 20.97 | 48.24 | 30.88 | 0.035879 |
| 新 best/last（30） | 1 | 6.65 | 22.55 | 47.93 | 32.89 | 0.036504 |

相对 v6 best：alpha=0 Top-1 +11.88 pp；alpha=0.5 ECR +4.49 pp、AU 下降 3.01%，但 TAR +20.08 pp；alpha=1 ECR -0.19 pp、Macro-ECR +2.64 pp、TAR +0.93 pp、AU 增加 2.78%。相对 v6 last 的中间档 TAR 同样增加 20.12 pp；强匿名 ECR -0.31 pp、TAR +1.59 pp、AU 增加 1.74%。

AU 差值为“新模型减基线”，95% 区间来自 5,000 次配对身份分组 bootstrap（seed 42、图像加权均值），不代表训练随机种子的波动：

| alpha | 对 v6 best 的差值与 95% CI | 对 v6 last 的差值与 95% CI |
|---|---|---|
| 0 | -0.000485 [-0.001015, +0.000060] | -0.001263 [-0.001792, -0.000732] |
| 0.5 | -0.000884 [-0.001385, -0.000380] | -0.001115 [-0.001631, -0.000604] |
| 1 | +0.000986 [+0.000380, +0.001605] | +0.000625 [-0.000027, +0.001301] |

三点逐样本身份余弦单调率为 66.00%，v6 best/last 为 68.16%/67.20%，没有改善；均值曲线虽均单调，不能代替逐样本验证，也不能与十一点评测直接混比。

## 结论与边界

三个实现问题已修复并通过显式测试：高分辨率 contour 不再被 alpha 门控归零；内脸 RGB 没有高分辨率 skip；复制原图的中间档 push 为正，且匿名档无原图 Sobel；best 不受动态 D 项直接支配。自重建身份保持有实测提升，但这不等于高保真重建已经解决。

中间档不再出现旧门控实验 TAR=100% 的结果，但相对 v6 仍有明显身份泄露代价。可能原因是低分辨率 RGB 语义仍携带身份，以及辅助身份编码器上的线性上界不能保证冻结 scratch M1 下的低 TAR；这是结合结构和指标的推断，尚无单因素消融验证。当前不继续微调，也不把该实验作为隐私性能升级。

强匿名整体 ECR 基本持平，Macro-ECR 有提升，AU 对 v6 best 反而变差。内部 Val 的 AU 改善没有直接迁移为 Pins Test 收益。AU 使用训练时的同一冻结教师，不是独立表情标签；ECR 是另一套冻结评测器口径。Test FID/再检测、稠密 alpha 和多种子仍未补跑，不能推断这些指标。

后续已完成 [Pins Val 补齐](M2_CGAN_VAL_RESULTS.md)：同样四检查点、三档、2,604 张，含内部 Val 汇总、外部联合、AU、FID 和再检测。结构/RGB 的 Val FID 较低，但 alpha=0.5 TAR 高于 v6，alpha=1 的 ECR/AU 未改善；仍不替换 v6。上述质量结果属于 Val，不补写为本节 Test 指标。模型与对应配置/权重已随整个分支合入 main，cGAN 迭代已结束。

## 远端产物

全部原始数据、模型、图片和 JSON/CSV/PNG 仅在 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_structure_rgb_bottleneck/
checkpoints/smoke/cgan_structure_rgb_bottleneck_batch96/
outputs/logs/m2_cgan_structure_rgb_bottleneck*.log
outputs/reports/validation/cgan_structure_rgb_bottleneck/
outputs/reports/validation/cgan_structure_rgb_bottleneck_training/
  training_start.json, process_exit.json, diagnostic_gate.json, diagnostic_audit.json
  continuation_start.json, continuation_exit.json, final_training_audit.json
outputs/reports/validation/cgan_structure_rgb_bottleneck_eval_smoke/
outputs/anonymized_cgan_structure_rgb_bottleneck_paired/{v6_best,v6_last,structure_rgb_best,structure_rgb_last}/
outputs/reports/validation/cgan_structure_rgb_bottleneck_paired/
  training_completion.json, proxy_pairing.json, paired_predictions.npz
  pins_au_comparison.json, checkpoint_comparison.json, evaluation_complete.json
outputs/reports/joint/m2_core1_cgan_{label}_structure_rgb_comparison.{json,csv,png}
```
