# ADA 目标统计修复（2026-12-07）

## 问题

StyleGAN2-ADA 的目标 `0.6` 对应真实训练样本判别分数的符号均值：

```text
r_t = E[sign(D_train)]
```

其范围为 `[-1, 1]`。旧实现使用 `(real_logits > 0).mean()`，得到的是正分数比例 `P(D_train > 0)`，范围为 `[0, 1]`。在旧实现的逐 patch 聚合口径下，两者满足 `E[sign(D)] = 2P(D>0)-1`（忽略精确零值），所以旧目标 `0.6` 只相当于逐 patch 符号均值约 `0.2`，会过早提高增强概率。修复后的统计改为逐图聚合，因此新旧轨迹不能再用这个线性关系逐点换算。

项目判别器还是 PatchGAN，会为每张图输出空间 logit map。为保持原始 ADA 的“每张图一个判别分数”定义，修复后先对每张图的全部 patch logits 求均值，再取符号，最后在更新窗口内按真实图像数求均值。

## 修复

1. ADA 统计改为 `image_mean_real_logit_sign`：每图 `mean(patch logits) -> sign -> batch/window mean`。
2. `ada_interval` 内累计全部真实图像，不再只使用触发更新的最后一个 batch。
3. 符号和保留在训练设备上累计，只在更新窗口末同步；调节步长使用窗口内实际图像数，统计恰好等于目标时方向为 0。
4. checkpoint 保存统计定义、ADA 状态版本、窗口累计和最近统计值；旧 checkpoint 缺少新版本标记，训练器会拒绝续训。
5. YAML 显式声明 `ada.statistic`，`ada.target` 按 `[-1,1]` 校验；新增独立配置 `cgan_alpha_v3_ada_statfix.yaml`，输出到新目录，避免覆盖旧产物。

## 对已有结果的影响

此前 cGAN v1、v2 以及 base/cap05/slow/off 四组训练都经过旧统计量调节。生成图和指标仍是这些已训练模型的真实历史结果，但它们不再能证明“采用 StyleGAN2-ADA 的 `r_t=0.6`”，四组 ADA 消融也不能作为正确统计定义下的策略排序。

因此：

- 旧 checkpoint 可以继续只读生成，但不能续训；
- “cap05 最均衡”等 ADA 结论降级为 legacy 观察，不再作为当前推荐；
- corrected base 已从随机初始化完成 v3 重训和三点评测；若要重新比较上限和速度，仍需按相同统计定义重跑 cap/slow/off。

## 修复后验证

2026-12-09 在 RTX 4080 SUPER 32G 上完成 30 轮 v3 训练。best epoch 26 的 Val total 为 `6.8521`，最终 ADA 概率为 `0.5737`；旧 v2 分别为 `6.8442` 和 `0.9984`。Pins Test 三点评测显示隐私与效用仅小幅波动，主要变化是 ADA 轨迹恢复到合理范围，而非性能显著提升。完整数字见 [`M2_CORE1_V3_ADA_STATFIX_RESULTS_2026-12-09.md`](M2_CORE1_V3_ADA_STATFIX_RESULTS_2026-12-09.md)。

## 新产物边界

```text
configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml
checkpoints/anonymizer/cgan_alpha_v3_ada_statfix/
outputs/anonymized_cgan_alpha_v3_ada_statfix/
outputs/reports/{joint,quality}/*v3_ada_statfix*
```
