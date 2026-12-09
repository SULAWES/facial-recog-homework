# M2-Core-1：v6 轮廓监督平滑衰减

## 实验边界

按用户要求，只改变 v5 的轮廓损失作用范围、权重曲线及其归一化。G/D 容量、全局相加 AdaIN、原始连续 AU 条件、教师、其他损失、alpha 采样、数据划分、代理配对、优化器和训练轮数均不变。v6 从头训练，独立目录，不从 v5 续训。

v5 的轮廓损失仅在 alpha≈0 的子集计算，匿名档为零。v6 希望保留较弱的眉、眼、口局部边缘监督，避免该项在 alpha=0 附近突变。它仍比较源图的 RGB Sobel 梯度，可能保留身份外观；不能认为弱权重已经消除冲突，也不能认为该改动解决了全局 AdaIN 的空间控制问题。

## 权重与实际归一化

先计算每张图的轮廓损失：RGB 两方向 Sobel 绝对差之和，除以该图有效轮廓像素数乘通道数。Sobel 和 reduction 均使用 FP32；空轮廓贡献零。然后计算：

```text
w(alpha) = 3 + (12 - 3) * (1 - alpha)^2
expression_raw = mean_i(loss_per_image[i])
expression_weighted = mean_i(w(alpha[i]) * loss_per_image[i])
total = other_weighted_losses + expression_weighted
```

alpha=0/0.5/1 的实际系数是 12/5.25/3。没有第二次乘 12，没有除以权重总和，也不把 alpha 权重放进轮廓像素分母；因此同 alpha 的 Val batch 不会抵消权重。`expression` 记录未加权逐图均值，`expression_weighted` 才是加入 total 的数值。混合 alpha 时不能以 `expression * expression_weight_mean` 代替实际加权均值。

**与 v5 的尺度差异必须保留在分析中。** v5 是 alpha=0 子集内的像素加权均值乘 12，v6 是逐图均值后对整个 batch 平均。在有效轮廓面积接近、alpha=0 占比约 20% 时，v6 的 alpha=0 单张样本贡献约为旧归一化的 1/5；不额外乘 5，否则实际端点系数会变成 60→15，违背此次 12→3 定义。该实验同时改变作用范围与 reduction，不能称为完全等轮廓梯度预算比较。

保留 alpha 分布 20% 为 0、30% 为 1、50% 均匀分布。理论平均系数为 `0.2*12 + 0.3*3 + 0.5*6 = 6.3`，不是每个 batch 必须等于 6.3。训练日志 JSON 同时保存平均系数、零端点比例和零端点对整个 batch 的加权贡献，便于审计实际尺度。

## 配置与兼容性

新增严格配置 `expression_scope: alpha_decay` 和 `expression_decay: {minimum_weight: 3.0, power: 2.0}`，`expression_weight: 12.0` 表示零端点权重。最小权重需有限且在 0 与初始权重之间，power 至少为 1；非衰减模式不接受衰减字段。

v6 checkpoint 合同升级为 version 2，记录曲线、端点权重、幂次与 reduction。训练恢复、正式生成和延迟入口共享该合同；改变任何字段不能静默续训。v1–v5 的旧 reduction 和旧合同保持兼容。

其他损失与选模保持 v5 行为：重建项仍仅 alpha≈0、推远项仍仅 alpha≈1，AU 全档权重 8；best 仍按三档等权 Val total 保存。轮廓项平滑不代表全部训练目标已连续，Val total 也不等于固定评测器下的最优隐私—效用。训练后需分别核验 best/last，不能直接用 v5/v6 total 数值判断性能。

## 验证与后续判断

远端测试覆盖解析 Sobel 值、不同轮廓面积、空轮廓、batch 切分不变性、三档真实梯度倍率、纯 alpha batch 权重保留、total 未重复加权、近零连续性、恢复合同及历史行为。正式 batch 96 GPU 冒烟使用真实教师和数据，并核对 G 参数及 G/D state 形状与 v5 相同。

训练、验证和正式生成继续共用 `render_cgan`、几何 canvas、AU 对齐和路径代理协议；近零 alpha 的局部质量仍需额外 Val 诊断。

## 2026-12-10 同代理评测结论

v6 30 轮完成，best epoch 21、last epoch 30；实际权重和归一化通过全部 history 审计。相同 2,585 张 Pins Test、相同代理与冻结 M1/M3 下，v5/v6 的 best/last 共 31,020 张图已完成评测；v5 重放图片与指标精确复现。

best→best 的中低档 AU MAE 降低 11.97%/5.33%，三档 ECR 提高 5.88/4.18/5.65 pp，三点单调率由 61.16% 提高至 68.16%；但 alpha=1 AU 基本持平，匿名两档 TAR 增加 1.43/1.16 pp。last→last 的方向相同，且 0/0.5 档 Macro-ECR 略降。保留弱轮廓项带来部分表情收益，仍未消除身份外观约束的冲突，不能认为隐私—效用全面改善。

此次没有改变空间调制结构，也没有近零稠密测试；因此不能证明全局相加 AdaIN 的局部 AU 控制问题或 alpha=0 断层已解决。作用范围、曲线与 reduction 同时改变，收益也不能全部归因平滑性。若继续实验，应在内部 Val 的固定隐私约束下比较局部结构监督与 RGB 轮廓监督，并将选模标准与变化的判别器分数分开；本轮未启动新训练或按 Test 改名 best。完整指标、区间和选模分解见 [v6 实验](../results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)。
