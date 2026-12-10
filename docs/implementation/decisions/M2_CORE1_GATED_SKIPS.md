# M2-Core-1：完整 RGB 与内脸跳接门控

## 问题与单变量设计

[完整 RGB 实验](../results/M2_CORE1_FULL_RGB_INPUT_RESULTS.md)恢复了零端点重建，但 alpha=1 配对 TAR 从 v6 的 21.62% 升到 41.04%，中间档几乎保留原身份。本实验以 `cgan_full_rgb_input` 为直接基线，独立测试 `cgan_full_rgb_gated_skips`；名称不再递增数字。

新增严格配置 `model.skip_gate: alpha_inner_face`。四层 encoder→decoder skip 分别乘以 `1 - alpha * resized_inner_face_mask`。mask 使用缓存内脸区域，以 bilinear / antialias / align_corners=false 缩小。alpha=0 跳接不变；alpha=1 内脸跳接受抑制，外脸跳接保持；边界按抗混叠 mask 连续衰减。编码器到 bottleneck 的深层路径在所有 alpha 下仍看到完整 RGB，门控不会重新擦除输入。

不新增参数，不改变随机初始化、损失、身份/AU 条件、优化器、训练预算或合成方式。从头训练，batch 96、seed 42、30 epochs。它只能抑制空间直接跳接中的内脸信息，不能保证全局编码或周边特征不携带身份，也不保证效用提升；这是待验证假设。

## 协议与验收

旧配置缺省 `skip_gate: none`，旧前向和 checkpoint 合同不变。门控必须配合完整 RGB 与共享全 alpha 验证；传入显式形状 `[B]`、范围 `[0,1]` 的有限 alpha，禁止从 Slerp 条件反推强度。合同 schema version 5 记录门控公式、四层范围、mask 缩放和完整深层路径；这只是序列化版本。

全部训练/Val/预览/CLI/基准/配对入口走共享渲染。检查零端点逐值一致、四层门控和外区保持、alpha=1 深层原始内脸梯度，以及双向拒绝错误合同。GPU 冒烟与原生 PNG 一致性后正式训练。共同 Pins Test 2,585 图、冻结 M1/M3、同 source/proxy/AU，评估 full RGB 与门控各 best/last；同时引用已精确复现的 v6 作历史锚点。记录隐私与效用取舍，不以 ECR 单项决定替换。

进度与证据见[门控结果](../results/M2_CORE1_GATED_SKIPS_RESULTS.md)。

## 已验证决策

两组各 30 轮与同口径配对评测完成。门控 best alpha=1 TAR 41.04%→10.56%，但 ECR 54.12%→32.57%、AU MAE 0.035058→0.054748；last 同方向。alpha=0.5 TAR 达 100%，中间档控制不足。因此保留为机制消融，不作为默认升级。完整输入已修复原始内脸不可见，但全层空间跳接门控仍同时阻断身份与表情细节。本阶段提出进一步区分通路，后续已由独立[结构/RGB 分离方案](M2_CORE1_STRUCTURE_RGB_BOTTLENECK.md)实现并完成评测；历史门控定义保持不变，现已结束 cGAN 迭代。
