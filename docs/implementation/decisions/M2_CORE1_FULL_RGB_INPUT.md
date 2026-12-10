# M2-Core-1：完整 RGB 输入实验

## 动机与单变量边界

旧生成器在所有 alpha 下都接收擦除内脸的 RGB，只能从身份嵌入、轮廓、AU 与外脸推断内脸。完整 RGB 实验检验恢复像素信息后，自重建和表情保持是否改善，以及原身份泄露是否增加。用户要求后续使用描述性实验名，因此使用 `cgan_full_rgb_input`，不再递增模型版本编号。

基线固定为 v6 `cgan_alpha_v6_contour_decay`。唯一训练设置变化是 `model.rgb_input: full_rgb`：共享 `render_cgan` 将原始 geometry canvas RGB 送入 G，不再将内脸置零。mask、轮廓、AU、身份条件、5 通道输入、U-Net 跳接、AdaIN、颜色对齐与最终内脸融合全部保留。没有 alpha=0 原图旁路，没有新增门控或损失。

G/D 参数仍为 4,568,003 / 2,761,153，随机初始化和训练预算与 v6 一致：seed 42，batch 96，BF16，30 epochs，CelebA-HQ 25,441 Train / 1,500 内部 Val，Val 每图三档。沿用 v6 的代理校准和轮廓实际系数 12/5.25/3。官方 CelebA-HQ Test 不用于训练或选模。

## 输入合同与兼容

严格 schema 接受 `masked_rgb` / `full_rgb`，未知值拒绝；完整输入要求共享的全 alpha 验证协议，不允许使用旧混合 alpha 验证入口。旧配置缺省为 `masked_rgb`，旧 checkpoint 合同保持原样。完整 RGB 合同记录 `rgb_input=full_rgb` 并使用 schema version 4；这里的数字只是序列化合同版本，不是实验名称。

两种输入的权重形状相同，不能依赖 `state_dict` 尺寸检查。训练恢复、生成、延迟和配对评测均检查输入合同，禁止相互误用。测试覆盖输入像素和梯度可见性、相同初始化、训练/三档 Val/预览一致性、双向恢复拒绝与无效配置。

## 评测预设与解释边界

保持原有最低三档平均 Val total 选模，另外保留 epoch 30 last。与 v6 best/last 共四检查点，在同一 2,585 张 Pins Test、相同路径代理、源身份向量、原图 AU 和冻结 scratch M1/M3 下生成 alpha=0/0.5/1。不按此次 Test 改名或选择 checkpoint。

alpha=0 关注身份恢复；匿名档同时检查 AU、ECR、Macro-ECR、Top-1、配对 TAR 与三点单调性。表情改善而 TAR 上升只能说明权衡变化。三点同 alpha 比较不能声称等隐私 Pareto 改善；如需后续强度选择，先在验证集定义隐私约束，不能用 Test 调参。同教师 AU 与 M3 预测一致性均不是人工表情真值。

若完整输入有效但泄露增加，后续再独立检验内脸跳接门控；本实验不同时引入它。实际运行、检查和结果见 [完整 RGB 结果](../results/M2_CORE1_FULL_RGB_INPUT_RESULTS.md)。

## 已验证结论

完整配对实验确认重建恢复与身份泄露同时发生。alpha=0 Top-1 达 84.80%，但 alpha=1 TAR 从 21.62% 升到 41.04%，不能作为整体模型升级。后续以描述性名称 `cgan_full_rgb_gated_skips` 完成独立检验内脸跳接衰减，深层路径保留全部原始 RGB；详见结果记录。

后续跳接门控实验现已完成：强匿名隐私改善但表情显著退步，中间档仍保留原身份，不默认替换。详见[门控决策](M2_CORE1_GATED_SKIPS.md)与[配对结果](../results/M2_CORE1_GATED_SKIPS_RESULTS.md)。
