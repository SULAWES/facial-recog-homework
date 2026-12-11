# M2-Core-2 路线说明（2026-12-03）

本文档记录 `技术方案_v2.md` 第 3.1 节 `M2-Core-2` 的大致实施方向与对比边界，具体网络细节、超参数与实验表现均以实际实现和远端评测结果为准。

## 1. 选定方向

采用 **`技术方案_v2.md` 路线 B（预训练扩散底座 + 微调 `ControlNet`）**：

- 基于冻结的预训练 `Stable Diffusion v1.5` 主干，在 `CelebA-HQ` 训练集上微调 `ControlNet` 分支，使其适配与 `M2-Core-1` 相同的“去外脸型眉眼嘴表情轮廓图”；
- 推理阶段结合内脸掩码进行局部重绘，通过调节去噪重绘强度获得不同匿名程度的生成结果。

## 2. 选择考虑

1. **实验对照一致**：与 `M1`、`M3` 的“从零训练 vs. 预训练微调”主线一致，且与 `M2-Core-1` 复用同一训练数据划分和同类几何条件输入，便于直接横向比较单步条件 GAN 与预训练扩散路线在隐私、表情效用、图像质量和推理耗时上的差异。
2. **实现路径直接**：相比免训练扩散反演（路线 A），无需在缺少专用人脸身份适配器的情况下依赖测试时逐步特征梯度引导。

## 3. 基本边界与后续要点

- **数据与模型隔离**：仅使用 `CelebA-HQ` Train 切分训练与验证，不触碰官方 Test；训练与推理过程不调用 `M1`、`M3` 正式评测模型权重。
- **统一评测口径**：生成结果统一落到 `256×256` `geometry_canvas` 与缓存内脸掩码范围内并保存为无损 PNG，在相同的 `2,585` 张 `Pins` Test 共同子集上接入现有联合隐私—效用、质量（Clean-FID / 人脸再检测）和延迟评测流程。
- **依赖与配置管理**：外部预训练权重存放于远端持久盘并在实际落盘后更新 `EXTERNAL_DEPENDENCIES.yaml`；运行时 YAML 配置随代码与 schema 校验同步添加，不预先写入占位配置。

## 4. 当前实现选择

- 在原生 `256×256` `geometry_canvas` 上训练与采样，避免对 CelebA-HQ 256 像素训练图做无信息增益的 512 像素放大；VAE 潜空间为 `32×32×4`。
- 冻结 SD v1.5 的 VAE、U-Net 与 CLIP 文本编码器，仅训练通过 `ControlNetModel.from_unet` 从 FP32 U-Net 初始化的 ControlNet 分支；训练目标为内脸掩码加权噪声预测 MSE。
- 正式配置使用 BF16 冻结主干、FP32 可训练 ControlNet、物理/有效 batch 32、12 epochs。远端冒烟实测峰值保留显存约 `14.46 GiB`。
- 推理采用 Diffusers 的 ControlNet inpaint 管线、DDIM 20 步与缓存内脸掩码；`strength=0` 明确记录为原图旁路，其余强度的实际匿名程度只由冻结 M1/M3 的事后统一评测确定。
- SD v1.5 必需 Diffusers 权重已从 ModelScope 同源镜像固化到远端持久盘，原始仓库 revision、许可证及核心 Safetensors SHA-256 见 `EXTERNAL_DEPENDENCIES.yaml`。

## 5. 正式实施结论

正式训练已完成 12 epochs / 9,540 updates，最佳固定验证 loss 为 0.143592。最佳检查点在 Pins Test 共同子集生成五档共 12,925 张 PNG，并完成联合隐私—表情、Clean-FID、人脸再检测和独立延迟评测。

聚合身份相似度随 strength 严格单调下降；`strength=0.75` 暂为较均衡工作点（Top-1 23.71%、ECR 54.24%、FID 14.79），`strength=1` 隐私更强但出现明显质量代价（Top-1 9.13%、ECR 39.34%、FID 36.46、再检测率 92.30%）。完整数字、conditioning scale 消融和限制见 [`M2_CORE2_RESULTS.md`](../results/M2_CORE2_RESULTS.md)。

2026-12-11 补齐同一 2,604 张 Pins Val 的五档基线、AU 和 0.60～0.95 八档扫描，没有重训。0.80 档与 cGAN v6 alpha=0.5 的 TAR 接近（51.96% / 52.76%），但 ECR 较低（50.81% / 53.15%）、AU 误差较高（0.041747 / 0.028790），FID 较低（15.755 / 35.316）。八点平均身份相似度严格下降、逐样本完全单调率为 35.56%，不能替代三点统计。下一步若迭代，优先检验条件编码、表情保持和个体可控性，固定隐私约束后比较；扫描本身不构成模型升级。见 [Val 结果](../results/M2_CONTROLNET_VAL_RESULTS.md)与[评测协议](M2_CONTROLNET_VAL_PROTOCOL.md)。

同日完成[六组采样消融](../results/M2_CONTROLNET_SAMPLING_RESULTS.md)。P1+N1/CFG=4.5 可改善整体 ECR、AU 与 FID，但 Macro-ECR 下降且身份泄露略升，只登记为候选。end=0.75 明显损害表情/质量；颜色对齐只有小幅收益。旧默认配置与 checkpoint 不变；继续优化应同时约束小类别保持和隐私，不能把整体 ECR 提升当作全面升级。
