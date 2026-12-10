# M2-Core-2 ControlNet 实施与结果（2026-12-03）

本文记录 M2-Core-2 的实际实现、训练、Pins 外部评测和当前限制。数据、生成图、模型检查点与原始 JSON/CSV 只保存在远端；仓库保存源码、严格配置和结论摘要。

本文数值为 2026-12-03 的训练与 Pins Test 记录。2026-12-11 已完成同一 best 的 Pins Val 五档基线、AU 和 0.60～0.95、步长 0.05 的八档扫描；与 cGAN v6 的当前对照见 [ControlNet Val 结果](M2_CONTROLNET_VAL_RESULTS.md)，不与下表 Test 混用。

## 实现与训练

- 生成底座为固定 revision 的 Stable Diffusion v1.5；冻结 VAE、CLIP 文本编码器和 U-Net，只训练由 FP32 U-Net 初始化的 ControlNet 分支。
- 训练输入为 CelebA-HQ 的 256×256 geometry canvas 与缓存表情轮廓，目标为带内脸掩码加权的潜空间噪声预测 MSE。正式 M1/M3 评测器不参与训练。
- CelebA-HQ Train 中 25,441 张用于训练，固定 1,500 张用于内部验证；batch 32，12 epochs，共 9,540 次参数更新。冻结主干使用 BF16，可训练 ControlNet 使用 FP32。
- 第 12 轮为最佳检查点：Train loss 0.142148，固定验证 loss 0.143592；第 1 轮验证 loss 为 0.147048，全程缓慢下降，没有出现验证反弹。峰值保留显存为 13.25 GiB。

推理使用 DDIM 20 步、CFG 3.0、ControlNet conditioning scale 1.0。`strength=0` 是显式原图旁路，不冒充生成器重建；其余强度通过 inpaint 去噪重绘内脸并用羽化掩码合成。曾对同一批小样测试 conditioning scale 0.5，但彩色纹理伪影更明显，因此正式评测保留 1.0。

## Pins Test 正式结果

最佳检查点在 2,585 张几何有效 Pins Test 共同子集上生成 5 档共 12,925 张 256×256 无损 PNG。逐目录检查确认每档均有 2,585 张，manifest 样本集合一致，均使用 `cached_inner_face_mask`。

| strength | 身份 Top-1 ↓ | 身份 Top-5 ↓ | 配对余弦 ↓ | TAR@Val FAR=1% ↓ | ECR ↑ | Macro-ECR ↑ | Clean-FID ↓ | 人脸再检测率 ↑ | 生成 ms/图 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 85.73% | 94.58% | 1.0000 | 100.00% | 100.00% | 100.00% | 0.00 | 99.92% | 0.05 |
| 0.25 | 67.81% | 86.42% | 0.8395 | 98.68% | 74.39% | 54.18% | 7.06 | 100.00% | 46.30 |
| 0.50 | 45.57% | 71.06% | 0.6491 | 85.84% | 65.30% | 44.43% | 8.88 | 99.85% | 75.38 |
| 0.75 | 23.71% | 49.44% | 0.4421 | 58.10% | 54.24% | 34.67% | 14.79 | 98.03% | 104.49 |
| 1.00 | 9.13% | 26.46% | 0.2512 | 26.77% | 39.34% | 24.17% | 36.46 | 92.30% | 133.30 |

五档聚合配对余弦随强度严格下降，均值 Spearman 为 -1.0。逐样本完全单调率为 76.09%，违例率为 23.91%，逐样本 Spearman 均值为 -0.9617、中位数为 -1.0。因此可以表述为“群体聚合严格单调，约四分之三样本在五个采样点上完全单调”，不能扩大为每张图必然单调。五档在本方法内部均位于离散 Pareto 前沿。

## 延迟

独立基准固定在 `strength=1`，预热 3 批、测量 10 批，并另测“解码、几何预处理、模型、无损 PNG 写盘”的端到端流程。

| batch | 纯计算 ms/图 ↓ | 纯计算图/s ↑ | 全流程 ms/图 ↓ | 全流程图/s ↑ |
|---:|---:|---:|---:|---:|
| 1 | 539.19 | 1.85 | 555.58 | 1.80 |
| 8 | 135.14 | 7.40 | 157.11 | 6.36 |

正式生成表中的时间只覆盖模型与合成阶段；独立基准的全流程时间才适合与部署成本比较。ControlNet 比单步 cGAN 慢一个数量级以上，属于明确代价。

## 结论与边界

- `strength=0.25` 的 FID 和再检测率较好，但 Top-1 仍有 67.81%、配对 TAR 仍有 98.68%，不构成有效强匿名化。
- `strength=0.75` 在当前五点扫描中较均衡：Top-1 降到 23.71%，ECR 保持 54.24%，FID 为 14.79，再检测率为 98.03%。暂将其作为默认展示工作点，而不是宣称唯一最优。
- `strength=1` 将 Top-1 降到 9.13%，但配对 TAR 仍有 26.77%，不能称为完全匿名；ECR 降到 39.34%，再检测率降到 92.30%。目视抽查还出现轮廓被解释为墨镜、遮挡物或彩色纹理的失败案例。
- 与 cGAN v2 相比，ControlNet 的图像分布 FID 明显更低，并提供语义正确的原图旁路端点；cGAN 在最强端点的 Top-1 更低且人脸再检测率更高。两者没有在隐私、表情、FID、再检测和延迟上形成全面支配关系。
- 本轮只有单 seed，ControlNet 没有显式身份损失，高强度结果仍受 SD v1.5 生成先验影响。原建议的稠密扫描现已在 Pins Val 的 0.60～0.95 区间完成；近似隐私下仍有 AU/表情差距和个体非单调性，后续优先检验分器官/彩色条件编码、轮廓宽度与表情监督，而不是直接增加训练轮数。

## 远端产物

```text
checkpoints/anonymizer/controlnet_v1/{best,last}/
outputs/anonymized_controlnet_v1/controlnet_strength*/
outputs/reports/joint/m2_core2_controlnet_v1.{json,csv,png}
outputs/reports/quality/m2_core2_controlnet_v1.{json,csv}
outputs/reports/quality/m2_core2_controlnet_v1_latency.{json,csv}
outputs/logs/train_controlnet_v1.log
outputs/logs/generate_controlnet_v1.log
```
