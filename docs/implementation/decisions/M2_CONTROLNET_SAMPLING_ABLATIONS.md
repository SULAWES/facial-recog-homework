# ControlNet 轻量采样消融协议

2026-12-11 按用户要求测试负面提示词、正面 prompt / CFG、`control_guidance_end` 和 `composition.align_color`。沿用 ControlNet v1 第 12 轮 best，不训练；固定 strength=0.80，与[已完成 Val 扫描](../results/M2_CONTROLNET_VAL_RESULTS.md)的约 52% TAR 工作点比较。本轮不扩展强度扫描。

## 固定口径

同一 2,604 / 2,616 张 Pins Val、105 身份、相同路径顺序、256×256 几何画布和缓存内脸 mask。保持 seed=42+几何有效 manifest 序号、生成 batch=8、BF16、DDIM 20/trailing、strength=0.80（实际 16 步）、conditioning scale=1、eta=0、feather=5、contour dilation=3。

冻结 scratch M1/M3 epoch 69/49，M3 翻转 TTA；联合 batch=256、AU batch=96、FID batch=64，与上一轮相同。AU 从最终 PNG 重读，原图 target 与 cGAN 参考数组核对；Val FAR 阈值必须精确复现。六组分别做单点评测，不能把相同 strength 的不同参数配置计算为强度单调性。

## 六组比较

| 标签 | 正面 prompt | negative_prompt | CFG | control_guidance_end | align_color | 直接对照 |
|---|---|---|---:|---:|---|---|
| baseline（复用） | P0 | 空 | 3 | 1 | false | 已完成原始 0.80 |
| negative | P0 | N1 | 3 | 1 | false | baseline：负面提示词 |
| prompt_negative | P1 | N1 | 3 | 1 | false | negative：正面 prompt |
| cfg2 | P1 | N1 | 2 | 1 | false | prompt_negative：降低 CFG |
| cfg4p5 | P1 | N1 | 4.5 | 1 | false | prompt_negative：提高 CFG |
| end0p75 | P0 | 空 | 3 | 0.75 | false | baseline：提前结束控制 |
| align_color | P0 | 空 | 3 | 1 | true | baseline：颜色对齐 |

- P0：`a close-up portrait photo of a person, natural lighting`
- P1：`a close-up portrait photograph of a person, realistic skin texture, natural lighting, clearly visible facial features`
- N1：`sunglasses, mask, face paint, colored patches, distorted face, deformed eyes, deformed mouth, blurry, cartoon, illustration`

P1 不指定情绪、年龄或性别。prompt/CFG 采用顺序对照，不是完整因子设计；本轮不宣称交互作用已验证。

已检查远端 Diffusers 0.37.1 的实际管线代码：控制窗口按 strength 截断后的去噪序列计算，`end=0.75` 表示 16 步中的前 12 步启用控制、后 4 步控制权重为零；正面/负面文本仍参与所有步骤。没有修改开始时间（固定为 0）。颜色对齐采用现有 soft mask 内逐 RGB 通道均值/标准差匹配，随后羽化合成，不是新的几何条件或训练损失。

新字段可省略，默认 1.0，严格拒绝 0、负数、超过 1、非有限数及布尔/字符串。生成与 benchmark 均接入该字段；manifest 记录正负 prompt、CFG、控制窗口、composition 与配置 hash。旧 `controlnet_v1.yaml` 和旧报告不改写。

## 验证与解释

先完成本地静态检查、远端 Ruff/目标/完整测试，再做 batch=8 的七组独立冒烟。旧默认路径必须逐像素复现原始 0.80 的前八张；六个变体必须实际改变输出。正式六组共新增 15,624 张 PNG。联合/AU 分组保存，质量报告统一包含六组及复用基线。

预检冻结旧模型/报告、新配置及冒烟证据；结束时核验上一轮 31,248 张 PNG 和 manifest、当前各组样本/参数、原图指标、AU 数组及基线质量。未重训，不产生新的 checkpoint。

比较同时报告 TAR、Top-1、cosine、ECR/Macro-ECR、raw AU L1、FID、再检测率。更高 ECR 或更低 AU/FID 若伴随 TAR 升高，必须写明身份泄露代价；不按单指标自动替换默认配置。与旧强度曲线的最近 TAR 对照只作描述性辅助，不视为严格等隐私实验。

单 seed、单 strength，Val 同时用于 FAR 标定；AU 是冻结教师一致性而非人工真值。结果与执行状态见[采样消融结果](../results/M2_CONTROLNET_SAMPLING_RESULTS.md)。

## 已验证后的选择

六组于 2026-12-11 完成。P1+N1/CFG=4.5 保留为整体 ECR 优先的推理候选：相对原始 0.80，ECR +5.57 pp、AU −9.49%、FID 降低 2.418，但 TAR +0.50 pp、Top-1 +1.42 pp、Macro-ECR −1.11 pp。happy/neutral 改善而 fear/surprise 下降，不直接替换默认配置；如后续采用，应同时验证小类别和隐私约束。

仅负面提示词的 Macro-ECR 基本持平，可保留作类别均衡对照，但身份泄露增幅更大。end=0.75 在本轮没有价值，不启用；不能外推到其他结束时间。align_color 的 AU 基本持平，其他收益较小，未验证与候选 prompt/CFG 的交互。新增控制窗口字段保留，旧默认值和训练权重不变。

## 后续微调对照

分器官条件与内部 512 实验沿用本轮 P1/N1、CFG4.5 和单强度的 Val 端点。原始图片、采样顺序和冻结评测器共用，单独比较五套 Macro-ECR 及配对 TAR。[实验记录](../results/M2_CONTROLNET_ORGANS512_RESULTS.md)

配对完成后，五套 Macro-ECR 同向上升，M1 TAR 也上升 20.97 个百分点。现有数据支持固定 strength 下的表情收益与隐私代价，仍缺等 TAR 对照。

384 张分层筛选中，512 版 0.95 的 TAR 最接近 256 版 0.80，五套 Macro-ECR 点估计更高。后续若补全量，0.95 是同隐私水平比较的候选档位。[子集数据与限制](../results/M2_CONTROLNET_ORGANS512_RESULTS.md#384-张分层子集的高强度对照)
