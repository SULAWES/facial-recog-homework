# M2-Core-1：独立 AU 条件与验证协议

## 问题与证据

v4 只把 AU 用作输出损失，生成器只接收遮挡 RGB、内脸 mask、器官轮廓和插值身份。旧 `expression_gradient_loss` 比较轮廓附近的 RGB Sobel 梯度，因而也要求保留原图外观。对 v4 best 的 32 张内部 Val、4 个 batch 的只读诊断显示：alpha=1 时，该项与身份目标的生成器参数梯度余弦平均 -0.112，4/4 个 batch 为负；AU 与身份梯度平均约 +0.002、2/4 为负。这支持存在局部目标冲突，但不证明 AU 表征已经身份化。

原始诊断只在远端：`outputs/reports/validation/cgan_alpha_v4_au/objective_gradient_review.json`。本轮按用户要求同时处理条件输入、轮廓损失和验证口径，属于组合改动，不能把后续效果归因于单一因素。

## 独立表情分支

- 新模型名 `conditional_unet_adain_au`。原身份条件保持 `c_alpha = Slerp(E_id(original), proxy, alpha)`；新增 `a_source = stop_gradient(T_AU(original, quad))`，为固定顺序的 12 维原始连续 AU，不使用 512 维中间特征，也不乘 alpha。
- 身份与 AU 各有独立 MLP；瓶颈和每个解码块各有独立的身份/AU 仿射映射。调制形式为 `norm(h) * (scale_id + scale_au) + shift_id + shift_au`，不先把两个向量拼成一个共同条件。
- 身份仿射初始为单位变换，AU 仿射初始为零残差；两步 GPU 冒烟已确认 AU 编码器发生更新。分支独立不等于统计上的身份—表情完全解耦，仍需后续条件干预与隐私评测。
- 原图教师输出一次计算，同时作为 G 的输入和 AU loss 的目标。教师始终冻结、eval、FP32；生成图分支保留输入梯度。原图和最终图继续共享缓存对齐几何。
- v5 生成和延迟入口都加载相同教师，并校验与训练 checkpoint 的 AU 合同。推理需计入 AU 前向成本；v1–v4 的旧模型仍无需 AU 条件。

## 轮廓损失的边界

新增严格配置 `losses.expression_scope: alpha_zero`。RGB 梯度损失只对 alpha≈0（阈值 1e-6）的自重建样本计算，其他 alpha 为零；它在恢复原身份时约束外观，不再在换身份时要求复制原图局部纹理。原图轮廓仍作为空间条件，几何 canvas、mask 和颜色合成继续沿用。

AU 保持损失在全部 alpha 下保留权重 8。对抗、身份、轮廓、自重建、推远权重仍为 1/8/12/20/4；此次只改变轮廓项的作用范围。没有增加正式 M1/M3 训练监督，避免污染独立评测器。

## 验证、预览与推理共用协议

新配置 `evaluation.protocol: all_alphas_path_proxy_v1`、`proxy_seed: 42`，采样点取 `output.alphas: [0, 0.5, 1]`。

1. 对每张图，以归一化相对路径和 seed 的 SHA-256 映射，在满足原有身份相似度阈值的代理中心中选一个；无合格中心时仍回退到最不相似中心。候选相似度用 FP32 计算，抽样不消耗全局 RNG，也不依赖遍历顺序、batch 位置或 alpha。
2. 每张内部 Val 图片都生成全部三档，共 1,500×3=4,500 个图像—alpha 对，三档复用同一原图 AU 和代理中心。预览亦按“原图、0、0.5、1”四行组织。
3. 验证与推理调用同一个最终合成函数，使用相同教师、裁剪、条件和代理规则。正式 batch 96 下，48 张内部 Val 的三档共 144 张 PNG 已验证逐像素完全一致。
4. history 分别记录 `by_alpha` 的各项损失和身份余弦；汇总 Val 为各 alpha 的等权平均，best 暂按这一明确的均衡 total 选择。它不等于隐私达标选模，也不能与 v4 混合 alpha 的 Val total 直接比较。

训练阶段继续随机抽取 alpha 与合格代理中心，以覆盖条件分布；固定逐路径选择仅用于验证、预览和推理。代理映射在给定身份特征与候选集合时不随分批变化；不同硬件或精度带来的边界候选数值差异仍需单独考虑。

## 兼容性与后续比较

checkpoint 新增 `conditioning_contract`：AU 输入维数/来源、调制形式、轮廓范围和验证协议。改变这些设置、AU 模型或权重后禁止直接续训；v5 从头训练，旧配置和 checkpoint 保留原行为。实现见 [生成器](../../../src/facial_recog/models/anonymizer/cgan.py)、[共享协议](../../../src/facial_recog/models/anonymizer/protocol.py) 和 [训练器](../../../src/facial_recog/trainers/cgan.py)。

v5 的代理规则改变了 v4 旧推理中的随机身份配对。后续归因比较须让 v3/v4/v5 使用相同代理配对、alpha、共同样本和冻结评测器，并保存独立对照产物；不能把已有 v4 PNG 与新配对的 v5 差异全部归因为模型改进。训练教师的 AU 一致性也不能替代独立 M3 或真实 AU 标注。

本次 v4/v5 验收新增 [独立配对脚本](../../../scripts/eval/compare_cgan_v4_v5.py)：每张原图只计算一次身份特征和路径代理，同一 alpha 的两版模型直接复用同一个条件张量。v4 的随机代理策略仅在此受控评测中被显式覆盖，不篡改 checkpoint 的训练合同。逐图代理编号和源特征保存在远端，六组 manifest 记录相同的配对文件 hash；batch 96 的 288 张 v5 配对图片已与正式推理入口逐像素核对。选模保持各自原先的 Val 标准，v4 epoch 26、v5 epoch 21，不根据 Test 更换 checkpoint。

正式配置和当前状态见 [v5 实验记录](../results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md)。

## best/last 选模复核

2026-12-09 对 30 轮 history 重建总分，确认 epoch 21 符合当前最低 Val total 规则。epoch 30 的全部非对抗加权项更低，合计下降 0.112341，但对抗项上升 0.293291，导致 total 反而上升 0.180950。该对抗项由每轮变化的判别器给出，不是固定外部质量刻度；“正确保存 best”不保证下游隐私—效用最优。

本次仅增加两份检查点的同条件评测，保留原文件与训练规则。未来若修改选模，应在内部 Val 上预先规定固定评测指标及隐私约束，并把对抗项单独记录；不能依据当前 Test 结果反复挑 checkpoint。完整比较见 [best/last 复核](../results/M2_CORE1_V5_CHECKPOINT_COMPARISON.md)。
