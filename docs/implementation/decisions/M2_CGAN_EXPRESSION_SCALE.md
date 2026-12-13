# 遮挡式 cGAN 的表情引导与解码扩容

2026-12-13，分支 `codex/m2-cgan-expression-scale`，基点 `3359042`。实现 `57f7f37`，[训练配置](../../../configs/anonymizer/cgan_expression_scale.yaml)和训练提交 `5959ac6`。本轮优先检验强匿名时能否更好地保留表情，同时降低原身份泄露。

## 为什么选择这个起点

| 已有实验 | 关键证据与本轮取舍 |
|---|---|
| [早期版本与 ADA 修复](../results/M2_CORE1_V3_ADA_RESULTS.md) | v1/v2 的 ADA 统计有误，作为 legacy 留档。沿用 v3 起逐图 PatchGAN 均值取符号的统计。 |
| [AU 监督](../results/M2_CORE1_V4_AU_RESULTS.md)和[全局 AU 条件](../results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md) | AU 误差与独立 ECR 的变化不同步。保留 12 维原始 AU 及冻结监督，同时直接建模表情类别分布。 |
| [轮廓衰减](../results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)与[空间 AU](../results/M2_CORE1_V7_SPATIAL_AU_RESULTS.md) | v6 对 v5 的强档 ECR 增加 5.65 个百分点，TAR 增加 1.16 个百分点。v7 空间调制未稳定改善，沿用 v6 的全局相加 AdaIN 与轮廓权重。 |
| [64 通道扩容](../results/M2_CORE1_V8_CAPACITY_RESULTS.md) | v8 best 强档 Macro-ECR 为 35.74%，v6 best 为 30.24%。但 ECR 从 48.12% 降至 47.31%，TAR 从 21.62% 升至 22.44%。选 v8 作实现起点，以 v6 为主对照，改为增加解码深度。 |
| [完整 RGB](../results/M2_CORE1_FULL_RGB_INPUT_RESULTS.md)、[门控](../results/M2_CORE1_GATED_SKIPS_RESULTS.md)与[结构分离](../results/M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md) | 完整 RGB 的强档 TAR 达 41.04%，门控的中档 TAR 达 100%，深层 RGB 分离的中档 TAR 仍达 73.38%。继续擦除内脸，避免内脸 RGB 跳接或原图旁路。 |

上述百分比来自各篇的固定 Pins Test 三档对照，仅用于解释已有实验。新模型不使用 Pins 的身份、表情预测或评分来计算任何训练梯度。

## 训练集诊断

取原训练划分前 1,536 张，即 seed 42 的有效 CelebA-HQ Train 排列中零基区间 `[1500,3036)`。对 v8 best 固定路径代理输出，辅助 ViT 同图一致率在 0/0.5/1 为 62.30% / 57.49% / 52.41%，Glint360K iResNet100 的源图配对余弦均值为 0.4542 / 0.2532 / 0.1047。同批所有不同图片对的余弦中位数约 0.00375，取整到 0.004 作为强档约束下限。不同图片可能同人，此数值不能替代 M1 的 Val FAR 阈值。探针直接抗混叠缩放锁框，正式训练先采样至 256 再抗混叠至 224，数值只作设计参考。

探针与结果仅在算力机 `/root/autodl-tmp/tmp/cgan_expression_probe.py` 和项目 `outputs/reports/validation/cgan_expression_scale_pilot/train_probe.json`。

## 模型、监督与隔离

- 仍用 256×256 几何画布、缓存内脸 mask、五点变换及最终可微调色羽化。保留原遮挡 RGB、mask 与膨胀轮廓，增加从源坐标转换的眉、眼、口三张亚像素细线图。四个有跳接的解码层在 AdaIN 前各加一对残差卷积。生成器 15,882,115 → 22,156,995 参数，判别器仍为 2,761,153。二者均从头训练。
- 原身份分支仍使用冻结 CASIA 编码、256 个原代理中心及 Slerp。表情分支接收 detached 的 12 维 LibreFace AU、7 维 ViT 概率和显式 alpha。ViT 使用原图锁框的 RGB，原图和合成图共享同一框。温度 2，原图到合成图的 KL 在批内平均，权重 1.5。推理只取原图侧的分布。
- 新增冻结 Glint360K iResNet100，仅训练和内部验证需要。按原五点变换采样至 224 再抗混叠至 112，取归一化的 512 维输出。令与源图的余弦为 s。alpha 大于 1e−6 时增加 `8 × max(0, s − b)`，其中 `b = 0.004 + 0.996 × (1 − alpha)^2.5`。其余样本增加 `2 × (1 − s)`。两项分别按整批平均。此约束对跨识别器的实际作用必须用外部评测验证。
- [教师实现与文件校验](../../../src/facial_recog/models/anonymizer/guidance.py)复用仓库已登记的远端权重。教师冻结且保持 eval，合成图保留输入梯度。训练与生成合同记录资源校验值、预处理、权重和归一化。scratch M1/M3、预训练 M3 及三套外部表情评测器均不进入训练、代理选择和逐图筛选。ViT、Glint 和 LibreFace 的一致性仅用于诊断。
- v8 的训练数据、辅助校准、损失权重、alpha 采样、优化器、batch 96、BF16 和 seed 42 保持不变。新增上述目标，cosine 周期由 30 改为 40 轮。以固定 1,500 张内部 Val 每图三档的平均 `non_adv_total` 最低选 best，避免对抗项随 D 漂移。组合实验无法分离网络、教师、训练时长与选模各自的贡献。

## 评价顺序

1. 核验 history、best/last、优化器步数、合同和三档损失。只比较各次训练预先定义的 best，不根据 Pins 重命名权重。三套 G 共用源身份特征、代理、AU 和相同的每档 Slerp 张量。先在 Pins Val 2,604 张共同子集验收，固定最终候选后再运行 Pins Test 的 2,585 张共同子集。分别排除 12 / 6 张缺几何图片。两集合均按原图路径和 seed 42 取代理。
2. 主比较是 alpha=1 的 scratch M3 epoch 49 ECR 与 scratch M1 epoch 69 配对 TAR，二者分别越高、越低越好。同时核对闭集身份 Top-1、Macro-ECR、同教师 raw AU MAE、三点余弦单调率及质量。alpha=0.5 单列，alpha=0 用于诊断自重建，此时身份恢复越高越好。若 ECR 增加伴随 TAR 上升，明确报告取舍。
3. 保留 Val FAR=1% 标定和原图锁框预处理。差值按身份配对重抽 5,000 次，seed 42，按图加权，报告百分位 95% 区间。Macro-ECR 在每次重抽中按原图预测类别等权平均。区间反映身份抽样波动，不覆盖训练随机性。ECR 衡量预测一致性，Pins 没有逐图人工表情真值。
4. [既有复评](../results/M3_EXTERNAL_VAL_RESULTS.md)中评测器选择会影响排序。本实验在同一批 PNG 上另列预训练 R34、EmotiEff、POSTER++ 和 Py-Feat，独立复核 Py-Feat 20 维 AU、与 LibreFace 同名的 12 维 AU 以及效价与唤醒度。所有模型复用原图框，scratch 逐图概率必须与联合评测精确相等。Val 原图和 v6 三档还要与历史五模型数组重放一致。通过 Val 后只对已固定的候选做一次 Test 复核，不改变既有 M3 Val 报告或训练选择。外部模型有共同训练域，不能把投票当成人工真值。
5. Clean-FID、再检测率和速度分别列出。计时使用 Val 前 384 张和强档 alpha，比较 batch 1/96，预热 5 批，计算用 20 批，含读图、几何和写盘的串行流程用 5 批。生成 manifest 不含完整条件计算时间。详见[运行手册](../REMOTE_RUNBOOK.md#cgan-表情引导扩容)。

## Val 后的 AU 权重对照

首组 `expression_scale` 的强档 ECR 相对 v6 提高 7.57 个百分点，TAR 降低 6.11 个百分点。逐类核对发现，2,604 张中净增的 197 张一致预测包括中性净增 219 张、非中性净减 22 张。AU25 误差从 0.0569 上升至 0.0804，POSTER++ 将 714 张判为惊讶，原图仅 137 张。Clean-FID 从 45.17 升至 59.75。仅靠总体 ECR 不能判断表情和画质是否同步改善。

为判断 AU 监督的相对强度，对首组 best 执行只读梯度探针。取固定 CelebA-HQ 训练划分的前 96 张，关闭翻转与 D 增强，以每 16 张一批计算 G 参数梯度范数。强档下，六批的中位数为 AU 2.77、表情蒸馏 7.98、Glint 7.08、总梯度 12.19。将 AU 权重从 8 增至 24，对应约 8.31，接近表情蒸馏项。探针只反映首组收敛点附近的梯度规模。代码与报告保留在数据盘 `tmp/expression_gradient_probe.py` 和项目 `outputs/reports/validation/cgan_expression_scale_gradient_probe/gradients.json`。

据此增加[单变量对照 expression_balance](../../../configs/anonymizer/cgan_expression_balance.yaml)。除名称与独立产物目录，唯一改动是 `losses.au_weight`。相同 seed 从头训练 40 轮，仍按各自的内部验证最小非对抗损失选模，两个实验的损失绝对值不可直接排序。

两组只在 Pins Val 选择。先要求强档 ECR 提高、TAR 降低，且相对 v6 的两项配对区间都不跨零。若两者均通过，优先看是否同时改善两项。若存在取舍，以相对首组的 ECR 降幅和 TAR 升幅各不超过 2 个百分点作为工程容限，再看非中性 ECR、外部表情读数、AU、FID 及中档。这个容限不表示统计等效。若仍存在大幅质量损失，在使用 Test 前继续核查成因。只有最终确定的候选进入 Test。

## 检查强档的局部表情线索

在首组强档 Pins Val 中，2,593 张有非空眉眼口分区及内脸区域，11 张只从此项纹理统计排除。按缓存轮廓外扩 5 像素，限制在内脸掩码向内收缩 5 像素的范围。对亮度取标准差 1 和 7 像素的两种高斯平滑之差。各区域绝对值先逐图取均值，再在样本间平均，单位为 0–255 亮度级。

| 区域 | 原图 | v6 | v8 | 首组 | AU 权重对照 |
|---|---:|---:|---:|---:|---:|
| 眉 | 20.092 | 13.645 | 14.149 | 10.595 | 11.062 |
| 眼 | 23.555 | 15.527 | 15.092 | 13.386 | 14.497 |
| 口 | 19.695 | 14.360 | 14.160 | 12.070 | 13.356 |

在同一 Val 每个身份用 seed 42 无放回抽 4 张，共 420 张。原样重放与 GPU 归档在 M1 验证和两套表情判类上均无变化。将轮廓外扩 6 像素、用 2.5 像素高斯羽化，限制在缓存内脸区域。仅在内存中替换诊断区域的上述亮度分量，或将生成图自身的分量乘 1.6。下表为百分比。

| 强档干预 | TAR | scratch ECR | scratch Macro | POSTER++ ECR |
|---|---:|---:|---:|---:|
| 原样 | 12.14 | 56.90 | 41.63 | 36.67 |
| 用原图替换眉区分量 | 23.33 | 57.38 | 42.36 | 33.57 |
| 用原图替换眼区分量 | 16.90 | 62.86 | 45.84 | 39.52 |
| 用原图替换口区分量 | 19.05 | 60.00 | 37.64 | 44.29 |
| 用原图替换全部三处 | 41.19 | 64.52 | 52.38 | 49.05 |
| 仅增强生成图眼口对比度 | 11.90 | 57.86 | 34.27 | 40.24 |

直接回填源图提高身份泄露风险，单纯增强对比度也未同时改善两套评测器及宏平均。正式生成均不使用这些改动。420 张中的小类别样本少，宏平均易波动。表中数值仅用于定位问题，不与全量结果混用。

算力机数据盘 `tmp/cgan_expression_{texture,region_probe,contrast_probe}.py` 对应项目 `outputs/reports/validation/cgan_expression_scale_{texture,region_probe,contrast_probe}/` 内的 `statistics.json` 或 `val_probe.json`，诊断时仓库提交为 `569b8d4`。

## 训练集梯度与判别器诊断

对首组 best 的训练划分前 192 张，固定路径代理和强档，用 CPU FP32、每批 8 张、关闭增强，比较原图和成品。判别器网格上用面积插值后的内脸覆盖比例 ≥90% 作为内部，≤10% 作为外围，先按图平均。内脸平均分数分别为 0.280 和 −0.516，外围为 0.159 和 0.109。内脸只占整张图约 29.4%，全图均值为 0.190 和 −0.077。此分数受当前判别器影响，不能替代 FID。

在羽化区域内施加标准差 1 像素的高斯模糊，ViT 相对未干预图的改判率为原图 13.02%、生成图 6.25%。生成图 CASIA 目标余弦 0.9222 → 0.9165，Glint 源余弦 −0.0234 → −0.0250。窄范围模糊没有显示出生成图比原图更易改判。该检查不覆盖其他图像扰动。

另取同一划分前 96 张，CPU FP32、每批 16 张，比较三种眼口监督。归一化结构误差的 G 梯度范数中位数为 2.005，与原轮廓 Sobel 梯度的方向余弦中位数为 −0.008。直接亮度差 L1 为 0.140 和 0.566，纯能量差为 3.111 和 −0.516。归一化结构误差兼顾位置和强度，对原有监督的信息重合较少。当前对抗项和 CASIA 项的范数中位数为 2.598 和 5.301。CPU FP32 和 GPU BF16 各自独立诊断。

算力机数据盘 `tmp/expression_teacher_robustness.py`、`tmp/expression_band_gradient.py` 和 `tmp/cgan_band_candidate.py` 对应项目 `outputs/reports/validation/cgan_expression_scale_teacher_probe/teacher_stability.json`、`outputs/reports/validation/cgan_expression_scale_band_probe/gradients.json`，均未更新权重。

## 眼口结构监督与判别器扩容

`expression_balance` 的 Val 强档 AU 和五模型宏平均均好于 v6，主 ECR 净增 184 张中仍有 180 张来自中性表情。POSTER++ 惊讶预测从首组的 714 张减到 390 张，原图 137 张。眼口局部对比度仍低于 v6，相关统计在 `outputs/reports/validation/cgan_expression_balance_texture/statistics.json`。据此保留 AU 权重 24，引入[组合实验 expression_fidelity](../../../configs/anonymizer/cgan_expression_fidelity.yaml)。

- 在合成完成的 RGB 上取亮度，按标准差 1、7 像素分别做可分离高斯平滑后相减。两核半径为 3、21，边界用反射填充。令 p、t 分别为生成图和原图的差分亮度。对眼、口两张细线图的非零区域用 13×13 方窗膨胀，与缓存硬内脸掩码取交集。每个非空区域计算 `mean((p−t)²) / (mean(p²+t²)+0.01²)`，先对图内有效区域等权平均，再对图平均。全空样本项为零。仅训练与内部验证计算，系数 2.5，原图侧停止梯度。
- 按梯度探针，2.5 倍对应范数约 5.01，接近 CASIA 的 5.30。将 G 的对抗项权重从 1 增至 2，对应旧判别器下约 5.20。PatchGAN 从 4 层增加至 5 层，末端预测的理论感受野从 62×62 扩至 126×126，覆盖更大面积的内脸。新判别器下的梯度会变化，以上数值仅用于确定初值。
- G 前向与推理费用的理论计算量不变，保留输入内脸遮挡。沿用 seed 42、相同划分、固定代理、40 轮从头训练和非对抗选模。判别器初始化消耗随机数不同，不能保证每批顺序完全相同。这组同时改变对抗项、判别器和局部损失，不能分离各项效应。
- 继续使用上文的主指标和工程容限。身份和 ECR 相近时优先关注非中性保持、跨模型结果及 FID。只有最终固定的模型进入 Pins Test。另在 Val 按 0.1 步长采样 11 档，分别以 v6 中档和强档的 Top-1、TAR 为上限，报告同时达标的最小正 alpha。只用这两个隐私读数确定档位，未达标留空，不插值。该分析与三档单调率分别报告。

## 两套训练用身份编码器的偏差

复用前文每个身份 4 张的 420 张 Pins Val 子集。在已落盘的强档 PNG 上重算 Glint 和 CASIA，沿用冻结 M1 的逐图判定。CASIA 原图 CPU FP32 特征与生成时保存的特征平均余弦为 0.99938。将 CASIA 的生成图与原图余弦减去 `max(0, cos(原图, 目标代理))`，得到偏离指定匿名强度的剩余相似度。上限按每张图已有的代理计算，未改变代理或重选成品。

| expression_balance 强档分组 | 剩余相似度 ≤ 0 | 剩余相似度 > 0 |
|---|---:|---:|
| Glint 源余弦 ≤ 0.004 | 0/43 | 16/141 |
| Glint 源余弦 > 0.004 | 6/44 | 30/192 |

表中分子为 M1 仍通过 1 对 1 验证的图数，分母为组内图数。全组 52 张通过，其中 16 张已满足 Glint 约束。剩余相似度与 M1 余弦的 Spearman 相关为 0.187，按其大小分为四组，最低、最高组的 TAR 分别为 6.67% 和 22.86%。相关性有限，需另做完整的生成与独立评测。

另将硬内脸区域全部填成该区原图均色，仍有 18.57% 通过。此项干预在内存完成，分布明显偏离正式生成图，只说明内脸以外仍可能有身份线索，不能当作 TAR 下限。脚本在算力机数据盘 `tmp/expression_privacy_by_teacher.py`，原始报告在项目 `outputs/reports/validation/cgan_expression_privacy_diagnostic_earlier/{results.json,values.npz}`，代理张量在 `cgan_expression_balance_paired_val/paired_predictions.npz`。

### 检查训练梯度

对 `expression_balance` 第 40 轮冻结权重，取同一批 CelebA-HQ 训练集前 96 张，CPU FP32、每批 16 张、关闭增强，不更新参数。用 Slerp 当前档的身份条件替代上式中的最终代理，考察超过该上限的部分。旧 CASIA 推远项仅在强档启用，统一上限为异图余弦的第 95 百分位 0.3510。

| α | 逐图上限的批均值中位数 | 旧项触发 | 逐图项触发 | 逐图项权重为 1 时的梯度范数中位数 |
|---:|---:|---:|---:|---:|
| 0.5 | 0.7236 | 0/96（关闭） | 0/96 | 0 |
| 1 | 0.0552 | 0/96 | 82/96 | 1.888 |

如果保持原来的权重 4，强档对应约 7.55，接近同批表情蒸馏项的 7.29。Glint、CASIA 目标对齐项和 AU 项分别为 5.23、5.69、5.66。以上只用于判断新项能否提供训练信号。中档没有触发仅适用于这批图与此检查点。脚本为数据盘 `tmp/expression_push_gradient.py`，原始报告在 `outputs/reports/validation/cgan_expression_balance_push_probe/gradients.json`。

## 生成器如何使用两路表情条件

对同一 `expression_balance` 权重，在 CelebA-HQ 训练划分前 192 张做强档干预。关闭增强，CPU FP32，每批 8 张。保持原图、几何、代理和强度不变，仅将指定条件向量在批内循环移动一位。对合成结果重算训练教师输出，统计其与原图的一致性。

| 输入变化 | ViT 保持原判 | LibreFace AU 误差 | CASIA 目标余弦 |
|---|---:|---:|---:|
| 正常 | 172/192 | 0.01766 | 0.9155 |
| 移动 AU | 159/192 | 0.06009 | 0.9102 |
| 移动 ViT 概率 | 89/192 | 0.01917 | 0.9134 |
| 同时移动 | 70/192 | 0.06310 | 0.9100 |

两张原图的 ViT 类别不同的 125 对中，正常输入有 5 张跟随移入类别，仅移动 ViT 概率后有 84 张跟随。两路输入均能影响成品，影响侧重不同。错配条件可能超出训练分布，该实验只能说明固定模型对输入的敏感性，不能据此推断移除某路后重训的收益或独立 ECR。脚本为数据盘 `tmp/expression_condition_shift.py`，报告在 `outputs/reports/validation/cgan_expression_balance_condition_probe/condition_transfer.json`。

## 逐图身份推远对照

画质组强档 Val 的五套 Macro-ECR 相对 v6 都有改善，非中性 ECR 提高 4.63 个百分点。但闭集身份 Top-1 提高 1.46 个百分点，配对 TAR 达到 21.89%，不满足隐私要求。保留画质组作起点，增加[单变量对照 expression_privacy](../../../configs/anonymizer/cgan_expression_privacy.yaml)。

唯一变动是将 `losses.push_mode` 从默认 `endpoint` 改为 `condition_cosine`。令 x 为原图身份特征，c 为当前 α 的 Slerp 条件，z 为成品的 CASIA 特征。对 α > 1e−6 的样本计算 `max(0, cos(z,x) − clip(cos(x,c), 0, 1))`，其余取零，按整批平均后乘原权重 4。上限停止梯度，截断负值避免要求负相关。与之前的端点平均相比，激活范围、上限和归一化均变化。CASIA 目标对齐、代理筛选、Glint、AU、ViT、眼口损失、五层判别器、训练轮数与选模规则不变。推理不增加计算或候选筛选。

继续使用前文的 ECR、TAR 主标准、相对首组的容限与交叉评测。该约束直接针对 CASIA，能否降低 M1 泄露取决于独立 Val 实测，测试集保持封闭。

## 对齐扰动与识别器差异

为判断画质组的身份泄露能否通过轻微调整训练对齐来解释，复用前述 420 张强档 Val 原图及成品，仅改变 Glint 的输入视图。原图和生成图应用同一变换。该子集有 78 张通过 M1 验证，比例 18.57%，完整 2,604 张上的正式 TAR 为 21.89%。

| Glint 输入 | 平均源余弦 | 与 M1 余弦的 Spearman 相关 |
|---|---:|---:|
| 默认对齐 | 0.0490 | 0.163 |
| 水平翻转 | 0.0515 | 0.168 |
| 按 112 像素坐标平移 (3, −2) | 0.0522 | 0.141 |
| 反向平移 | 0.0499 | 0.175 |
| 采样范围放宽 8% | 0.0564 | 0.155 |
| 上述五种余弦逐图平均 | 0.0518 | 0.163 |
| 默认对齐后高斯平滑，标准差 1 像素 | 0.0582 | 0.170 |

简单的视图平均未改善相关性，没有据此增加多视角编码开销。此处的相关性只反映两个识别器读数的关联，未测量重新训练时的数据增强效果。

脚本为数据盘 `tmp/expression_privacy_by_teacher.py`、`tmp/expression_view_probe.py`，报告在项目 `outputs/reports/validation/cgan_expression_privacy_diagnostic_expression_fidelity/`、`outputs/reports/validation/cgan_expression_fidelity_view_probe/`。第一项只读诊断启动于 `fe6b64a`，其 `code` 字段记录写出时的 `5d4d13a`。期间只同步新实验的训练配置、推远规则、检查和文档，未改动该组的成品、识别器或逐图预测。第二项在 `5d4d13a` 运行，复核原有预测和默认视图数值。

## 加强 Glint 的匿名约束

逐图推远组的内部强档 CASIA 余弦下降了 0.053，但 Glint 基本不动，Pins Val 的强档 TAR 20.24% 与 v6 的 20.08% 接近。中档 TAR 比 v6 高 4.99 个百分点。对应的内部中档 CASIA 推远触发率只有 4.33%，Glint 超限率为 27.87%。强档 Glint 超限率仍为 52.93%。据此在[Glint 对照](../../../configs/anonymizer/cgan_expression_glint.yaml)中集中改变第二套身份约束。

- 保留逐图 CASIA、眼口和 AU 设置、网络宽度与深度、训练和推理预算。将 `privacy_weight` 从 8 调到 16，增强匿名档 Glint 超限时的梯度。按前面的 AU 权重对照探针，强档范数约从 5.23 增至 10.47，接近该次诊断的总梯度 11.94。新模型实际梯度另受成品和违例比例影响。
- 将 `privacy_power` 从 2.5 调到 3.5，中档上限从 0.1801 降到 0.0920，接近 AU 权重对照内部中档均值 0.0999。强档上限仍为 0.004，零档仍只使用权重 2 的 Glint 恢复项。两项同时调整，无法分离强度与调度的贡献。
- 继续按同一主标准、首组容限和交叉评测判断。特别检查中档 TAR 是否仍高于 v6，以及较强身份约束会否抵消眼口监督的非中性收益或恶化 FID。
