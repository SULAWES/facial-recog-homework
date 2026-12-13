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

| 区域 | 原图 | v6 | v8 | 首组 |
|---|---:|---:|---:|---:|
| 眉 | 20.092 | 13.645 | 14.149 | 10.595 |
| 眼 | 23.555 | 15.527 | 15.092 | 13.386 |
| 口 | 19.695 | 14.360 | 14.160 | 12.070 |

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
