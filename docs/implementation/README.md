# 实施文档索引

`main` 已整合 cGAN 的已验证实现、各实验配置与结果记录。当前 cGAN 主结果为 v6 best；后续模型保留为显式选择的实验，cGAN 迭代已结束。旧文档中的后续建议属于当时的研究背景，不代表正在运行的任务。

## 当前工作入口

- [`STATUS.md`](STATUS.md)：当前实现范围、已验证结果、限制和后续顺序。
- [`PROCESS_LOG.md`](PROCESS_LOG.md)：按阶段追加的实施过程与处理结论。
- [`REMOTE_RUNBOOK.md`](REMOTE_RUNBOOK.md)：远端环境、常用命令和产物位置。
- [模型与评测索引](reference/MODEL_AND_EVALUATION_INDEX.md)：推荐模型、实验对照、配置/权重/报告映射，以及内部 Val、Pins Val/Test 的边界。

## 实验结果

- [ANONTOKYO D++](results/M2_LIVEPORTRAIT_DPP.md)记录全量去重训练、教师分歧、可微眼口动作反馈和分阶段选图，附 [19 列交互复核](results/M2_LIVEPORTRAIT_DPP.html)和 [D++ 复现与受控导出](REMOTE_RUNBOOK.md#anontokyo-dpp)。
- [HyperSwap E0 同代理小样](results/M2_HYPERSWAP_E0.md)分开报告历史随机 32 张和诊断 20 张，含五例复查、眼镜失败、输入回读与[离线盲看流程](REMOTE_RUNBOOK.md#hyperswap-e0)。人评待评。
- [LivePortrait-Anon 跨身份表情迁移](results/M2_LIVEPORTRAIT_ANON.md)记录 B+ 扩展覆盖、D 的 45 维残差训练、D+ 的独立选图与等预算对照、[补集 2,220 张复核](results/M2_LIVEPORTRAIT_ANON.md#剩余-2220-张的独立复核)、[离线图册](results/M2_LIVEPORTRAIT_ANON.md#三套图册的本地入口)与[复现命令](REMOTE_RUNBOOK.md#liveportrait-anon)。
- [M3 可靠性与 LivePortrait 表情保持](results/M3_RELIABILITY.md)分开检查 FER 准确率、Pins 原判稳定性、同图跨模型差异和候选损失，附逐类汇总、[AI 辅助盲评](results/M3_RELIABILITY.md#ai-辅助盲评)、[单人人工标注参考](results/M3_RELIABILITY.md#单人人工标注参考)和[复测命令](REMOTE_RUNBOOK.md#冻结-m3-可靠性诊断)。
- [LivePortrait-guided GeoAnon（方案 C）](results/M2_LIVEPORTRAIT_GUIDED_GEOANON.md)比较整幅 C+、直接回贴、同代理空外观与动态外观，记录配对区间、原场景失败案例和离线图册。
- [LivePortrait Direct Composite（B）](results/M2_PORTRAIT_DIRECT.md)比较整幅 C+ 与直接回贴原场景的身份泄露、表情一致率、遮挡保留和耗时。
- [同预算 LivePortrait 与 SimSwap 对照](results/M2_PORTRAIT_SWAP.md)记录固定四槽混合、隐私代价、104 张难例归因与离线盲评。
- [LivePortrait C+ 约束求解](results/M2_PORTRAIT_CPLUS.md)在同一批 384 张上核对线性预测、回退前后 AU、分区几何与正式评测。
- [LivePortrait 固定代理后的表情校正](results/M2_PORTRAIT_MOTION.md)比较同一代理的初稿、低动作参考偏移和实测响应校正，包含 AU 回退、原四个初稿均失配样本分析及[六方向控制与限幅诊断](results/M2_PORTRAIT_MOTION.md#六方向控制与限幅诊断)。
- [单帧代理表情迁移](results/M2_PORTRAIT_VAL.md)覆盖 LivePortrait 的 50 张四组诊断、受约束上界、[384 张两组分层复核](results/M2_PORTRAIT_VAL.md#384-张分层复核)和[自适应选择器实验](results/M2_PORTRAIT_VAL.md#自适应选择器复核)。
- [GeoAnon 首版结果](results/M2_GEOANON_RESULTS.md)、[v2 代理选择配对结果](results/M2_GEOANON_V2_RESULTS.md)、[三例表情逐阶段诊断与第 1 行外观对照](results/M2_GEOANON_EXPRESSION_DIAGNOSTIC.md)与[代理、融合和评测协议](decisions/M2_GEOANON_PROTOCOL.md)。

- [Pins Val 五套表情评测器复评](results/M3_EXTERNAL_VAL_RESULTS.md)，含[模型与指标协议](decisions/M3_EXTERNAL_EVALUATION.md)及[后续人工标签数据选择](reference/M3_EXTERNAL_DATASETS.md)。

- [cGAN 双 M3 评测器验证](results/M2_CGAN_M3_EVALUATOR_RESULTS.md)：固定 v6 / 结构-RGB 的 Test、Val 三档 PNG，对照 scratch 与预训练 M3；保留旧口径，单列评测器敏感性。

- [ControlNet 分器官 512 实验](results/M2_CONTROLNET_ORGANS512_RESULTS.md)，五套 Macro-ECR 提高，身份 TAR 增加 20.97 个百分点；含全量 0.8 配对差区间与 384 张高强度五组对照。
- [ControlNet Pins Val 与稠密扫描](results/M2_CONTROLNET_VAL_RESULTS.md)：已完成五档基线及 0.60～0.95、步长 0.05 的八档联合、AU、FID、再检测；包含与 cGAN v6 的近似隐私对照和逐 AU 差异。
- [ControlNet 轻量采样消融](results/M2_CONTROLNET_SAMPLING_RESULTS.md)：六组已完成；P1+N1/CFG=4.5 改善整体 ECR/AU，但小类别保持下降；控制提前结束不佳，颜色对齐收益较小。

- [cGAN Val 补齐结果](results/M2_CGAN_VAL_RESULTS.md)：已完成 v6 与结构/RGB best/last 的内部 Val、Pins Val 联合、AU、FID 和再检测；无新训练，冻结资产审计通过。

- [结构跳接与 RGB 深层分离结果](results/M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md)：完成连续 push、非对抗选模和三轮门禁；自重建改善，中间档隐私退步，强匿名 ECR 基本持平。

- [内脸跳接门控验证与结果](results/M2_CORE1_GATED_SKIPS_RESULTS.md)：完整 RGB 基础上的跳接门控单变量实验：强匿名隐私更强，但表情退步、中间档仍泄露。

- [`results/M2_CORE1_FULL_RGB_INPUT_RESULTS.md`](results/M2_CORE1_FULL_RGB_INPUT_RESULTS.md)：完整 RGB 输入单变量实验及与遮挡输入基线的比较。

- [`results/M2_CORE1_V1_ANALYSIS.md`](results/M2_CORE1_V1_ANALYSIS.md)：legacy v1 的收敛、端点偏差与初次验收；含错误 ADA 统计，不作当前主结果。
- [`results/M2_CORE1_P0_P3_RESULTS.md`](results/M2_CORE1_P0_P3_RESULTS.md)：历史质量/延迟、稠密 alpha 和旧 ADA 消融；P3 策略排序已失效。
- [`results/M2_CORE1_V3_ADA_RESULTS.md`](results/M2_CORE1_V3_ADA_RESULTS.md)：修复 ADA 后的 v3 重训、三档评测及 v2 对比。
- [`results/M2_CORE1_V4_AU_RESULTS.md`](results/M2_CORE1_V4_AU_RESULTS.md)：v4 连续 AU 保持损失的训练、三档联合评测及 AU 改善与隐私代价。
- [`results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md`](results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md)：v5 训练验收，以及同代理配对的 v4/v5 三点 AU 保持、隐私与表情评测。
- [`results/M2_CORE1_V5_CHECKPOINT_COMPARISON.md`](results/M2_CORE1_V5_CHECKPOINT_COMPARISON.md)：v5 best/last 的选模分解、同代理三点比较与 best 重放核验。
- [`results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md`](results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)：当前主结果的训练、best/last 核验、同代理 Test 与新增 Val 结果入口。
- [`results/M2_CORE1_V7_SPATIAL_AU_RESULTS.md`](results/M2_CORE1_V7_SPATIAL_AU_RESULTS.md)：v7 空间 AU 调制、零区域边界修复及 v6/v7 四检查点评测；AU/整体 ECR 未改善，last 有部分隐私收益。
- [`results/M2_CORE1_V8_CAPACITY_RESULTS.md`](results/M2_CORE1_V8_CAPACITY_RESULTS.md)：v8 扩容及 v6/v8 四检查点评测：AU 基本持平，Macro-ECR 改善，隐私未同步提升。
- [`results/M2_CORE2_RESULTS.md`](results/M2_CORE2_RESULTS.md)：ControlNet 的训练、五档联合指标、质量、延迟与失败模式。

## 设计与修复决策

- [ControlNet Val 与扫描协议](decisions/M2_CONTROLNET_VAL_PROTOCOL.md)：先五档基线验收，再扫描 0.60～0.95 八档，冻结资产与同口径比较边界。
- [ControlNet 采样消融协议](decisions/M2_CONTROLNET_SAMPLING_ABLATIONS.md)：固定 0.80 的六组顺序对照，保持模型、数据和随机种子。

- [cGAN Val 评测口径](decisions/M2_CGAN_VAL_PROTOCOL.md)：两类 Val、冻结资产与集合隔离。

- [结构跳接与 RGB 深层分离方案](decisions/M2_CORE1_STRUCTURE_RGB_BOTTLENECK.md)：结构跳接不门控，完整 RGB 仅进入 bottleneck。

- [完整 RGB 与内脸跳接门控设计](decisions/M2_CORE1_GATED_SKIPS.md)：保留完整深层输入，按 alpha 衰减内脸跳接。

- [`decisions/M2_CORE1_FULL_RGB_INPUT.md`](decisions/M2_CORE1_FULL_RGB_INPUT.md)：恢复原始内脸输入、checkpoint 输入合同及单变量评测边界。

- [`decisions/ADA_STATISTIC_FIX.md`](decisions/ADA_STATISTIC_FIX.md)：ADA `0.6` 统计定义错误、修复边界与重训要求。
- [`decisions/M2_CORE1_AU_PRESERVATION.md`](decisions/M2_CORE1_AU_PRESERVATION.md)：冻结 RepVGG 教师、原始 AU 尺度、可微裁剪与首轮权重。
- [`decisions/M2_CORE1_AU_CONDITIONING.md`](decisions/M2_CORE1_AU_CONDITIONING.md)：v5 条件分支、轮廓监督范围、路径代理与全 alpha 验证协议。
- [`decisions/M2_CORE1_CONTOUR_DECAY.md`](decisions/M2_CORE1_CONTOUR_DECAY.md)：v6 12→3 平滑权重、逐图归一化与 v5 比较边界。
- [`decisions/M2_CORE1_SPATIAL_AU.md`](decisions/M2_CORE1_SPATIAL_AU.md)：身份全局 AdaIN 与 AU 三区域解码调制、几何及零区域合同。
- [`decisions/M2_CORE1_CAPACITY.md`](decisions/M2_CORE1_CAPACITY.md)：v8 仅扩大生成器的控制变量与比较边界。
- [`decisions/M2_CORE2_ROUTE.md`](decisions/M2_CORE2_ROUTE.md)：M2-Core-2 路线选择与对比边界。

## 参考与历史

- [`reference/EXTERNAL_DEPENDENCIES.yaml`](reference/EXTERNAL_DEPENDENCIES.yaml)：外部模型和依赖资产登记；不是运行时配置。
- [`archive/STATUS_2026-12-02.md`](archive/STATUS_2026-12-02.md)：早期状态快照，仅用于追溯。

日常接续工作先看最新状态和远端备忘；需要了解决策背景时看过程简记，需要核对精确指标时以远端 `outputs/reports/` 中的 JSON 报告为准。
