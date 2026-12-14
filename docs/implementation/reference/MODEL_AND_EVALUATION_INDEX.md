# 模型与评测索引

更新至 2026-12-14。仓库保存实现、配置、测试和实验摘要。数据、权重及原始报告仅在 `autodl-face-homework-4080s:/root/autodl-tmp/facial-recog-homework`。下列远端路径均相对该项目根目录。主分支的 cGAN 选模与权重不变，新实验位于 `codex/m2-cgan-expression-scale`。ControlNet Val 基线与八档扫描位于 `codex/controlnet-val-dense`，没有重训。

后续六组轻量采样消融位于 `codex/controlnet-sampling-ablations`，继续复用同一 ControlNet 第 12 轮 best。`configs/anonymizer/controlnet_sampling_cfg4p5.yaml` 是单 strength=0.80 的整体 ECR 优先候选，未改变默认模型；没有新 checkpoint，实际生成须显式指定 `checkpoints/anonymizer/controlnet_v1/best`。

## 当前模型与用途

| 用途 | 配置 | 冻结权重 | best epoch | 定位 |
|---|---|---|---:|---|
| M1 scratch | `configs/face_id/scratch_r50.yaml` | `checkpoints/face_id/scratch_r50_antialias_v2/best.pt` | 69 | 正式联合隐私评测器 |
| M1 ImageNet | `configs/face_id/pretrained_r50_imagenet.yaml` | `checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2/best.pt` | 23 | 预训练对照；不替换联合评测器 |
| M3 scratch | `configs/fer/scratch_r18_cbam.yaml` | `checkpoints/fer/scratch_r18_cbam_regularized_v2/best.pt` | 49 | 正式联合表情评测器 |
| M3 ImageNet | `configs/fer/pretrained_r34_imagenet.yaml` | `checkpoints/fer/pretrained_r34_imagenet_v1/best.pt` | 39 | 独立 FER 对照及 cGAN 双评测器补充验证；不更换既有联合口径 |
| M2 单帧代理迁移 | `scripts/portrait_val/` 下的 `run.sh`、`run384.sh`、`run_adaptive384.sh` | LivePortrait、v2 代理、双辅助身份、独立 ViT 和 LibreFace | 无训练 | [Pins Val 50 张试跑与 384 张复核](../results/M2_PORTRAIT_VAL.md)，整体肖像 |
| M2 固定代理动作校正 | `scripts/portrait_val/run_motion384.sh` | 同一套 LivePortrait、512 张 Train 参考、LibreFace 与原身份筛选 | 无训练 | [Pins Val 384 张同代理比较](../results/M2_PORTRAIT_MOTION.md) |
| M2 GeoAnon v2 | `configs/anonymizer/geoanon_v2.yaml` | 首版冻结组件、buffalo_s、genderage、64 个合成代理 | 无训练 | [50 张配对结果](../results/M2_GEOANON_V2_RESULTS.md)，保留 v1 全量基线 |
| M2 GeoAnon v1 | `configs/anonymizer/geoanon_v1.yaml` | Face-Adapter、StyleGAN2-FFHQ、SD 1.5、VAE | 无训练 | 独立完整身份替换后端，见[首版结果](../results/M2_GEOANON_RESULTS.md) |
| M2 cGAN v6 | `configs/anonymizer/cgan_alpha_v6_contour_decay.yaml` | `checkpoints/anonymizer/cgan_alpha_v6_contour_decay/best.pt` | 21 | 当前 AU/表情主结果，保留隐私代价说明 |
| M2 ControlNet | `configs/anonymizer/controlnet_v1.yaml` | `checkpoints/anonymizer/controlnet_v1/best/` | 12 | 扩散路线；0.75 展示点，0.80 为 Val 近似 TAR 对照点 |

M1/M3 表中的 Val 是各自训练时的选模记录，独立 Test 报告路径在 [STATUS](../STATUS.md#当前冻结基线)。本次 cGAN Val 补齐没有新增 M1/M3 独立 Val 报告。

## 外部表情评测器

独立分支 `codex/m3-external-evaluators` 使用 `configs/eval/external_val.yaml`。三套外部权重为 EmotiEffLib enet_b2_7、POSTER++ AffectNet-7、Py-Feat v28；与冻结 R18/R34 同图配对。Py-Feat 同时提供 20 AU 激活概率和 valence/arousal。源版本、依赖、SHA256、模型文件名和数据盘位置见[外部资产登记](EXTERNAL_DEPENDENCIES.yaml)，评测口径与可复现结果见[五模型 Val 报告](../results/M3_EXTERNAL_VAL_RESULTS.md)。

## cGAN 实验登记

下表“目录名”同时用于 `configs/anonymizer/<目录名>.yaml` 和远端 `checkpoints/anonymizer/<目录名>/`。各目录保留 `best.pt`、`last.pt`、`history.json`。v4 至结构/RGB 分离组的训练均为 30 轮，表情引导扩容系列均为 40 轮。训练总损失随实验定义不同，不能直接跨行比较。

| 实验 | 目录名 | best epoch | 保留理由与结论 |
|---|---|---:|---|
| v3 | `cgan_alpha_v3_ada_statfix` | 26 | 修复 ADA 统计，性能基本持平；CLI 历史默认 |
| v4 | `cgan_alpha_v4_au` | 26 | AU 监督有效，但身份泄露增加 |
| v5 | `cgan_alpha_v5_au_conditioned` | 21 | AU 条件与统一验证，效用/隐私仍有取舍 |
| **v6** | `cgan_alpha_v6_contour_decay` | **21** | **当前主结果**；轮廓衰减改善 AU/整体 ECR |
| v7 | `cgan_alpha_v7_spatial_au` | 20 | 空间 AU 消融，未改善 AU/整体 ECR |
| v8 | `cgan_alpha_v8_capacity64` | 22 | 扩容改善部分 Macro-ECR，未全面提升 |
| 完整 RGB | `cgan_full_rgb_input` | 21 | 自重建改善，匿名档身份泄露明显 |
| 内脸跳接门控 | `cgan_full_rgb_gated_skips` | 15 | 强匿名隐私改善但表情损失，中间档仍复制身份 |
| 结构/RGB 分离 | `cgan_structure_rgb_bottleneck` | 30 | 路径、损失、选模定义修复；性能仍未全面优于 v6 |
| 表情引导扩容 | `cgan_expression_scale` | 40 | 残差解码、三通道轮廓、ViT 和 Glint，强档隐私与 ECR 提升，FID 上升 |
| AU 权重对照 | `cgan_expression_balance` | 40 | AU 权重 24，Val 主 ECR、隐私、五套 Macro-ECR 及独立 AU 均好于 v6 |
| 眼口结构和判别器扩容 | `cgan_expression_fidelity` | 40 | Val 强档非中性 ECR 和 FID 有改善，TAR 和身份 Top-1 上升 |
| 逐图身份推远 | `cgan_expression_privacy` | 40 | Val 强档五套 ECR 提高，TAR 与 v6 持平，中档泄露增加 |
| Glint 加权 | `cgan_expression_glint` | 40 | Val 强档 ECR 55.68%，中档与强档 TAR 与 v6 基本持平 |
| 对抗权重对照 | `cgan_expression_adversarial` | 40 | Val 强档 ECR 56.95%，非中性 ECR 60.44%，TAR 降幅的区间跨零 |
| 眼口纹理损失消融 | `cgan_expression_contour` | 40 | 保留轮廓条件，中档 TAR 48.77%，强档 ECR 54.34%、TAR 16.13%，强档 TAR 略超相对首组的容限 |
| 判别器深度对照 | `cgan_expression_deep_discriminator` | 40 | 在 M2 工作树仅将 AU 权重组的 PatchGAN 改为五层，强档 ECR 57.14%、TAR 17.93%、FID 49.868 |

结构/RGB 和表情引导扩容系列采用 `non_adv_total` 选 best，其余上表模型沿用各自原始 `total` 规则。结构/RGB 的 best/last 同为 epoch 30，文件状态各自保留。v1/v2 与旧 P0–P3 使用错误 ADA 统计，属于 legacy。历史实测数据和修复分析见[结果索引](../README.md#实验结果)。

## 三种验证边界

| 集合 / 口径 | 数量 | 用途 | 不能替代的结论 |
|---|---:|---|---|
| CelebA-HQ 内部 Val | 1,500 张×三档 | cGAN 原选模、source/target cosine、训练教师 AU | Pins 的隐私与独立 FER 一致性 |
| Pins Val 共同子集 | 2,604 / 2,616 张，105 身份 | 本轮联合、AU、FID、再检测；12 张无几何 | 独立 Test；FAR 阈值也由该 Val 标定 |
| Pins Test 共同子集 | 2,585 / 2,591 张，105 身份 | 冻结 M1/M3 的正式外部比较；6 张无几何 | 未触碰测试集或训练种子稳健性；历史 Test 已多次分析 |

Pins 正式 M2 比较统一使用缓存 256×256 canvas、内脸 mask 和对应坐标。内部 source/target cosine 来自 CASIA 辅助编码器，Glint 源余弦单列。Pins 主评测的配对 cosine/TAR 来自 scratch M1。AU 是冻结 LibreFace 一致性，ECR/Macro-ECR 是冻结 M3 预测一致性；没有 Pins 人工表情真值。

## 当前正式报告入口

| 结果 | 配置 / 入口 | 远端报告 |
|---|---|---|
| 传统 8 档 Test | `configs/eval/joint_pareto.yaml` | `outputs/reports/joint/m2_core0_scratch_canvas256_v2.json` |
| v6 best Test 主结果 | `configs/eval/joint_cgan_v6_best_structure_rgb_comparison.yaml` | `outputs/reports/joint/m2_core1_cgan_v6_best_structure_rgb_comparison.json` |
| 四检查点配对 Test | `scripts/eval/compare_cgan_structure_rgb.py` | `outputs/reports/validation/cgan_structure_rgb_bottleneck_paired/` |
| 四检查点 Pins Val 联合 | `configs/eval/joint_val_{v6_best,v6_last,structure_rgb_best,structure_rgb_last}.yaml` | `outputs/reports/val/joint/<label>.json` |
| 十二组 Val 质量 | `configs/eval/quality_cgan_val.yaml` | `outputs/reports/val/quality/cgan.json` |
| 完整 Val 审计与汇总 | `scripts/eval/audit_cgan_val.py` | `outputs/reports/val/cgan_completion.json` |
| [表情引导扩容的三档配对](../results/M2_CGAN_EXPRESSION_SCALE_RESULTS.md) | `scripts/eval/cgan_expression_scale.py` 与 `scripts/eval/external/cgan_expression_scale.py` | `outputs/reports/validation/cgan_{expression_scale,expression_balance,expression_fidelity,expression_privacy,expression_glint,expression_adversarial,expression_contour,expression_deep_discriminator}_paired_val/` |
| [四组 cGAN 视觉伪影诊断](../results/M2_CGAN_VISUAL_ARTIFACTS.md) | [离线图册](../results/M2_CGAN_VISUAL_ARTIFACTS.html)与[算力机查看方法](../REMOTE_RUNBOOK.md#cgan-视觉伪影诊断) | M2 工作树的 `outputs/reports/diagnostics/cgan_artifacts_6fc3c56_seed42/` |
| cGAN 双 M3 同图 Test / Val | `scripts/eval/compare_cgan_m3_evaluators.py`；`configs/eval/joint_cgan_{v6_best,structure_rgb_best}_{test,val}_m3_pretrained.yaml` | `outputs/reports/validation/cgan_m3_evaluator_comparison/`（逐图概率、双评测器报告及完成审计） |
| ControlNet Test | `configs/eval/joint_controlnet_v1.yaml` | `outputs/reports/joint/m2_core2_controlnet_v1.json` |
| ControlNet 质量与延迟 | `configs/eval/quality_controlnet_v1.yaml`，`fr-benchmark-controlnet` | `outputs/reports/quality/m2_core2_controlnet_v1{,_latency}.json` |
| ControlNet Pins Val 五档基线 | `configs/eval/{joint,quality}_controlnet_val_baseline.yaml` | `outputs/reports/val/controlnet_v1/baseline/` |
| ControlNet Pins Val 0.60～0.95 八档 | `configs/eval/{joint,quality}_controlnet_val_dense_band.yaml` | `outputs/reports/val/controlnet_v1/dense_band/` |
| ControlNet Val AU / 完成审计 | `python -m facial_recog.cli.eval_au`、`scripts/eval/audit_controlnet_val.py` | 上述两个目录的 `au.{json,npz}`、`completion.json` |
| ControlNet 六组采样消融 | `scripts/eval/run_controlnet_sampling.sh`，`configs/eval/{joint_controlnet_sampling_*,quality_controlnet_sampling}.yaml` | `outputs/reports/val/controlnet_sampling/`（各组联合/AU、统一质量与完成审计） |

尖括号和花括号用于列举路径变体，不是要求原样传给 CLI。具体数值见 [v6 训练与 Test](../results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)、[结构/RGB Test 对照](../results/M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md)、[完整 cGAN Val](../results/M2_CGAN_VAL_RESULTS.md)、[ControlNet Test](../results/M2_CORE2_RESULTS.md)与 [ControlNet Val / 稠密扫描](../results/M2_CONTROLNET_VAL_RESULTS.md)。ControlNet 八档质量、逐 AU 和审计均已完成；没有新增稠密 Test。cGAN 的 FID/再检测本轮只补齐 v6 和结构/RGB 的 Pins Val，不能据此标记其他实验或其 Test 质量已完成。

最新[ControlNet 采样消融](../results/M2_CONTROLNET_SAMPLING_RESULTS.md)已完成：P1+N1/CFG=4.5 改善整体 ECR/AU/FID，但 Macro-ECR 和部分小类别保持变差；控制提前结束不佳，颜色对齐收益较小。各组均为单点，不能替代旧八点单调性结果。

## 复现与保留规则

预训练 M3 的 cGAN 验证位于 `codex/cgan-m3-evaluator-validation`，只读取已有三档 PNG，未生成或训练。它是整套 M3（结构、预训练、原生输入尺寸）替换的敏感性分析；详细数字与解释见[双 M3 结果](../results/M2_CGAN_M3_EVALUATOR_RESULTS.md)。不得把两套评测器的 ECR 混在一条正式比较曲线上，或按分数高低择优报告。

主结果推理必须显式传 v6 配置和对应 checkpoint；CLI 默认 v3 仅为历史兼容，不表示当前推荐。完整 RGB、门控、空间 AU 与结构分离具有不同条件合同，不能只替换权重文件而沿用另一份 YAML。v6 引用的 `cgan_alpha_v1/auxiliary_calibration.pt` 是共享的冻结身份校准资产，不能误换成另一组代理中心。

只查看已完成结果时读取上述 JSON。重新生成或评测使用新目录及相应严格配置，见[当前 v6 复现流程](../REMOTE_RUNBOOK.md#当前-v6-冻结权重复现)。cGAN 新训练已停止；历史训练命令用于追溯，不是自动执行计划。提案 PDF / TeX 保持未提交；源代码合并不包含任何训练数据、权重或原始评测产物。
