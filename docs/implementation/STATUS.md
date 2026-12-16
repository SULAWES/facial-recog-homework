# 实施状态（更新至 2026-12-16）

本页是技术方案 v2 的当前执行快照。精确实验数字以远端 JSON 报告为准；Git 只保存源码、配置和文档，不保存数据、匿名图或 checkpoint。

`main` 已合入完整 cGAN 分支（合并提交 `3e68e55`）。当前 cGAN 主结果为 v6 best epoch 21；后续架构保留为可复现实验，cGAN 迭代已结束。配置、权重和各类报告的对应关系见[模型与评测索引](reference/MODEL_AND_EVALUATION_INDEX.md)。原训练提交与权重不随合并变化，提案 PDF / TeX 保持未提交。

## 总体进度

| 工作项 | 状态 | 当前结论 |
|---|---|---|
| 主分支整合 | 已合并 | 保留全部实验提交、配置与测试，v6 为主结果；首页和复现入口统一，实验负结果保留 |
| M2 ANONTOKYO D++ | 两套全量训练，19 列同口径复核 | 2,604 张已揭晓的 Val 上，[FixedLegacy](results/M2_LIVEPORTRAIT_DPP.md) 固定 TAR 16.55%、主 ECR 62.40%、同图三项 52.65%。三项相对 D+ 净增 41 张，中性增加 44 张。Union 固定 TAR 16.09%。ScoutOld 固定 TAR 为 16.82%，[随机 128 张实测](results/M2_LIVEPORTRAIT_DPP.md#dpp-clock)平均 0.934 秒，同人代理复用升至 13.24%。[交互对照](results/M2_LIVEPORTRAIT_DPP.html) |
| M2 HyperSwap E0 | 同代理 52 张已封存，人评待评 | [随机 32 张](results/M2_HYPERSWAP_E0.md)中 D+ 与 E0 主 ECR 同为 14/32，固定验证通过由 5 张增至 13 张，三项成功由 11 张降至 6 张。另 20 张只作诊断。未扩大到 384 张。 |
| M3 可靠性 | 自动诊断与 AI 揭盲已完成，另有一份[单人人工标注参考](results/M3_RELIABILITY.md#单人人工标注参考)，尚无多人共识 | 同一批 A 的五模型 ECR 为 44.90%–75.05%，Macro-ECR 为 35.85%–47.91%。三项轻扰动下原判稳定的样本占加权失配的 78.61%。[AI 辅助盲评](results/M3_RELIABILITY.md#ai-辅助盲评)有 39/70 对双端共识。scratch 改判而 AI 保持的 14 对中，13 对已在原图上分歧。正式指标未改。[逐类结果](results/M3_RELIABILITY.md) |
| M2 LivePortrait-Anon | 完成 B+、D、D+ 与剩余 Val 复核 | 强匿名 D+ 在 2,220 张补集的 Top-1 为 3.15%，固定 TAR 17.16%，主 ECR 62.61%，Macro 42.61%。七项基本目标的点估计达标，三个区间跨线。[实验与图册](results/M2_LIVEPORTRAIT_ANON.md) |
| M2 LivePortrait 引导 GeoAnon | 384 对已封存并评测，停止扩展 | C1 Top-1 3.38%、固定 TAR 12.62% 达标。主 ECR 53.52%、Macro-ECR 31.30% 未达标。同代理下主 ECR 仅增加 0.10 个百分点，救回和丢失各 29 张。[四组结果与视觉检查](results/M2_LIVEPORTRAIT_GUIDED_GEOANON.md) |
| M2 LivePortrait 直接回贴 | 已完成分层 Pins Val 384 张 | B 加权 Top-1 为 7.77%，通过点估计门槛。固定对齐 TAR 从 5.45% 升至 29.66%，主 ECR 从 58.94% 变为 58.36%。保留整幅 C+ 作为本次对照中匿名性更强的方案。[配对结果与视觉检查](results/M2_PORTRAIT_DIRECT.md) |
| M2 同预算局部换脸 | 已完成 Pins Val 384 张五组，保留 A | SimSwap 四选一主 ECR 68.98%，Top-1 27.09% 未达标。Mix4 只选中 15 张 S，主 ECR 52.60%，低于 A 的 57.12%。盲评页已生成，未收集人工答卷。[配对结果与诊断](results/M2_PORTRAIT_SWAP.md) |
| M2 固定上限 C+ | 已完成 Pins Val 384 张，保留 A，停止扩大 | C+ 相对 C 的成品辅助 AU 残差能量降幅增加 12.34 个百分点，独立 AU 误差基本持平。主 ECR 提高 1.47 个百分点，95% 区间 [−0.49, +3.42]。非中性净减 1 张。[配对实测](results/M2_PORTRAIT_CPLUS.md) |
| M2 固定代理动作校正 | 已完成 Pins Val 384 张及响应诊断，未扩量 | A / B / C 主 ECR 为 57.12% / 56.74% / 57.47%。C 救回历史 104 张中的 4 张。有效自由度中位数 3.46，眉眼 AU 改善未转化为几何收益。[实测](results/M2_PORTRAIT_MOTION.md)与[诊断](results/M2_PORTRAIT_MOTION.md#六方向控制与限幅诊断) |
| M2 单帧代理表情迁移 | 已完成 50 张试跑、384 张双组与自适应复核 | 整幅合成，分层加权主 ECR 为第一初稿 49.86%、原四选一 56.25%、自适应 54.35%。自适应减少中性输出，未提升非中性保持率。保留原四选一作对照，未跑完整 Val 或 Test。[诊断与结果](results/M2_PORTRAIT_VAL.md#自适应选择器复核) |
| M2 GeoAnon v2 | 已完成 50 张配对，未扩大实验 | 64 人新库随机 / 相容性选择的平均 ECR 为 58.0% / 55.2%，M1 TAR 为 22% / 20%。相容性选择在第 1 行减轻了眉头漂移，整体未获明确收益，且两组都比同子集 v1 更易通过身份验证。[结果与失败分析](results/M2_GEOANON_V2_RESULTS.md) |
| M2 GeoAnon v1 | 10 图、50 图与完整 Val 验收完成 | null 生成 2,604/2,604 张，冻结 M1 TAR 15.02%，再检测 2,599 张、条件 TAR 13.35%。身份保留低于两条历史基线，AU 误差更高，五套 Macro-ECR 更低。三例[表情诊断](results/M2_GEOANON_EXPRESSION_DIAGNOSTIC.md)显示闭嘴和张嘴可保留，内眉上抬可在扩散阶段明显放大。第 1 行相容代理减轻抬眉；官方目标外观改善 AU，同时恢复了 M1 对原身份的验证。donor 已评 50 张。[分阶段结果](results/M2_GEOANON_RESULTS.md) |
| M2 cGAN Val 补齐 | 已完成并通过审计 | v6 与结构/RGB best/last：2,604 张×三档，联合/AU/FID/再检测齐全；168 份冻结资产不变，无新训练 |
| M3 外部表情效用评测 | 五模型 FER Test、Pins Val 原图与 24 组匿名结果已验收 | 近似等隐私时原始 ControlNet 与 v6 的排序随评测器变化；CFG4.5 总体 ECR 的改善可复现，宏平均和强档 AU 仍依赖口径。[结果及区间](results/M3_EXTERNAL_VAL_RESULTS.md) |
| cGAN 预训练 M3 验证 | 已完成同图 Test / Val 对照 | 两个 cGAN×两个集合×三档的 ECR 均下降；v6 Test alpha=1 从 48.12% 到 38.68%，保留 scratch 主口径及双评测器补充结果 |
| M2-Core-1 结构/RGB 分离 | 训练与配对评测完成 | best/last=30；alpha=0 Top-1 53.77%，alpha=0.5 TAR 73.38%（v6 53.31%），alpha=1 ECR 47.93%；自重建改善但中间档隐私退步，不替换 v6 |
| M2-Core-1 完整 RGB 输入 | 训练与配对评测完成 | alpha=0 Top-1 84.80%；alpha=1 ECR 54.12%、TAR 41.04%，身份泄露增加；保留实验，不替换 v6 |
| M2-Core-1 内脸跳接门控 | 训练与配对评测完成 | best 15 / last 30；alpha=1 TAR 10.56%、ECR 32.57%，alpha=0.5 TAR 100%；隐私更强但表情退步，不默认替换 |
| 数据划分与几何缓存 | 已完成 | 三数据集固定划分；Pins/CelebA-HQ 几何缓存可恢复生成 |
| M1-Core-1 scratch | 已完成 | 抗混叠链路重训并完成 Pins Test 独立评测 |
| M1 预训练微调对照 | 已修复并重训 | 仅冻结预训练 ResNet；随机投影和 ArcFace head 从首轮以 head LR 训练 |
| M2-Core-0 传统基线 | 已按规范画布重跑 | 8 档共 20,680 张，全部为 256×256 且使用缓存内脸掩码 |
| M2-Core-1 条件 GAN | ADA 修复后已重训 | v3 30 轮完成；正确统计下 ADA 最终 0.5737，三点指标与旧 v2 基本持平 |
| M2-Core-1 AU 保持 | v4 训练与三点评测完成 | best epoch 26；alpha=1 同教师 AU 误差下降 27.96%、ECR +1.70 pp，但 Top-1 +1.24 pp、配对 TAR +5.69 pp，存在隐私代价 |
| M2-Core-1 独立 AU 条件 | v5 训练与同代理三点评测完成 | best epoch 21；三档 AU 误差下降 18.18%/27.67%/28.31%，但 alpha=0.5 隐私变差，alpha=1 ECR 略降、逐样本单调性退步 |
| M2-Core-1 轮廓平滑衰减 | v6 训练与四检查点同代理三点评测完成 | best epoch 21、last epoch 30；中低档 AU、整体 ECR 与单调性改善，强匿名端 AU 持平，匿名档 TAR 上升；不是全面升级 |
| M2-Core-1 AU 空间调制 | v7 训练及四检查点配对评测完成 | best epoch 20 / last 30；两组对照的 AU 与整体 ECR 未改善，last 有部分隐私收益；保留 v6 best 为 AU/表情主结果 |
| M2-Core-1 生成器扩容 | v8 训练及四检查点配对评测完成 | best epoch 22 / last 30；AU 基本持平，整体 ECR 变化小，Macro-ECR 改善，隐私未同步提升；不默认替换 v6 |
| M2 ControlNet 分器官 512 | 三轮微调与 Val 配对评测已完成 | 第 3 轮 best，五套 Macro-ECR 上升 7.10～14.71 个百分点，TAR 52.46%→73.43%，身份保留增加。384 张分层子集的 0.95 TAR 为 51.14%（256 基线 53.12%），五套 Macro-ECR 均提高。[全量与子集结果](results/M2_CONTROLNET_ORGANS512_RESULTS.md) |
| M2-Core-2 | 已完成 | SD v1.5 + ControlNet 完成五档 Test、Pins Val 基线/AU 与 0.60～0.95 八档扫描；保留 0.75 展示点 |
| M3-Core-1 scratch | 已完成 | 正则化与早停版重训并完成官方 Test 评测 |
| M3 预训练微调对照 | 已完成 | ImageNet ResNet-34，112×112 单通道适配并全量微调 |
| 联合隐私—效用评测 | 已重新运行 | M2-Core-0 与 M2-Core-1 均使用冻结 M1/M3 和 256×256 geometry canvas |

## 已验证的数据与缓存

| 数据集 | Train | Val | Test | 几何缓存 |
|---|---:|---:|---:|---:|
| Pins | 12,327 | 2,616 | 2,591 | 17,469/17,534；65 张未检出 |
| CelebA-HQ | 27,000 | — | 3,000 | 29,929/30,000；71 张未检出 |
| FER-2013 | 25,838 | 2,871 | 7,178 | 不适用 |

Pins 的 Test 中有 2,585 张具备几何缓存、6 张缺失；Val 中有 2,604 张具备缓存、12 张缺失。正式联合比较应让所有匿名化方法使用同一集合的共同子集；不能让不同方法各自跳过不同样本。CelebA-HQ 的 26,941 张几何有效 Train 内部固定分为 25,441 张训练和 1,500 张 Val，不能与 Pins Val 混用。

## 当前冻结基线

| 模块 | 远端 checkpoint | 选模结果 | 独立 Test |
|---|---|---|---|
| M1-Core-1 | `checkpoints/face_id/scratch_r50_antialias_v2/best.pt` | 80 epochs，best epoch 69，Val Top-1 89.21% | 2,585 张；Top-1 88.94%，Top-5 95.86%，TAR@Val FAR=1% 86.87%，实际 FAR 1.05% |
| M1-Core-2（冻结修复） | `checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2/best.pt` | 25 epochs，best epoch 23，Val Top-1 63.36% | 2,585 张；Top-1 63.21%，Top-5 82.17%，TAR@Val FAR=1% 31.63%，实际 FAR 0.98% |
| M3-Core-1 | `checkpoints/fer/scratch_r18_cbam_regularized_v2/best.pt` | epoch 69 早停，best epoch 49，Val Accuracy 63.88% | 7,178 张；Accuracy 64.91%，Macro Accuracy 64.16%，使用水平翻转 TTA |
| M1-Core-2（旧误冻结） | `checkpoints/face_id/pretrained_r50_imagenet_v1/best.pt` | 25 epochs，best epoch 23，Val Top-1 70.97% | 仅作历史结果，不再作为正式对照 |
| M3-Core-2 | `checkpoints/fer/pretrained_r34_imagenet_v1/best.pt` | 40 epochs，best epoch 39，Val Accuracy 68.06% | 7,178 张；Accuracy 70.13%，Macro Accuracy 69.32%，使用水平翻转 TTA |

对应报告：

```text
outputs/reports/face_id/scratch_r50_antialias_v2_test.json
outputs/reports/face_id/pretrained_r50_imagenet_freeze_fix_v2_test.json
outputs/reports/fer/scratch_r18_cbam_regularized_v2_test.json
outputs/reports/face_id/pretrained_r50_imagenet_v1_test.json
outputs/reports/fer/pretrained_r34_imagenet_v1_test.json
```

旧 `scratch_r50` 和 `scratch_r18_cbam` 仅保留为历史对照。它们分别使用旧重采样或旧正则化配置，不能冒充修复后的正式模型，也不应与新预处理结果混合比较。

## 已完成的正确性修复

1. 几何缓存升级为显式坐标契约：原图像素坐标与 256×256 画布坐标有明确元数据和转换函数，并兼容旧缓存读取。
2. `M2-Core-0` 直接使用 `FACE_OVAL` 对应的 `inner_face_mask`，不再用眉眼口外扩框的内切椭圆代替整张内脸。
3. 基线生成器接通逐图 NPZ 和 `splits.csv`，默认仅处理 Test；缺失几何必须显式选择 `error`、共享 `skip` 或仅诊断用 `fallback`。
4. 跨尺寸缩放统一启用显式抗混叠；五点对齐缩小时先做抗混叠预缩放。
5. `clahe_gray` 固定为“灰度化 → 抗混叠缩放至 48×48 → CLAHE”，避免可变分辨率上的 tile 引入跨域偏移。
6. M3 增加 Dropout、随机平移、随机擦除和可恢复早停，修复原模型明显过拟合后已完成重训。
7. 运行时 YAML 使用严格 schema；未知字段、无效值和未支持组件会立即失败。规划参数与外部依赖登记已移到 `docs/`，不再伪装成生效配置。

修复后的高斯模糊与马赛克各完成 32 张 Pins Test 冒烟，全部使用缓存内脸掩码；配置驱动冒烟确认参数实际生效。当前合入实现的远端验证为 Ruff 通过、完整 282 项测试通过；cGAN Val 正式 batch 96/256/64 冒烟、3,456 张原生 PNG 一致性及 168 份冻结资产审计通过。阶段文档中的 147/218/263 等测试数量是当时记录，不是当前总数。v6 正式训练提交仍为 `5676f48`，其原选模与权重未改变，详见 [v6 记录](results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)。

## 已修复的新增实现偏差

1. **M1-Core-2 两阶段冻结边界错误。** `FaceIdentityArcFaceModel.backbone` 同时包含 ImageNet ResNet-50 和新建的 `2048→512 + BN` 投影；旧实现前 5 轮误冻结随机投影，解冻后又把它放在骨干低学习率组。现已增加明确的 feature-extractor 冻结接口：前 5 轮只冻结 torchvision ResNet，投影与 ArcFace head 从第 1 轮使用 head LR；远端冒烟、25 轮重训和独立 Test 均完成。
2. **M2-Core-0 与联合评测画布错误。** 旧生成器在 Pins 原始变尺寸图上匿名化，导致强度与耗时受分辨率混杂。现使用已有 `source_to_canvas_points`，补充 `source_to_canvas_box` 与 `source_image_to_canvas`：原图、mask、五点、`face_box` 统一映射到 `geometry.canvas_size`。联合评测的 Val FAR 标定、原图和匿名图均使用同一画布，并拒绝尺寸或 manifest 坐标域不匹配的输入。

修复时旧 checkpoint、旧变尺寸 PNG 和旧报告均未覆盖，分别标记为历史误冻结结果和 `source-resolution` 消融。

## M2-Core-0 正式 256×256 结果

8 个方法目录各生成 2,585 张 PNG，共 20,680 张。逐目录核验确认所有图片均为 256×256，manifest 均标记 `coordinate_space=geometry_canvas`，成功项全部使用 `cached_inner_face_mask`。原图身份 Top-1 为 85.73%；Val FAR=1% 标定阈值也在同一 geometry canvas 上计算。

| 方法 | 身份 Top-1 ↓ | ECR ↑ | Macro-ECR ↑ | 平均匿名化耗时 |
|---|---:|---:|---:|---:|
| Gaussian σ=5 | 48.16% | 37.49% | 26.30% | 9.07 ms |
| Gaussian σ=11 | 14.31% | 14.58% | 17.83% | 44.68 ms |
| Gaussian σ=21 | 8.82% | 12.84% | 18.59% | 134.88 ms |
| Gaussian σ=31 | 6.42% | 12.11% | 18.80% | 159.33 ms |
| Mosaic b=8 | 72.88% | 31.26% | 28.42% | 5.34 ms |
| Mosaic b=16 | 32.96% | 16.25% | 17.39% | 4.72 ms |
| Mosaic b=24 | 15.40% | 13.93% | 16.68% | 5.70 ms |
| Mosaic b=32 | 12.46% | 14.89% | 18.20% | 5.27 ms |

按“身份 Top-1 越低、ECR 越高”计算，Pareto 集为 Gaussian σ=5/21/31 与 Mosaic b=16/32。正式联合产物仅保存在远端：

```text
outputs/anonymized_canvas256/<run>/
outputs/reports/joint/m2_core0_scratch_canvas256_v2.json
outputs/reports/joint/m2_core0_scratch_canvas256_v2.csv
outputs/reports/joint/m2_core0_scratch_canvas256_v2.png
```

## M2-Core-1 连续 alpha 条件 GAN

本节按实验演进顺序保留记录。下面未加版本小标题的五点表属于 **legacy v1**，使用旧 ADA 统计；当前推荐为后文 v6，完整 Val 见本页末尾及专项报告。历史 P3 的策略排序不作为当前结论。

生成器是随机初始化的 U-Net，并在解码层通过 AdaIN 注入连续身份条件；判别器是随机初始化的谱归一化 PatchGAN。身份监督使用冻结的 CASIA-WebFace Inception-ResNet-v1，与正式 M1 ArcFace 评测器在架构、训练数据和权重上隔离。训练前以 CelebA-HQ Train 特征抽取 50,000 个异人对并聚类 256 个代理中心，得到代理筛选阈值 `q50=0.1157`、完全匿名推远裕度 `q95=0.3510`。

CelebA-HQ Train 中共有 26,941 张几何有效图片，固定留出 1,500 张作为内部 Val，余下 25,441 张用于训练（`drop_last` 后每轮实际处理 25,440 张）；官方 3,000 张 Test 保持未触碰。共训练 30 epochs，累计纯训练约 34.0 分钟；best epoch 26 的 Val total loss 为 5.9111，目标身份余弦为 0.8447。最后一轮 Val total 为 6.0111，未覆盖 best checkpoint。

第 26 轮模型在 Pins 的 2,585 张共同 Test 子集上生成 5 档共 12,925 张 PNG。逐图核验全部为 256×256、全部使用 `cached_inner_face_mask`，五档成功样本集合一致，均跳过同样的 6 张缺失几何样本。

| alpha | 身份 Top-1 ↓ | 身份 Top-5 ↓ | 配对余弦 ↓ | ECR ↑ | Macro-ECR ↑ | 平均耗时 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 31.80% | 58.80% | 0.4807 | 49.75% | 33.16% | 1.565 ms |
| 0.25 | 28.16% | 54.66% | 0.4486 | 47.58% | 33.19% | 0.678 ms |
| 0.50 | 17.95% | 39.38% | 0.3514 | 43.21% | 31.11% | 0.681 ms |
| 0.75 | 8.20% | 24.99% | 0.2480 | 40.31% | 29.63% | 0.678 ms |
| 1.00 | 4.41% | 16.32% | 0.1915 | 39.30% | 29.89% | 0.657 ms |

五个采样点的身份 Top-1 和 ECR 均随 alpha 单调下降，因此都位于当前离散采样的 Pareto 前沿。需要明确的是，alpha=0 仍是生成器从擦除后的内脸重建，而不是直接返回原图；其身份 Top-1 仅 31.80%，说明当前模型尚未实现高保真的原身份自重建。该点可以作为最弱匿名化端点，但不能表述为“无匿名化原图”。

将 cGAN 与 M2-Core-0 合并计算后，传统 8 档均被至少一个 cGAN 点同时在身份 Top-1 和 ECR 上支配。alpha=1 的身份 Top-1 虽已降至 4.41%，但配对 TAR@Val FAR=1% 仍为 17.56%，因此只能结论为显著降低身份可识别性，不能声称完全匿名。详细的收敛、逐类表情偏差、计时口径和验收判断见 [`M2_CORE1_V1_ANALYSIS.md`](results/M2_CORE1_V1_ANALYSIS.md)。

正式产物仅保存在远端：

```text
checkpoints/anonymizer/cgan_alpha_v1/{best.pt,last.pt,history.json,auxiliary_calibration.pt}
outputs/anonymized_cgan_alpha_v1/cgan_alpha*/
outputs/reports/joint/m2_core1_cgan_alpha_canvas256_v1.{json,csv,png}
```

### ADA 统计修复后 v3

v3 使用正确的逐图真实 logit 符号均值重训 30 epochs，best epoch 26 的 Val total 为 6.8521，最终 ADA 概率为 0.5737；旧 v2 的对应值为 6.8442 和 0.9984。Pins Test 三点结果与旧 v2 基本持平：alpha=0/0.5/1 的身份 Top-1 为 32.88%/16.71%/4.10%，ECR 为 47.93%/42.51%/41.04%。主要收益是修复实验语义和 ADA 轨迹，而不是显著性能提升。详见 [`M2_CORE1_V3_ADA_RESULTS.md`](results/M2_CORE1_V3_ADA_RESULTS.md)。

### v4 连续 AU 保持

v4 在 v3 上保留所有现有损失，增加冻结 FP32 LibreFace RepVGG 的原始连续 AU mean L1，首轮权重为 8。原图与生成图共用缓存几何的可微裁剪，原图目标不求梯度，生成分支正常回传；教师参数和 BN 状态已验证不变。26,941 张训练来源图片与 AU 几何全部通过预检，batch 96 冒烟峰值已分配显存 7.645 GiB。

2026-12-09 在 4080s 完成 30 轮训练，训练提交 `8ab43f4`，独立目录为 `checkpoints/anonymizer/cgan_alpha_v4_au/`。best epoch 26，Val total 7.17378、raw AU L1 0.028961，最终 ADA 0.448512。history、best/last 参数和 AU/ADA 元数据均已验收。

Pins 共同 Test 的 alpha=0/0.5/1 三档共 7,755 张已完成联合评测。Top-1 为 34.97%/19.69%/5.34%，ECR 为 48.39%/44.87%/42.75%；相对 v3 总体 ECR 增加 0.46/2.36/1.70 pp，但同 alpha 下身份泄露增加。训练教师的 AU MAE 分别下降 3.46%/17.30%/27.96%，它是同教师一致性诊断，不能替代独立表情真值。alpha=1 Macro-ECR 仅提升 0.28 pp，配对 TAR 从 15.71% 升到 21.39%；尚不能认定整体优于 v3。详见 [v4 实验记录](results/M2_CORE1_V4_AU_RESULTS.md)。

### v5 独立 AU 条件与一致验证

原图的 12 维连续 AU 经独立 MLP 和独立 AdaIN 仿射分支进入 G；教师输出同时用作 AU 保持目标，权重仍为 8。RGB 轮廓梯度损失只在 alpha=0 自重建时保留，其他 alpha 为零；原图轮廓通道继续提供空间条件。验证、预览和推理共用路径/seed 代理映射，每张 Val 图都经过 0/0.5/1 三档，记录各档结果并按等权均值选 best。

远端 batch 96 两步冒烟通过，AU 编码器已更新且教师状态不变，峰值 allocated/reserved 为 7.577/9.500 GiB。同一批 48 张内部 Val 的 144 张验证/生成 PNG 逐像素一致。2026-12-09 以提交 `c846a60` 完成 30 轮训练与 7,950 updates；best epoch 21，均衡 Val total 3.11827，raw AU 0.023240。

使用相同原图身份特征、代理向量和三档条件重生成 v4/v5 共 15,510 张 PNG，并固定 M1/M3 和 FAR 标定。AU MAE 分别下降 18.18%/27.67%/28.31%。alpha=0.5 的 ECR 增加 3.64 pp，但 Top-1/TAR 增加 2.90/4.91 pp；alpha=1 Top-1/TAR 仅下降 0.35/0.54 pp，ECR/Macro-ECR 下降 0.54/1.82 pp。逐样本三点单调率从 65.34% 降至 61.16%。配对脚本的 288 张 v5 图片与正式推理入口逐像素一致；最终验收确认六组代理编号、原图基准和阈值一致。详见 [v5 实验记录](results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md)。

随后完整重测 v5 best（epoch 21）与 last（epoch 30），best 的 7,755 张图片及所有指标精确复现。last 在 alpha=0.5/1 的 TAR 降低 1.01/1.43 pp，但 AU 误差增加 1.58%/1.77%、ECR 降低 0.15/0.39 pp，单调率降至 60.12%。没有保存/加载错误，也没有 last 全面优于 best 的证据。选模 total 受每轮变化的判别器影响：last 非对抗项合计更低 0.11234，却被高 0.29329 的对抗项反转排序。两份 checkpoint 保留，后续固定指标选模应先在 Val 定义；见 [best/last 复核](results/M2_CORE1_V5_CHECKPOINT_COMPARISON.md)。

### v6 轮廓平滑衰减

保持 v5 容量与全局相加 AdaIN，轮廓系数改为 `3+9*(1-alpha)^2`；逐图按有效轮廓像素及 RGB 通道归一化，再乘权重、对整个 batch 平均。2026-12-10 完成 30 轮、7,950 updates，best epoch 21、last epoch 30；Val 三档实际系数为 12/5.25/3。best 符合最低 Val total 保存规则，last 非对抗项更低但受对抗项变化影响，没有保存或加载错误。

在同一 2,585 张 Pins Test、同一代理及冻结 M1/M3 下，完整评测 v5/v6 的 best/last，合计 31,020 张图；v5 的 15,510 张重放图片与旧结果逐像素一致，所有指标精确复现。best→best 的三档 AU MAE 变化为下降 11.97%/5.33%、上升 0.31%，ECR 提高 5.88/4.18/5.65 pp。匿名两档 TAR 却提高 1.43/1.16 pp，强匿名端 Top-1 降低 0.39 pp 不代表隐私全面改善。last→last 也表现为中低档 AU 改善、三档 ECR 提高、匿名档 TAR 上升；其 0/0.5 档 Macro-ECR 略降，类别收益不均。

best 的三点逐样本身份单调率从 61.16% 提高至 68.16%，last 从 60.12% 提高至 67.20%。alpha=1 的两组 AU 差值 bootstrap 区间均跨零，判断基本持平；v6 last 的三档 AU 反而均略逊于 best，没有全面优于 best 的证据。两份检查点原样保留，详细数据及限制见 [v6 结果](results/M2_CORE1_V6_CONTOUR_DECAY_RESULTS.md)。

### v7 AU 区域空间调制

按用户要求保留 v6 的数据、全部损失和训练设置，将 AU 从全局相加调制改为眉眼、鼻颊、嘴部三组几何软区域调制，仅在五个解码层注入；瓶颈和各解码层保留身份全局 AdaIN。G 为 4,436,419 参数（较 v6 −2.88%），D 不变，条件合同升级为 version 3。

训练提交 `ad870d9`，2026-12-10 03:00:10 +08:00 完成 30 轮、7,950 updates；best 第 20 轮（5,300 updates），last 第 30 轮。保存轮次、history、合同、Adam step/scheduler 及三档实际权重均正确。评测修复后 Ruff、29 项相关测试及 167 项全量测试通过，全部模型运行仅在 4080s。

最终评测提交 `533dace`；固定相同 2,585 张 Pins Test、代理、M1/M3 与 FAR 阈值，完成四检查点×三档，共 31,020 张 PNG。v6 的 15,510 张图、AU 数组和全部联合指标精确复现。首次生成因 1 张图区域全部无交集而中止；已统一零调制边界，保留原样本/掩码，570 张普通样本输出与修复前一致，随后完整重跑成功。

best→best 的 AU MAE 三档增加 5.76%/4.03%/1.82%，ECR 下降 2.17/2.28/1.04 pp；匿名档 TAR 降低 1.78/0.54 pp，但 alpha=1 Top-1 上升 0.77 pp。last→last 的 AU 增加 3.94%/4.80%/5.17%，ECR 下降 0.15/1.78/1.08 pp；匿名档 TAR 降低 2.75/1.28 pp，Top-1 降低 1.70/0.39 pp。强匿名端 Macro-ECR 有改善，整体收益并不一致。

三点身份单调率 best 68.16%→66.31%，last 67.20%→65.84%。v7 last 的 AU 又比自身 best 差 0.91%/1.53%/4.33%；换 last 不能改变本轮 AU 未改善的结论。以 AU/整体 ECR 为目标继续保留 v6 best，v7 作为空间调制消融；不把失败归因于未经检验的数据或容量。两份 checkpoint 原样保留，评测与验收已结束、GPU 已释放。详见 [v7 结果](results/M2_CORE1_V7_SPATIAL_AU_RESULTS.md)。

### v8：基于 v6 扩大生成器

按用户要求仅将 v6 的生成器基础通道从 32 扩到 64，参数量 4,568,003→15,882,115（3.48×）。D 仍为 2,761,153 参数，全局相加 AdaIN、AU 条件及损失、轮廓衰减、数据、优化器、batch 96、30 轮和选模规则保持不变，从头训练，不使用 v7 空间调制。

训练提交 `59dd483`，2026-12-10 06:17:59 +08:00 完成 30 轮、7,950 updates；best 第 22 轮、last 第 30 轮，完整 history、checkpoint/优化器状态、合同、损失权重和选模均通过审计，无保存或加载错误。评测代码/配置为 `b72bca4` / `e6122b2`；远端 Ruff、100 项相关测试和 179 项完整测试通过，batch 96 冒烟中 v8 的 576 张图片与原生入口一致。

固定同一 2,585 张 Pins Test、代理、三档 alpha 和 M1/M3，完成四模型共 31,020 张 PNG 及联合评测；v6 的 15,510 张图、AU 数组、全部指标和共享输入精确复现。best 对照的 AU 误差变化为 +0.52%/+1.13%/−0.05%，last 为 −0.52%/+1.08%/+0.69%；六组配对区间均跨零，AU 基本持平。

整体 ECR 变化均不足 0.90 pp，Macro-ECR 在 best 对照提高 3.02/2.75/5.49 pp，last 提高 1.74/2.90/5.05 pp。best 匿名档 Top-1/TAR 上升；last 中档也变差，强匿名档基本持平。三点身份单调率 best 68.16%→66.11%、last 67.20%→66.73%，没有同步控制收益。

v8 last 比自身 best 的 AU 又差 1.62%/0.73%/1.76%，但整体 ECR 和强匿名隐私较好，是取舍而非误选。当前不默认替换 v6，将 v8 保留为类别平均表情一致性改善的扩容对照；不能据此把瓶颈归因于数据集。评测与验收均已结束，GPU 已释放。详见 [v8 结果](results/M2_CORE1_V8_CAPACITY_RESULTS.md)。

## M2-Core-2 ControlNet

2026-12-11 已完成[六组轻量采样消融](results/M2_CONTROLNET_SAMPLING_RESULTS.md)，固定 0.80、同一 2,604 张，新增 15,624 张 PNG。P1+N1/CFG=4.5 相对原始 0.80：TAR 51.96%→52.46%，ECR 50.81%→56.37%，AU 0.041747→0.037786（−9.49%），FID 15.755→13.337；Macro-ECR 31.77%→30.66%，fear/surprise 一致率下降，保留为整体 ECR 优先的候选，不替换默认。end=0.75 明显恶化 ECR/AU/FID；颜色对齐只有小幅 ECR/FID 收益，AU 基本持平。完整 314 项测试、batch=8 冒烟和最终审计通过；10:02:56 +08:00 退出码 0，276 份冻结资产和旧 31,248 张图像不变，GPU 已释放。

2026-12-11 已完成 Pins Val 五档基线与 0.60～0.95、步长 0.05 的八档扫描：同一 2,604 张，联合、AU、FID、再检测及最终审计全部通过，退出码 0；共 31,248 张唯一 PNG，没有训练。0.80 档 TAR/ECR/AU/FID 为 51.96%/50.81%/0.041747/15.755，对照 v6 alpha=0.5 的 52.76%/53.15%/0.028790/35.316，近似隐私水平下 FID 更低，但 ECR 较差、AU 误差高 45.00%。八点聚合 cosine 严格下降，逐样本完全单调率仅 35.56%；不能与三点统计混比。235 份旧资产与五档基线 hash 不变，远端完整 291 项测试通过。完整数字见[Val 结果](results/M2_CONTROLNET_VAL_RESULTS.md)与[协议](decisions/M2_CONTROLNET_VAL_PROTOCOL.md)。下表继续表示历史 Test。

冻结 Stable Diffusion v1.5 主干，只训练 ControlNet 分支；CelebA-HQ Train 内部使用 25,441/1,500 张训练/验证划分，batch 32 训练 12 epochs，共 9,540 updates。第 12 轮固定验证 loss 0.143592，为最佳检查点。Pins Test 五档共生成 12,925 张 PNG，样本集合、256×256 画布和内脸掩码口径均与其他方法一致。

| strength | 身份 Top-1 ↓ | ECR ↑ | Clean-FID ↓ | 人脸再检测率 ↑ |
|---:|---:|---:|---:|---:|
| 0.00 | 85.73% | 100.00% | 0.00 | 99.92% |
| 0.25 | 67.81% | 74.39% | 7.06 | 100.00% |
| 0.50 | 45.57% | 65.30% | 8.88 | 99.85% |
| 0.75 | 23.71% | 54.24% | 14.79 | 98.03% |
| 1.00 | 9.13% | 39.34% | 36.46 | 92.30% |

`strength=0` 为显式原图旁路，解决了 cGAN α=0 的端点语义问题。五点聚合 Spearman 为 -1.0，逐样本完全单调率 76.09%。暂以 0.75 作为均衡展示点；1.0 虽进一步降低身份识别率，但配对 TAR 仍为 26.77%，且目视存在墨镜、遮挡和纹理伪影，不能称为完全匿名或无损生成。详细分析见 [`M2_CORE2_RESULTS.md`](results/M2_CORE2_RESULTS.md)。

## M2-Core-0 旧变尺寸结果（仅历史）

8 个方法目录均从 Pins Test 选中 2,591 张、生成相同的 2,585 张并跳过相同的 6 张缺失几何样本。共生成 20,680 张 PNG；所有成功项均为 `cached_inner_face_mask`，没有中心椭圆 fallback，但画布为原始变尺寸，以下数字不能作为技术方案 v2 的正式结论。

| 方法 | 身份 Top-1 ↓ | ECR ↑ | Macro-ECR ↑ | 平均匿名化耗时 |
|---|---:|---:|---:|---:|
| Gaussian σ=5 | 37.56% | 31.84% | 24.29% | 5.23 ms |
| Gaussian σ=11 | 13.85% | 15.05% | 16.75% | 32.76 ms |
| Gaussian σ=21 | 8.51% | 12.50% | 18.33% | 79.78 ms |
| Gaussian σ=31 | 6.54% | 12.26% | 19.39% | 157.66 ms |
| Mosaic b=8 | 57.52% | 30.72% | 27.44% | 6.50 ms |
| Mosaic b=16 | 28.01% | 17.21% | 19.23% | 6.99 ms |
| Mosaic b=24 | 15.51% | 14.27% | 16.84% | 6.44 ms |
| Mosaic b=32 | 11.37% | 13.31% | 17.40% | 6.90 ms |

原图身份 Top-1 为 88.94%。按“身份 Top-1 越低、ECR 越高”计算，当前 Pareto 集为 Gaussian 4 档、Mosaic b=16 和 b=32。原图表情预测的高置信覆盖率较低：阈值 0.7 时为 10.37%，阈值 0.8 时仅为 0.50%，因此高置信 ECR 只能作为辅助结果，不能单独下结论。

联合产物仅保存在远端：

```text
outputs/reports/joint/m2_core0_scratch_v1.json
outputs/reports/joint/m2_core0_scratch_v1.csv
outputs/reports/joint/m2_core0_scratch_v1.png
```

## 预训练对照结论

- M3 的 ImageNet ResNet-34 相比 scratch ResNet-18+CBAM，Test Accuracy 提升 5.22 个百分点，Macro Accuracy 提升 5.16 个百分点，预训练迁移有效。
- M1 冻结边界修复后的 ImageNet ResNet-50 Test Top-1 为 63.21%，低于 scratch 的 88.94%；这说明通用 ImageNet 迁移在当前 ArcFace 设置下没有带来优势，也不能替代 MS1MV2/MS1MV3 等人脸域预训练。
- 联合评测继续固定使用 scratch v2 的 M1/M3，不在同一组权衡曲线中途更换评测器。

## 当前限制与后续顺序

[D++](results/M2_LIVEPORTRAIT_DPP.md) 的 FixedLegacy 在同图三项上比 D+ 提高 1.57 个百分点，按身份配对的 95% 区间为 [0.19, 2.95]。把 16 个可独立运行方案一起比较时，[同时区间](results/M2_LIVEPORTRAIT_DPP.md#最高值在多种尝试下有多稳)为 [−0.72, 3.86]。它比同样选择规则的 Legacy 高 0.65 个百分点，区间跨零。主 ECR 净增 16 张，非中性少 20 张。FixedExpression 主 ECR 达 64.48%，但固定 TAR 21.31% 未过基本门槛。ScoutEye 的固定眼裂误差下降 51.07%，人评仍待完成。Draw16 降低跨图复用，补集固定 TAR 却达到 18.20%。下一步优先补困难动作参照与多代理排序样本。详见[复现与受控图册](REMOTE_RUNBOOK.md#anontokyo-dpp)。

LivePortrait-Anon 的强匿名端点已在有效 Val 上复核。补集与历史 384 张共享 102 个身份，不能外推到新身份。补集固定 TAR、主 ECR 和 Macro 的区间均跨过目标线，恐惧、愤怒、侧脸和少数高泄露身份仍有明显问题。保留当前 D+ 作为研究基线，后续优先做独立动作参照、前景遮挡和跨图关联检查。[诊断与建议](results/M2_LIVEPORTRAIT_ANON.md#研究判断和下一步)

外部 M3 协议已在 Pins Val 固定并验收。五套共用 2,604 张、105 个身份和 62,496 张已有 PNG，M1 完整隐私记录逐组相同。下一项优先工作是核实人工标签集的访问与重叠、校准各类判断，并盲评匿名后表情。三套外部模型均接触过 AffectNet；Pins Test 的扩展待决定。[数据与实验方案](reference/M3_EXTERNAL_DATASETS.md)

用户已结束 cGAN 迭代。下列历史实验的改进建议仅作限制记录，不代表继续训练的计划；本轮仅补齐 v6 与结构/RGB best/last 的 Val，详见[完整 Val 结果](results/M2_CGAN_VAL_RESULTS.md)。

v4 AU 已完成训练与三点验收，结论为 AU 一致性改善伴随隐私代价；保留 v3 对照，不宣称整体替代。权重 8 未经消融，后续权重/多种子与等隐私水平比较应使用验证集；质量评测和稠密扫描仍未补跑。可微裁剪采用零填充与双线性近似，并非官方 PIL 预处理的逐像素复现。

v5 已完成训练和同代理三点验收：AU 一致性改善，但中间档隐私变差，强匿名端独立 ECR 略降，单调性退步，不直接替代 v4。此次 v4 为重新配对生成，不能混用历史随机代理数字。独立 AU 分支尚不意味着完全身份—表情解耦；后续消融和等隐私水平比较应使用内部 Val，FID/再检测率仍未补跑。

v6 两份检查点均支持“中低档 AU 与整体 ECR 改善，隐私存在代价”，不认定全面替代 v5。此次同时改变轮廓作用范围、曲线和 reduction，不能独立归因平滑性，也未解决全局 AdaIN 的空间控制问题。三点评测不能证明近零 alpha 连续；后续若迭代，应在内部 Val 先定义固定选模指标与隐私约束，再比较局部结构监督，避免按 Test 反复选模。v7 已完成近似同容量空间 AU 注入对照，未改善 AU 与整体 ECR，当前不升级主模型。

完整 RGB 与内脸跳接门控两组各 30 轮及配对评测已完成，该阶段完整测试为 218 项。完整 RGB 解除原始内脸不可见瓶颈；门控 alpha=1 的 TAR 降到 10.56%，但 ECR 降到 32.57%，alpha=0.5 TAR 仍达 100%。三点单调率 98.80% 不能证明平滑控制。后续应先在内部 Val 固定隐私约束与选模标准，再检验更有针对性的表情/身份通路区分；该阶段未补等隐私比较、多 seed、FID 或稠密扫描。详见[门控结果](results/M2_CORE1_GATED_SKIPS_RESULTS.md)。

1. **ADA 修复没有带来显著性能提升。** corrected base 已完成重训和三点评测；旧 P3 排序仍然失效，若要重新比较 cap/slow/off，必须按新统计定义分别重训。
2. **完整 RGB 已显著修复零端点重建，匿名端仍有取舍。** 旧遮挡输入 v6 best 的 alpha=0 Top-1 为 41.90%；完整 RGB / 门控 best 恢复到 84.80% / 85.76%，接近原图 85.73%，均无原图旁路。这不保证像素严格相等。完整 RGB 强匿名档泄露增加；全层门控又明显损失表情，因此两组保留为实验，不默认升级。
3. **v3 尚未补齐 11 点与质量评测。** 三点聚合 Spearman 为 -1.0、逐样本完全单调率为 65.84%；若最终报告需要稠密可控性、Clean-FID 和人脸再检测率，应再生成其余八档并运行完整评测。
4. **M2-Core-2 表情与个体可控性仍有限。** 原始 0.60～0.95 八点逐样本单调率 35.56%。轻量采样消融的 P1+N1/CFG=4.5 改善整体 ECR/AU，但近似 TAR 下 AU 仍比 v6 中档高 31.25%，Macro-ECR 和 fear/surprise 保持较差；新配置尚未做强度扫描。下一轮优先固定隐私和小类别约束，再检验条件编码与表情监督；不把 FID 优势或调整 strength 当作全面升级。
5. **整理最终报告材料。** 汇总 scratch/pretrained 对照、M2 三路线全局联合曲线、混淆矩阵、P0–P3 消融、失败案例和可复现命令。

## 结构跳接与 RGB 深层分离实验

按用户要求分离无门控结构 skip 与 RGB bottleneck，并加入全 alpha>0 连续 push、零端点 Sobel、非对抗 Val 选模。第三轮实际暂停并通过“同轮 v6 AU +10% / 中间档 source 0.85”门禁，汇报后完成 30 轮；best/last 均 epoch 30。完整 263 项测试、两阶段 batch 96 冒烟、144+576 张原生 PNG 一致性和 v6 历史 15,510 张像素/指标复现通过。

Pins 共同 Test 2,585 图显示：alpha=0 Top-1 41.90%→53.77%；alpha=0.5 ECR 52.50%→56.98%，但 TAR 53.31%→73.38%；alpha=1 ECR 48.12%→47.93%，AU 0.035518→0.036504。实现修复有效，自重建改善；中间档隐私退步、强匿名整体表情基本持平，保留 v6 主结果。详细门禁、两组基线比较和限制见 [结果](results/M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md)。

## cGAN Val 补齐结果

2026-12-10 完成 v6 best/last 与结构/RGB best/last 的 Pins Val 2,604 张 / 105 身份、三档共 31,248 张；12 张缺失几何按共同子集排除。内部 CelebA-HQ Val 1,500×3 另列，M1/M3 仅作冻结评测器。完整 282 项测试、batch 96/256/64 冒烟、3,456 张原生 PNG 一致性和最终资产/报告审计通过。

相对 v6 best，结构/RGB 在 alpha=0.5 的 ECR 53.15%→56.14%、TAR 52.76%→71.39%；alpha=1 的 ECR 48.20%→46.85%、AU 0.035025→0.036094。FID 三档 28.359/30.663/43.013（v6 best 28.989/35.316/45.167），强匿名再检测率 99.65%（v6 best 99.39%）。质量改善没有转化为全面性能提升，保留 v6 主结果。Pins Val 同时用于 FAR 标定，不能称为独立 Test。完整表格、内部 Val 与远端证据见 [Val 结果](results/M2_CGAN_VAL_RESULTS.md)。

## cGAN 双 M3 评测器验证

2026-12-11 固定 v6 best / 结构-RGB best 的 Test 2,585 张、Val 2,604 张及各三档 PNG，对照 scratch M3 epoch 49 与预训练 ResNet-34 epoch 39，八次评分及最终审计全部完成。全部 12 个组合的 ECR 降低 8.83～17.40 pp，Macro-ECR 也全部下降；v6 Test alpha=1 为 48.12%→38.68%，Macro-ECR 30.24%→26.25%。本次不支持“弱 M3 低估 cGAN ECR”的解释，也不能用无标注 Pins 上的一致性判定哪套 M3 更准确。

两套 M3 的原图预测一致率 Test / Val 为 58.57% / 59.41%；共同高置信子集的强匿名 ECR 仍下降。历史 scratch 仍是正式主口径，预训练结果单列敏感性分析。97 份严格配置、Ruff、142 项目标测试、完整 318 项测试和 batch 256 冒烟通过；31,134 张 PNG / 31,173 份冻结文件不变，scratch 历史指标与 M1 隐私精确复现。独立分支 `codex/cgan-m3-evaluator-validation`，无新训练，完整数字见[双 M3 结果](results/M2_CGAN_M3_EVALUATOR_RESULTS.md)。
