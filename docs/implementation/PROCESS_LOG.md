# 实施过程简记

本记录用于保留技术方案 v2 的实际落地过程，重点写阶段产出、关键决策和踩坑结论。详细配置以 `configs/` 为准，最终数字以远端 `outputs/reports/` 中的 JSON 报告为准。

实施时始终遵守两项边界：代码同时保存在本地与远端；数据集、几何缓存、生成图和模型检查点只留在远端，不进入 Git。

## 第一阶段：工程底座

- 按技术方案 v2 建立 `src` 包、YAML 配置、CLI、测试和运行期目录隔离。
- 完成 Pins pHash 防泄漏划分、CelebA-HQ 27k/3k 划分和 FER-2013 分层划分。
- 实现统一 CLAHE、锁框裁剪、五点对齐、无损 PNG、传统模糊/马赛克基线及核心评价指标。
- 在远端 RTX 4090 环境完成测试和基线 PNG 冒烟验证。

Pins 划分以身份为单位计算类内 pHash，并将近重复图像簇整体放入同一 split，避免相似照片跨 Train/Val/Test。匿名图统一以 PNG 落盘，评测只读取最终文件，防止训练中间结果和后处理结果混用。

## 第二阶段：预处理与 scratch 基准

- 接入 MediaPipe Face Landmarker，将 478 点、五点、锁定框、表情轮廓和内脸掩码保存为逐图 NPZ。
- 串行速度较慢，后改为 16 进程可恢复缓存；CelebA-HQ 成功 29,929 张，Pins 成功 17,469 张，未检出样本单独记录。
- 实现模块一/三 Dataset、混合精度训练、Val 选模、断点续训和独立 Test 评测。

几何缓存采用“每张原图一个 NPZ”，便于重跑时跳过已有文件，也便于不同模块复用同一检测结果。Pins 的原图框和五点同时服务于身份对齐与后续匿名图联合评测，避免匿名前后重新检测产生框漂移。

scratch 训练先用小样本和单 epoch 验证数据、GPU、checkpoint 与指标链路，再运行完整周期。模块三训练 100 epochs；模块一训练 80 epochs，并以 Val accuracy 更新 `best.pt`。Test 全程只在训练完成后由只读评测入口使用。

## 关键工程约定

- FER 的 Train、Val、Test 和联合评测共用同一 CLAHE 实现与参数。
- 模块一缺失几何的图像在 Dataset 初始化时过滤，并记录数量，不使用伪造关键点。
- `best.pt` 用于正式测试，`last.pt` 用于断点续训，两者用途不混用。
- 身份验证阈值只由 Val 异人对标定，随后固定应用到 Test。

## 主要问题与处理

1. MediaPipe 在无桌面远端缺少 `libEGL`/`libGLES`，安装 `libegl1 libgles2` 后恢复。模型文件本身没有问题，SHA-256 校验通过。
2. ArcFace 使用 FP16 时全部 optimizer step 被 GradScaler 跳过。改为 BF16 后梯度可以正常更新，同时训练器增加有效 step 计数；若整轮均被跳过则立即失败。
3. 从零训练直接使用 `m=0.5` 时 Val Top-1 长期停留在约 1–2%。10-epoch margin warm-up 在达到完整 margin 时再次退化，最终采用前 40 epochs 线性升至 `m=0.5`，验证准确率稳定收敛到约 90%。
4. MediaPipe 对极端姿态、遮挡或非标准裁剪会返回无脸结果。此类样本写入 manifest，正式 Dataset 在训练前过滤，避免运行中途报错或悄悄回退到不一致预处理。

## 第三阶段：正确性修复与重训

- 为几何 NPZ 增加显式坐标空间元数据与转换函数，避免原图坐标和 256×256 画布坐标混用。
- 将传统匿名化从 `face_box` 内切椭圆改为逐图 `inner_face_mask`，并接通 Pins Test split 和统一缺失几何策略。
- 为缩放和五点对齐补上显式抗混叠，将 CLAHE 固定到缩放后的 48×48 灰度域。
- 对 M3 增加 Dropout、平移、随机擦除和早停，随后重训 M3；因五点对齐变化会影响 M1 输入，也完整重训 M1。
- 清理运行时死配置：YAML 现在严格校验键和值，声明的路径、阈值、强度、压缩和掩码参数均进入执行链路。

修复按问题拆分提交，每一步均先通过本地测试，再同步远端做真实数据冒烟或正式训练。旧 checkpoint 未覆盖，统一保留为历史对照。

## 当前结果

- FER-2013 正则化 v2 官方 Test：Accuracy 64.91%，Macro Accuracy 64.16%；原始配置为 62.44% / 59.89%。
- Pins 抗混叠 v2 Test：Top-1 88.94%，Top-5 95.86%，TAR@FAR=1% 为 86.87%；旧重采样版本为 89.36% / 96.29% / 88.04%。
- 当前测试为 `41 passed`，Ruff 全仓通过，本地与远端代码保持一致。

FER 的训练准确率显著高于验证准确率，存在过拟合现象，因此报告应使用 best checkpoint 的官方 Test 结果，并结合各类准确率和混淆矩阵分析。Pins scratch 模型已具备后续隐私评测所需的原图识别可靠性，但仍需和预训练微调组对照。

针对该现象，M3-Core-1 增加分类头 Dropout、随机平移、更强随机擦除和基于 Val accuracy 的可恢复早停；Test 仍只在训练结束后使用，不参与选模。正则化 v2 在第 69 epoch 早停，best 为第 49 epoch：Train/Val accuracy 为 68.11%/63.88%，官方 Test accuracy 为 64.91%，Macro Accuracy 为 64.16%。原 100-epoch checkpoint 保留为历史基线，没有覆盖。

复核预处理时发现 OpenCV `INTER_CUBIC` 并不等于方案中要求的显式抗混叠。通用 RGB/灰度缩放现已统一使用 torchvision bicubic `antialias=True`；五点仿射对齐在缩小时也先完成抗混叠预缩放。旧 M1/M3 checkpoint 保留为历史对照，正式后续实验改用新预处理下的重训版本。

受五点对齐变化影响的 M1-Core-1 已完成 80 epochs 重训，best 为第 69 epoch，Val Top-1 89.21%。独立 Test 使用 2,585 张具备几何缓存的共同子集，Top-1/Top-5 为 88.94%/95.86%，TAR@Val FAR=1% 为 86.87%（实际 FAR 1.05%）。新 checkpoint 位于远端 `checkpoints/face_id/scratch_r50_antialias_v2/`，不覆盖旧模型。

CLAHE 顺序也统一调整为“灰度化—抗混叠缩放到 48×48—CLAHE”。这样 `tileGridSize=(8,8)` 在 FER-2013 与 Pins 锁框裁剪上都按同一像素尺度工作，避免先在可变分辨率裁剪上做局部均衡化造成跨域偏移。

配置审计后，所有运行时 YAML 增加精确键集合和取值校验；M1/M3 中声明但由代码硬编码的组件名称现在会验证支持范围，FER 的 CLAHE 参数、MediaPipe 阈值与画布参数、M2 的路径/强度矩阵/压缩与掩码参数均已接入实际执行。外部依赖登记和尚未实现的联合评测参数已移入 `docs/`，不再冒充运行配置。

## 第四阶段：传统基线、联合评测与预训练对照

- 在 2,585 张几何有效的 Pins Test 共同子集上生成高斯 4 档和马赛克 4 档，共 20,680 张最终 PNG；8 个 manifest 的成功集合完全一致，且全部使用缓存内脸掩码。
- 接通冻结 M1/M3 的联合评测，输出身份 Top-k、配对余弦/TAR、ECR、Macro-ECR、类别分布、JS 散度、耗时、CSV 和 Pareto 图。
- 完成 M1 ImageNet ResNet-50 迁移组：冻结骨干 5 轮、全量微调 20 轮。Test Top-1/Top-5 为 69.83%/88.05%，弱于 scratch ArcFace，表明通用 ImageNet 特征不等同于人脸域预训练。
- 完成 M3 ImageNet ResNet-34 迁移组：首层卷积核按 RGB 通道求和适配单通道输入。官方 Test Accuracy/Macro Accuracy 为 70.13%/69.32%，优于 scratch 的 64.91%/64.16%。

旧 M1 迁移组后来确认误冻结随机投影层，因此本段 69.83% 结果仅保留为历史记录，不再作为正式预训练对照。详细结果与依赖顺序见最新状态页。

## 第五阶段复核与重做

- M1-Core-2 的“冻结骨干”实际冻结了整个 `ResNet50Embedding`，其中包含随机初始化的 512 维投影；投影解冻后也错误地沿用骨干低学习率。旧 checkpoint 保留，但不再作为正式预训练对照。
- M2-Core-0 将缓存的 256×256 内脸掩码放大回 Pins 原图后执行匿名化，输出仍是原始变尺寸；联合评测也以 `source_size` 为强约束。这使匿名化强度和耗时受分辨率混杂，旧 PNG、CSV 和 Pareto 图改列为 `source-resolution` 历史消融。
- 修复验收要求：M1 前 5 轮仅冻结 torchvision 特征提取器；投影与 ArcFace head 从首轮使用 head LR。M2 的原图、mask、五点和锁框统一处于 256×256 `geometry canvas`，所有正式输出严格为 256×256。

两项修复随后按独立提交完成。M1 增加特征提取器专用冻结接口和显式 optimizer 参数组；自动测试确认冻结期投影仍可训练且位于 head LR 组，远端冒烟通过。正式重训 best epoch 23，Val Top-1 63.36%；独立 Test 为 Top-1 63.21%、Top-5 82.17%、TAR@Val FAR=1% 31.63%（实际 FAR 0.98%）。新 checkpoint 位于 `checkpoints/face_id/pretrained_r50_imagenet_freeze_fix_v2/`。

M2 使用已有 `source_to_canvas_points` 并补齐图像与 box 转换，把原图、内脸掩码、五点和锁框统一到 256×256；联合评测的 Val 标定也改用同一画布。全量 8 档共重新生成 20,680 张 PNG，逐目录检查均为 256×256、均使用 `cached_inner_face_mask`。正式 Pareto 集为 Gaussian σ=5/21/31 与 Mosaic b=16/32，报告写入 `outputs/reports/joint/m2_core0_scratch_canvas256_v2.*`。旧变尺寸产物没有覆盖。

修复后远端 `41 passed` 且 Ruff 全仓通过。下一步实现 M2-Core-1，并补齐 Clean-FID、匿名图再检测和最终报告材料。

## 第六阶段：M2-Core-1 连续 alpha 条件 GAN

- 实现 CelebA-HQ 匿名化 Dataset、U-Net/AdaIN 生成器、谱归一化 PatchGAN、连续 Slerp 身份条件、可微颜色对齐和羽化合成。
- 使用独立冻结的 CASIA-WebFace Inception-ResNet-v1 作为辅助身份编码器，不读取 M1 正式评测权重；外部权重来源与 SHA-256 已登记。
- 训练前在 CelebA-HQ Train 上抽取 50,000 个异人对，并用 256 个 K-Means 中心建立代理身份分布；经验阈值为 `q50=0.1157`、`q95=0.3510`。
- 先以 72 张图片完成单轮端到端冒烟，再将批量调到 96；正式训练吞吐约 350～400 samples/s，显存约 8 GB。
- 正式训练 30 epochs，best epoch 26 的 Val total loss 为 5.9111、目标身份余弦为 0.8447。检查点、校准文件、训练日志和预览只保存在远端。
- 用 best checkpoint 在 Pins Test 共同子集生成 alpha=0/0.25/0.5/0.75/1 五档共 12,925 张 PNG，并完成冻结 M1/M3 的联合评测。

联合结果呈连续单调权衡：身份 Top-1 从 31.80% 降至 4.41%，ECR 从 49.75% 降至 39.30%，五个采样点均处于当前 Pareto 前沿。alpha=0 仍需从被擦除的内脸、器官轮廓和身份嵌入重建，未达到原图自重建水平，因此记录为当前局限而不是把它等同于原图基线。

实现结束后远端 Ruff 全仓通过，`47 passed`。正式匿名图、checkpoint 和报告均留在远端，本地仅保存源码、配置与文档。

## 第七阶段：M2-Core-1 结果复核

- 合并 M2-Core-0 与 M2-Core-1 的正式 CSV 后，确认五个 cGAN 点构成新的全局 Pareto 前沿，传统 8 档均被支配。
- 检查五档斜率后确认 alpha 的聚合控制单调但非线性，主要隐私变化集中在 0.25～0.75；尚未验证逐图和任意中间 alpha 的单调性。
- 复核 alpha=0 后确认其身份 Top-1 只有 31.80%，不符合“原身份自重建”端点语义。代码中的全图均值重建项会被掩码外不变区域稀释，列为下一轮首要消融。
- 拆解表情转移矩阵后发现 alpha=1 的 Macro-ECR 为 29.89%，angry/disgust/fear 等类别明显弱于 happy/sad；总体 ECR 不能单独代表类别均衡效用。
- 确认 alpha=1 的配对 TAR@Val FAR=1% 仍为 17.56%，因此报告措辞固定为“显著降低身份可识别性”，不使用“完全匿名”。
- 识别到现有 cGAN GPU 批量耗时与传统基线 CPU 单图耗时口径不同，后续需统一预热、batch 和端到端边界后再比较。

完整分析与下一步优先级记录在 `results/M2_CORE1_V1_ANALYSIS.md`。本阶段仅复核报告和代码，没有修改模型或覆盖远端产物。

## 第八阶段：P0–P3 质量验收与消融

- 增加 Clean-FID、人脸再检测和统一延迟入口；修复 Clean-FID 对新版 SciPy 的兼容问题，并复用原图特征，避免每个运行重复计算。
- 将 α=0 重建损失改为按 soft mask 有效像素与通道归一化；3 轮冒烟稳定后，在新目录完成 v2 30 轮训练。
- 用 v2 best checkpoint 生成 0.0～1.0、步长 0.1 的 11 档共 28,435 张 PNG，补充聚合与逐样本单调性统计。
- 为 ADA 增加严格生效的最大概率字段，并完成 base、cap=0.5、slow、off 四组 30 轮公平训练；三组消融另生成 23,265 张 PNG。
- P0–P3 所有正式评测固定使用 2,585 张 Pins 共同子集、256×256 geometry canvas、缓存内脸掩码和冻结 M1/M3。

结果表明，掩码重建改善 α=0 FID 但未修复身份端点；11 点聚合隐私严格单调，逐样本仍有大量违例。当时曾据此把 ADA cap=0.5 视为较均衡的默认值；该判断后来因 ADA 目标统计定义错误而降级为历史观察，详见第十一阶段。原始数字见 `results/M2_CORE1_P0_P3_RESULTS.md`。

## 第九阶段：M2-Core-2 路线确定

- 在技术方案 v2 的两条候选路线中选择路线 B：基于冻结的预训练 `Stable Diffusion v1.5`，在 `CelebA-HQ` Train 上微调 `ControlNet` 适配去外脸型表情轮廓条件，推理时结合内脸掩码按重绘强度采样。
- 该方向与 `M1/M3` 的“从零训练 vs. 预训练微调”对照结构一致，并与 `M2-Core-1` 共用同一数据边界和评测口径；具体实现细节与最终权衡表现留待训练和统一评测后确认，简要说明见 `decisions/M2_CORE2_ROUTE.md`。

## 第十阶段：M2-Core-2 实现、训练与评测

- 增加严格的 ControlNet 配置、训练、生成与独立延迟入口；冻结 SD v1.5 主干，只训练 FP32 ControlNet，并为 VAE scaling、掩码加权损失和强度旁路补充测试。
- 正式使用 25,441/1,500 张 CelebA-HQ Train 内部训练/验证划分，batch 32 训练 12 epochs，共 9,540 updates；第 12 轮固定验证 loss 0.143592，为最佳检查点。
- 在 Pins 共同 Test 子集生成 5 档共 12,925 张 256×256 无损 PNG；所有 manifest 和实际文件数均为每档 2,585，统一使用缓存内脸掩码。
- 完成冻结 M1/M3 联合评测、Clean-FID、人脸再检测和 batch 1/8 延迟基准。Top-1 随 strength 从 85.73% 降至 9.13%，ECR 从 100% 降至 39.34%，聚合强度严格单调。
- 小样 A/B 表明将 conditioning scale 从 1.0 降到 0.5 会增加彩色纹理伪影，因此正式结果保留 1.0。高强度仍可出现墨镜、遮挡和拼接感，并表现为 `strength=1` 的 FID 36.46、再检测率 92.30%。

完整结果与限制见 `results/M2_CORE2_RESULTS.md`。实现结束时远端 Ruff 全仓通过，`74 passed`；checkpoint、匿名图和原始报告继续只保存在远端。

## 第十一阶段：ADA 目标统计定义修复

- 复核发现 StyleGAN2-ADA 的目标 `0.6` 应用于 `E[sign(D_train)]`（范围 `[-1,1]`），旧代码却使用 `P(D_train>0)`（范围 `[0,1]`）；在旧逐 patch 口径下只相当于符号均值约 0.2。
- PatchGAN 修复口径为：先把每张图的空间 logits 求均值，再取 sign；在 `ada_interval` 内累计全部真实图像后与目标比较。
- 调节步长改用窗口实际样本数，目标相等时不调整；checkpoint 新增统计版本和累计状态，旧 checkpoint 明确禁止续训。
- 新增 `cgan_alpha_v3_ada_statfix.yaml` 和独立输出目录，避免覆盖 v1/v2 历史产物。旧 ADA 消融排序降级为 legacy 观察，正式报告前需从随机初始化重训。
- 2026-12-09 在 RTX 4080 SUPER 32G 上完成 v3 30 轮重训；best epoch 26，Val total 6.8521，最终 ADA 0.5737。batch 96 无 OOM，Ruff 通过，全量测试 83 passed。
- Pins Test 生成 alpha=0/0.5/1 三档共 7,755 张并完成冻结 M1/M3 联合评测。相对旧 v2，alpha=1 Top-1 仅降低 0.27 pp、ECR 降低 0.39 pp；三点逐样本单调率提高 1.20 pp，确认没有显著性能跃升。

完整影响说明见 `decisions/ADA_STATISTIC_FIX.md`，修复后结果见 `results/M2_CORE1_V3_ADA_RESULTS.md`。

## 第十二阶段：cGAN 连续 AU 保持监督

- 2026-12-09 按新 `AGENTS.md` 接入先前核验的 LibreFace RepVGG 底层模型，固定权重 hash 和 timm 1.0.9；教师 eval、冻结、FP32，使用未经截断的 12 维原始连续输出。
- 原图与最终合成图共用原图缓存几何的可微裁剪；翻转时同步变换四边形。目标分支 no_grad，生成分支保留梯度，现有五项损失及权重保留。新增严格可选配置、AU 元数据与续训一致性校验，旧实验配置仍可运行。
- 本机只做静态检查；远端 Ruff、66 项目标测试和 104 项全量测试通过。batch 96 单步训练、验证、预览和 best/last 保存通过，教师参数和 buffers 不变，峰值 allocated/reserved 为 7.645/10.354 GiB。
- 16 张训练样本的 alpha=0/1 梯度诊断支持以 lambda=8 作为起点：加权 AU 梯度范数约为加权轮廓项的 24%、原总损失的 9%–10%。这不是权重最优性或效果验证。
- 新建 v4 训练与三点评测配置，全部输出独立；扫描 26,941 张训练来源图片及 AU 几何均有效。代码、配置分别提交为 `9a01e98`、`8ab43f4`，启动前本地、GitHub 分支和远端版本已对齐。
- 19:10:40 +08:00 在 4080s 的 `m2_cgan_v4_au` screen 启动 30 轮正式训练；启动时尚无正式结果，不修改 ControlNet，也不覆盖 v3 产物。

设计与尺度说明见 `decisions/M2_CORE1_AU_PRESERVATION.md`，运行状态、验证摘要与后续验收见 `results/M2_CORE1_V4_AU_RESULTS.md`。原始验证报告、教师权重和训练产物均只保存在远端数据盘。

## 第十三阶段：v4 AU 训练完成验收

- 2026-12-09 核实 30 轮 history 完整，共 7,950 updates；best epoch 26，Val total 7.173783、raw AU L1 0.028961、target cosine 0.838249。末轮 Val total 7.239360，最终 ADA 概率 0.448512。纯训练累计约 58.32 分钟。
- best/last 模型参数与全部历史指标均有限；AU hash/尺度/权重/FP32/预处理合同、ADA 统计版本、全局步数和样本数一致。第 30 轮未覆盖第 26 轮 best。
- 使用 best 在 Pins 共同 Test 子集生成 alpha=0/0.5/1 三档共 7,755 张。逐图核验均为 256×256 PNG、缓存内脸掩码；样本集合与 v3 完全一致，每档均跳过同样的 6 张缺失几何图。
- 冻结 M1/M3 的联合评测完成，原图基准、Val FAR 阈值和评测合同与 v3 一致。v4 Top-1 为 34.97%/19.69%/5.34%，ECR 为 48.39%/44.87%/42.75%；ECR 分别增加 0.46/2.36/1.70 pp，但同 alpha 下身份泄露增加，alpha=1 配对 TAR 从 15.71% 升至 21.39%。
- 补测训练教师对原图和已保存 PNG 的原始连续输出：v4 AU MAE 较 v3 下降 3.46%/17.30%/27.96%。此为同教师一致性诊断，不是独立 AU 真值评测；alpha=1 Macro-ECR 仅提升 0.28 pp，表情收益并不均匀。
- 三点逐样本完全单调率为 66.73%（v3 为 65.84%）。结论为 AU 保持改善伴随隐私代价，保留 v3 对照；本轮未补 Clean-FID、再检测率、稠密扫描或新权重训练。所有进程已结束，GPU 已释放。

验证与评测使用代码 `933242b`；完整数值及远端原始报告路径见 `results/M2_CORE1_V4_AU_RESULTS.md`。本阶段仅新增远端生成/评测产物并更新文档，未改动模型或训练配置。

## 第十四阶段：v5 独立 AU 条件与验证协议统一

- 按用户要求新增 `conditional_unet_adain_au`：原图 12 维 raw AU 经独立 MLP 与逐解码块仿射调制进入 G，和身份分支分开编码；同一 detached FP32 教师输出同时用于条件和 AU loss 目标。
- 新增 `expression_scope=alpha_zero`，RGB 轮廓损失只服务原身份自重建；其余 alpha 的轮廓项为零。保留空间轮廓输入及 AU 权重 8，其余损失权重不变。
- 验证每张图覆盖 alpha=0/0.5/1，原图 AU 和代理中心在三档间复用；以路径和 seed 固定代理选择，训练/验证/生成共用最终合成函数。预览和延迟入口也接通相同 AU 条件，checkpoint 记录并校验条件/验证合同。
- 本地静态检查通过；远端 Ruff、85 项目标测试和 123 项完整测试通过。batch 96 两步 GPU 冒烟确认 AU 编码器更新、教师状态不变，峰值 allocated/reserved 7.577/9.500 GiB；48 张内部 Val×3 档共 144 张验证与生成 PNG 逐像素一致。
- 代码/测试提交 `f29f8a3`，独立配置提交 `c846a60`，启动前本地/GitHub/远端对齐且远端工作树干净。2026-12-09 21:00:28 +08:00 在 4080s 的 `m2_cgan_v5_au_conditioned` screen 启动 30 轮正式训练，batch 96，Train 25,441、Val 1,500×3 档，旧产物保留。
- 正式效果仍待训练后评测；这是条件、损失范围和验证协议的组合调整，不能据此单独归因 AU 条件。后续新旧模型比较必须统一代理身份配对。

设计见 `decisions/M2_CORE1_AU_CONDITIONING.md`，验证与运行状态见 `results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md`。

## 第十五阶段：v5 训练验收与同代理配对比较

- 2026-12-09 核验 v5 30 轮 history、7,950 updates 和 best/last；best epoch 21、5,565 updates，均衡 Val total 3.118269，raw AU 0.023240。参数、优化器和全部历史指标均有限，AU/条件合同、ADA 版本及每档 1,500 张计数一致；纯训练累计 56.78 分钟。
- 新增独立配对评测脚本与两份严格配置，代码/配置提交为 `37f5135` / `08c4f17`，不修改模型或训练配置。原图身份特征和代理中心只计算一次，同一 alpha 的 v4/v5 复用同一个条件张量，逐图代理编号及源特征留在远端。
- 远端 Ruff、18 项相关目标测试、60 项配置测试和 125 项完整测试通过。batch 96 配对冒烟通过，六组代理编号一致，288 张 v5 图片与正式推理入口逐像素一致；本地仍仅静态检查。
- 22:11:55–22:17:24 +08:00 完成两版共同 Pins Test 2,585 张×3 档、共 15,510 张 PNG 及冻结 M1/M3 联合评测。选用既定 Val best（v4 epoch 26 / v5 epoch 21），六组样本/代理完全一致，原图基准和 FAR=1% 阈值与历史实验一致。
- AU MAE 从 0.040255/0.042903/0.049391 降至 0.032938/0.031029/0.035408，相对下降 18.18%/27.67%/28.31%。105 身份分组配对 bootstrap 的三档 AU 差值区间均低于零，但它只覆盖样本不确定性且仍是同教师一致性。
- alpha=0.5 的 ECR +3.64 pp，同时身份 Top-1/TAR +2.90/+4.91 pp，隐私变差；alpha=1 Top-1/TAR −0.35/−0.54 pp，但 ECR/Macro-ECR −0.54/−1.82 pp。逐样本三点单调率从 65.34% 降至 61.16%。结论为 AU 保持改善但没有整体隐私—效用提升，不直接替代 v4。
- 本轮未重新训练、未按 Test 换 checkpoint，未补 FID/再检测率、稠密扫描或完整延迟。全部训练与评测进程结束，模型、PNG、预测数组和原始报告只保留在远端。

完整数值、配对 hash、限制和产物路径见 `results/M2_CORE1_V5_AU_CONDITIONING_RESULTS.md`；旧 v4 随机代理实验继续保留，不能与本次配对基线混用。
