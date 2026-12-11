# M2 cGAN Val 补齐口径

用户已结束 cGAN 训练与架构迭代；本轮仅评测既有 checkpoint。范围为当前基准 v6 与结构/RGB 分离模型各 best/last，alpha=0/0.5/1。不补跑 M1/M3 独立报告、传统匿名化、ControlNet 或历史 cGAN 全系列，不进行新训练或根据本次 Val 重选权重。

## 两类 Val 分开记录

- CelebA-HQ 内部 Val：已有固定 1,500 张×三档。读取各实际 checkpoint epoch 对应 history，整理 source/target cosine、raw AU、损失与选模指标；保留 v6 total 和结构/RGB non_adv_total 的原规则。
- Pins Val：`splits.csv` 的 2,616 张中，2,604 张有几何缓存，12 张按共同子集跳过，105 个身份。与 Train/Test 路径不相交，使用 256×256 canvas 和缓存内脸掩码。

四检查点共享每批原图特征、路径代理、原图 AU 与身份条件。新报告、PNG、质量参考与再检测缓存均写入独立 `outputs/val/` 和 `outputs/reports/val/`；旧模型、训练配置和 Test 报告 hash 在运行前冻结，结束时核验不变。

## 指标与边界

- 联合指标：冻结 scratch M1 epoch 69 / M3 epoch 49，Top-1/5、配对 cosine、TAR、ECR/Macro-ECR、置信筛选指标和三点逐样本单调性。
- FAR=1% 阈值仍来自原始 Pins Val；本轮也在 Val 报告，因此显式记录 `evaluated_on_calibration_set: true`，不能称为独立测试性能。
- AU：从最终 PNG 重读，由同一冻结 FP32 LibreFace 教师计算 raw L1、逐 AU L1；这是训练教师一致性诊断，不是独立表情真值。
- 质量：Clean-FID 对照同一 Val canvas 参考集，及冻结 MediaPipe 的人脸再检测率。参考缓存如混入其他集合图片必须报错。
- 延迟只保留生成日志的诊断值，不把它当成独立端到端基准；三点评测不替代稠密扫描。

CelebA-HQ 内部 Val 已用于训练选模，Pins Val 已用于 FAR 标定；两者是不同数据集。历史 Pins Test 已被分析。本次补齐报告不会恢复任何集合的“未触碰”属性，也不会形成新的训练种子证据。

## 验收顺序

本地静态与严格配置 → 远端 Ruff、目标测试、完整 pytest → batch 96 配对推理及原生 CLI 像素一致性、batch 256 联合入口、batch 64 FID 特征冒烟 → 冻结资产 → screen 正式运行 → 逐图集合/尺寸/hash、四份联合报告、十二组质量和 AU 交叉验收。

入口 `scripts/eval/compare_cgan_structure_rgb.py --split val`，四份 `configs/eval/joint_val_*.yaml`，质量配置 `configs/eval/quality_cgan_val.yaml`；最终审计入口 `scripts/eval/audit_cgan_val.py`。所有原始产物仅保存在算力远端。

2026-12-10 按上述协议全部完成：282 项测试、正式 batch 冒烟、3,456 张原生像素一致性与完整 Val 审计通过，168 份冻结文件未变。结果表见 [Val 结果](../results/M2_CGAN_VAL_RESULTS.md)。结构/RGB 的部分质量和中间档 ECR 收益伴随隐私代价，强匿名 ECR/AU 未改善；不重选权重、不启动后续 cGAN 训练。

## 预训练 M3 补充验证

2026-12-11 应用户要求另行验证预训练 M3：固定上述 v6 best / 结构-RGB best 的 Val 三档 PNG，并包含对应 Test 三档，比较 scratch epoch 49 与预训练 ResNet-34 epoch 39。该追加实验只更换 M3 包，不改旧配置、旧报告、M1 或生成图；原协议中的 scratch 仍是主口径。ECR 是各评测器内部的前后标签一致率，FER 官方 Test 准确率不能作为其上界或直接校正系数。Pins 无人工表情真值，评测器差异只说明分数敏感性；协议、共同高置信子集与结果见[双 M3 验证](../results/M2_CGAN_M3_EVALUATOR_RESULTS.md)。
