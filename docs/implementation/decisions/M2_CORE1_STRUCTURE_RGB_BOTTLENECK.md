# M2-Core-1：结构跳接与 RGB 深层编码分离

## 实验目标与边界

实验名 `cgan_structure_rgb_bottleneck`。按用户要求停止完整 RGB 直通跳接、线性门控路线，不修改历史 v6 / full_rgb / gated_skips 配置、checkpoint 或产物。本次是架构、损失和选模的组合修复，不能将结果独立归因于其中一项。

结构分支使用原 v6 的 `[rgb*(1-mask), mask, contour]` 五通道编码，base channels 32，四层 128/64/32/16 跳接始终完整进入解码器，无 alpha 门控。新增 RGB 分支以 3 通道完整原图输入、base channels 16，五级下采样到 8×8；与结构 bottleneck 拼接后以 1×1 卷积融合到 256 通道，再进入原身份/AU AdaIN。RGB 分支没有任何高分辨率解码跳接；实测 G 参数 5,102,579（较 v6 增加 11.70%），D 2,761,153 不变。

“无身份结构跳接”的可验证边界是固定缓存 mask/contour 时，对内脸 RGB 像素的梯度严格为零。轮廓形状和外脸仍可能携带身份信息，不能声称完全身份无关。空间门控经拼接和卷积并不严格等于整层常数缩放，但幅值缩放不删除信息，归一化会削弱其作用；新实验直接消除该 RGB 跳接路径。

## 损失与选模

- `push_mode: continuous_linear`：`upper = (1-alpha) + alpha*calibrated_push_margin`；alpha>0 计算 `relu(source_cosine-upper)`，alpha=0 为零，按整批平均。alpha=1 上界与原 margin 对齐；记录上界、违反比例与原始 push。
- `expression_scope: alpha_zero`：仅零端点计算原图 RGB Sobel 损失；匿名档使用结构轮廓跳接与冻结 AU L1（权重 8）。重建仍只在零端点。
- `selection_metric: non_adv_total`：直接求和身份、Sobel、重建、push、AU 加权项，保留 `total` 和 adversarial 监控；best 仅由三档 Val 平均非对抗指标决定，checkpoint 显式登记选模语义，禁止混用旧合同。
- 其余以 v6 为基线：G/D 学习率、D 容量、AU 教师、校准代理、数据划分、alpha 分布、batch 96、BF16、seed 42、30 轮 cosine 预算固定。

## 第三轮硬门禁

正式运行必须在第 3 轮保存后实际退出并汇报，不因通过而自动继续。v6 同轮基线：alpha=0/0.5/1 的 raw AU L1 为 0.030621/0.031612/0.034609；同时报告 best epoch 21 与 last epoch 30 作参考。

训练前固定规则（用户已明确选择同轮 v6 高出 10% 即停）：alpha=0.5 source_cosine > 0.85，或 alpha=1 raw AU L1 > v6 第 3 轮的 1.10 倍（0.038070164749），任一触发即停；非有限指标或数据口径不符也立即阻断。比较为内部 Val 每档 1,500 图、固定路径代理，不能用 Pins Test 参与门禁。

报告含三档 source_cosine、target_cosine、raw AU L1、v6 差值、阈值及通过/失败原因。只有门禁通过、先向用户汇报后，才允许显式 resume 继续；scheduler 从首轮起按完整 30 轮创建，不能先用三轮周期。失败报告禁止恢复到第 4 轮。若恢复，记录阶段边界，不声称 persistent worker 随机状态与不中断训练逐位一致。

## 验证与产物

单元测试必须逐层验证 alpha=1 的 contour 梯度非零、内脸 RGB 梯度为零，bottleneck 的内脸 RGB 梯度非零；alpha=0.5 复制原图的 push 严格为正。另测非对抗选模不受 D 漂移影响、合同不兼容拒绝、未知 YAML 字段/非法值拒绝、第三轮无条件暂停及失败禁止续训。远端目标测试、完整 pytest、batch 96 GPU 冒烟和验证/原生生成像素一致性通过后才正式训练。

独立产物前缀为 `checkpoints/anonymizer/cgan_structure_rgb_bottleneck`、`outputs/reports/validation/cgan_structure_rgb_bottleneck*`、`outputs/anonymized_cgan_structure_rgb_bottleneck*`；原始产物仅留算力远端。只有门禁通过且完成 30 轮，才运行与 v6 best/last 同口径的 Pins Test 配对评测。未完成的阶段不得记为已验证。

## 实测结论

第三轮门禁通过且已实际暂停汇报，随后完成 30 轮与 v6 best/last 的固定 Pins 配对评测。新 best/last 均 epoch 30；如果用动态 total 则会选 epoch 23。参数增加 11.70%，完整 263 项测试和 batch 96 冒烟通过。

alpha=0 Top-1 从 v6 best 的 41.90% 提升到 53.77%；中间档 ECR +4.49 pp，但 TAR +20.08 pp；强匿名 ECR 基本持平（48.12%→47.93%），AU 增加 2.78%。新实现切断了指定像素路径并修复损失/选模定义，没有证明整体隐私与表情性能升级。低分辨率 RGB 仍可携带身份，辅助编码器的相似度上界不保证外部 M1 的 TAR；这些是解释候选，未作单因素归因。

保留该实验和完整证据，不替换 v6，不再继续 full_rgb/gated_skips 超参微调。详见 [结果与限制](../results/M2_CORE1_STRUCTURE_RGB_BOTTLENECK_RESULTS.md)。

后续按用户要求仅补齐已有权重的 [Val](../results/M2_CGAN_VAL_RESULTS.md)，联合/AU/FID/再检测和冻结资产审计已完成；没有追加训练或重选 best。整个实现与实验记录已合入 main，当前 cGAN 主结果仍为 v6，所有后续训练工作结束。
