# M2-Core-1：结构跳接与 RGB 深层分离结果

记录日期：2026-12-10。当前代码、测试和 GPU 冒烟通过，前三轮诊断已实际暂停并通过门禁，已汇报后恢复续训；未运行 Pins Test。

[设计与门禁](../decisions/M2_CORE1_STRUCTURE_RGB_BOTTLENECK.md)；[独立配置](../../../configs/anonymizer/cgan_structure_rgb_bottleneck.yaml)。结构 base 32、RGB semantic base 16；与 v6 相同的 Train 25,441 / Val 1,500、batch 96、BF16、seed 42、30 轮预算。新实验组合改变架构、连续 push、匿名档 Sobel 和 best 选模，不能声称单变量归因。

代码提交 `14c4551`、配置提交 `0e30b8d`。178 项目标测试、完整 245 项测试及 Ruff 通过，仅既有 AnyIO 弃用提醒；本地编译、严格配置加载、文档相对链接和 diff 检查通过。历史 v6 / full_rgb / gated_skips 配置与产物未修改。

G 参数 5,102,579，相比 v6 4,568,003 增加 534,576（11.70%）；D 仍为 2,761,153。batch 96 GPU 冒烟为 192 张训练图 / 2 updates、48×3 对 Val；峰值 allocated/reserved 为 7.758/9.689 GiB。实际结构输入内脸 RGB 严格为零，结构与 RGB 编码器均更新；AU 教师参数/buffers 冻结、无梯度，AU 条件 detached FP32。非对抗选模、连续 push 和匿名档 Sobel 为零检查通过，144 张 Val/原生生成 PNG 逐像素一致。

第三轮必须实际退出并汇报三档 source_cosine、target_cosine、raw AU L1。门禁为 alpha=0.5 source_cosine > 0.85 或 alpha=1 raw AU L1 > 同轮 v6 的 1.10 倍即停；v6 第三轮 AU 基准 0.034609240681，上限 0.038070164749。只有通过且先汇报后才允许继续，失败不做后续训练或 Pins Test。

正式诊断训练于 2026-12-10 20:23:43 +08:00 启动。训练提交 `e1d0b3fd2c4d13415b426589e497bdff6ffbf25b`，三端一致且远端工作树干净；配置 SHA-256 `253926877750959934005c2ef0a592d68973ba24e1a5459b440cbe8f4f781f26`。使用 screen `m2_cgan_structure_rgb_bottleneck_diagnostic`，scheduler 按 30 轮创建，但第 3 轮无条件退出。用户已明确选择 AU 高出同轮 v6 10% 即停，与启动配置一致。

## 第三轮诊断（已验证）

20:30:09 +08:00 正常退出，3 epochs / 795 updates，best epoch 3（`non_adv_total=5.246352`）。有限状态、优化器 step、scheduler `T_max=30 / last_epoch=3`、数据计数、匿名档 Sobel/重建为零、损失逐项重建与门禁合同均通过。第 3 轮独立 checkpoint SHA-256：`afabde289d68b735d508a3c8bc8b7e72acd8ca0449141f81148ea677aba28e73`。

| alpha | v6 source cos | 新 source cos | v6 target cos | 新 target cos | v6 raw AU | 新 raw AU |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.587039 | 0.629067 | 0.587039 | 0.629067 | 0.030621 | 0.026433 |
| 0.5 | 0.410940 | 0.451073 | 0.606507 | 0.619471 | 0.031612 | 0.028845 |
| 1 | 0.241770 | 0.272659 | 0.606825 | 0.591198 | 0.034609 | 0.031392 |

alpha=0.5 source_cosine 0.451073 < 0.85；alpha=1 raw AU 0.031392 < 0.038070 上限，比同轮 v6 低约 9.30%。门禁通过，已先向用户汇报，再允许恢复。匿名档 source_cosine 略高于同轮 v6，不能认定隐私改善；v6 best/last alpha=1 AU 0.024355/0.023690 仅作不同预算参考。

匿名档 source 上界实际为 0.675502 / 0.351004；第三轮 alpha=0.5 push=0.001166，违反上界比例 3.20%，不是旧的恒零约束。原图复制在相同 margin 下的中间档 raw push 约 0.324498。保留诊断检查点和报告，不覆盖阶段证据。续训沿用标准 CLI resume 与 30 轮 scheduler，不声称 persistent worker RNG 与不中断训练逐位相同。

配对评测新增非对抗选模复核和三轮暂停/续训证据审计；隔离工作树 Ruff、140 项目标测试、完整 263 项测试通过。固定四份配置比较 v6 / 新模型各 best、last，沿用共同 Pins Test 2,585 图和冻结 scratch M1/M3；尚未执行 Test 生成。

20:32:30 +08:00 已从保留的第 3 轮检查点恢复，训练代码仍为 `e1d0b3f`，screen 为 `m2_cgan_structure_rgb_bottleneck_continue`；独立记录 `continuation_start.json` / `continuation_exit.json`，不覆盖第三轮退出证据。

独立远端产物（相对 `/root/autodl-tmp/facial-recog-homework`）：

```text
checkpoints/anonymizer/cgan_structure_rgb_bottleneck/
checkpoints/smoke/cgan_structure_rgb_bottleneck_batch96/
outputs/reports/validation/cgan_structure_rgb_bottleneck/
outputs/reports/validation/cgan_structure_rgb_bottleneck_training/
outputs/logs/m2_cgan_structure_rgb_bottleneck*.log
```
