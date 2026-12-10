# M2-Core-1：结构跳接与 RGB 深层分离结果

记录日期：2026-12-10。当前代码、测试和 GPU 冒烟通过，准备前三轮诊断训练；未运行 Pins Test。

[设计与门禁](../decisions/M2_CORE1_STRUCTURE_RGB_BOTTLENECK.md)；[独立配置](../../../configs/anonymizer/cgan_structure_rgb_bottleneck.yaml)。结构 base 32、RGB semantic base 16；与 v6 相同的 Train 25,441 / Val 1,500、batch 96、BF16、seed 42、30 轮预算。新实验组合改变架构、连续 push、匿名档 Sobel 和 best 选模，不能声称单变量归因。

代码提交 `14c4551`、配置提交 `0e30b8d`。178 项目标测试、完整 245 项测试及 Ruff 通过，仅既有 AnyIO 弃用提醒；本地编译、严格配置加载、文档相对链接和 diff 检查通过。历史 v6 / full_rgb / gated_skips 配置与产物未修改。

G 参数 5,102,579，相比 v6 4,568,003 增加 534,576（11.70%）；D 仍为 2,761,153。batch 96 GPU 冒烟为 192 张训练图 / 2 updates、48×3 对 Val；峰值 allocated/reserved 为 7.758/9.689 GiB。实际结构输入内脸 RGB 严格为零，结构与 RGB 编码器均更新；AU 教师参数/buffers 冻结、无梯度，AU 条件 detached FP32。非对抗选模、连续 push 和匿名档 Sobel 为零检查通过，144 张 Val/原生生成 PNG 逐像素一致。

第三轮必须实际退出并汇报三档 source_cosine、target_cosine、raw AU L1。门禁为 alpha=0.5 source_cosine > 0.85 或 alpha=1 raw AU L1 > 同轮 v6 的 1.10 倍即停；v6 第三轮 AU 基准 0.034609240681，上限 0.038070164749。只有通过且先汇报后才允许继续，失败不做后续训练或 Pins Test。

独立远端产物（相对 `/root/autodl-tmp/facial-recog-homework`）：

```text
checkpoints/anonymizer/cgan_structure_rgb_bottleneck/
checkpoints/smoke/cgan_structure_rgb_bottleneck_batch96/
outputs/reports/validation/cgan_structure_rgb_bottleneck/
outputs/reports/validation/cgan_structure_rgb_bottleneck_training/
outputs/logs/m2_cgan_structure_rgb_bottleneck*.log
```
