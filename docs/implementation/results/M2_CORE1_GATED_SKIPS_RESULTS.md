# M2-Core-1：内脸跳接门控结果

记录日期：2026-12-10。当前代码、测试与 GPU 冒烟通过，准备正式训练；尚无性能结果。

配置为 [cgan_full_rgb_gated_skips](../../../configs/anonymizer/cgan_full_rgb_gated_skips.yaml)，直接基线为完整 RGB 输入实验，只增加内脸跳接门控。G 4,568,003 / D 2,761,153 参数，Train 25,441 / Val 1,500，batch 96、BF16、seed 42、30 epochs。从头训练；[设计和限制](../decisions/M2_CORE1_GATED_SKIPS.md)。

## 训练前验证

本地编译、严格配置加载、diff 与 116 条相对文档链接检查通过。远端 Ruff、151 项目标测试和完整 218 项测试通过，仅既有 AnyIO 弃用提醒。验证了 alpha=0 前向逐值相同、alpha=1 四层内脸跳接抑制、外区跳接保持、深层原始内脸梯度存在、参数与初始化不变、全部训练/Val/预览入口传入正确 alpha，以及不兼容合同双向拒绝恢复。

GPU 冒烟采用正式 batch 96：192 张训练图 / 2 updates、48×3 对 Val；峰值 allocated/reserved 7.687/9.592 GiB。教师参数/buffers 不变、无梯度；AU 条件为 detached FP32、AU 编码器更新；checkpoint/优化器/scheduler 状态通过，144 张 Val 与原生生成 PNG 逐像素相同。代码提交 `6f05ce0`，配置提交 `86836c3`。

## 远端产物

全部原始产物保留算力远端 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_full_rgb_gated_skips/
checkpoints/smoke/cgan_full_rgb_gated_skips_batch96/
outputs/logs/m2_cgan_full_rgb_gated_skips{,_eval}.log
outputs/reports/validation/cgan_full_rgb_gated_skips{,_training,_eval_smoke,_paired}/
outputs/anonymized_cgan_full_rgb_gated_skips_paired/{full_rgb_best,full_rgb_last,gated_skips_best,gated_skips_last}/
outputs/reports/joint/m2_core1_cgan_*_skip_comparison.{json,csv,png}
```
