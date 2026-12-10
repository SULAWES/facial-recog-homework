# M2-Core-1：完整 RGB 输入结果

记录日期：2026-12-10。当前状态：代码、测试与 GPU 冒烟已通过，尚未开始正式训练，暂无性能结论。

## 配置与数据边界

- 分支 `codex/m2-full-rgb-input`；[配置](../../../configs/anonymizer/cgan_full_rgb_input.yaml) 以 v6 为基线，只增加 `model.rgb_input: full_rgb` 并修改实验名/独立路径。
- G 4,568,003 / D 2,761,153 参数；CelebA-HQ Train 25,441、内部 Val 1,500；batch 96、BF16、30 epochs、seed 42，从头训练。
- 三档 alpha=0/0.5/1；冻结 AU 教师、身份代理和全部损失沿用 v6。实验设计与兼容边界见 [决策](../decisions/M2_CORE1_FULL_RGB_INPUT.md)。

## 验证与运行

本地静态编译、严格配置加载、全部相对 Markdown 链接和 diff 检查已通过。远端 Ruff、132 项直接相关测试及完整 197 项测试通过（仅既有 AnyIO 弃用提醒）。batch 96 GPU 冒烟通过：192 张训练图、2 updates、48×3 对 Val；峰值 allocated/reserved 为 7.682/9.119 GiB。教师参数与 buffers 不变、AU 条件 detached FP32、AU 编码器更新，输入 hook 确认内脸 RGB 非零，G/D/优化器与 schema version 4 输入合同正确。144 张 Val/原生生成 PNG 逐像素一致。正式训练及配对评测尚未运行。

## 独立远端产物

以下相对于 `/root/autodl-tmp/facial-recog-homework`，不下载数据、模型、图片或原始报告：

```text
checkpoints/anonymizer/cgan_full_rgb_input/{best.pt,last.pt,history.json}
checkpoints/smoke/cgan_full_rgb_input_batch96/
outputs/logs/m2_cgan_full_rgb_input.log
outputs/reports/validation/cgan_full_rgb_input/
outputs/reports/validation/cgan_full_rgb_input_training/
outputs/anonymized_cgan_full_rgb_input_paired/{masked_rgb_best,masked_rgb_last,full_rgb_best,full_rgb_last}/
outputs/reports/validation/cgan_full_rgb_input_paired/
outputs/reports/joint/m2_core1_cgan_*_input_comparison.{json,csv,png}
```
