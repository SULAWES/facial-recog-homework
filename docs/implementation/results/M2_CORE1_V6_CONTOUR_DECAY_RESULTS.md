# M2-Core-1 v6：轮廓损失平滑衰减

记录日期：2026-12-09。状态：**代码与配置验证完成，正式训练已通过 screen 启动；尚未完成训练或性能评测。**

## 配置与提交

- 分支：`codex/m2-contour-decay-v6`。代码/测试提交 `8971188`；配置及正式训练提交 `5676f48baef59fcae734d4559b1095b4a18f6f8d`。
- [正式配置](../../../configs/anonymizer/cgan_alpha_v6_contour_decay.yaml)：G 4,568,003 参数、base channels 32，相加 AdaIN 不变。其余模型、数据、教师、损失、代理和优化器与 v5 一致。
- 30 epochs、batch 96、BF16；沿用 CelebA-HQ Train 25,441 / Val 1,500，预计每轮 265 updates。Val 每图 alpha=0/0.5/1，共 4,500 对。
- 轮廓系数 `3 + 9*(1-alpha)^2`，先逐图按轮廓像素及 RGB 通道归一化，再加权并对整个 batch 平均。三档系数为 12/5.25/3，理论训练平均系数 6.3。详见 [归一化与比较边界](../decisions/M2_CORE1_CONTOUR_DECAY.md)。
- 从头训练，不续训或改写 v5；best 继续按既有三档平均 Val total 选择。尚无 best epoch 或外部性能结论。

## 启动前验证

- 本地只做静态编译和 diff 检查；目标测试、完整测试和 GPU 验证均在 4080s。
- 远端 Ruff 通过；102 项目标测试、140 项完整测试通过。
- batch 96 冒烟：192 张训练图、2 updates；48 张 Val×3 档；best/last、history 和预览生成成功，无 OOM。
- G 参数量、G/D state 形状及 AU 教师合同与 v5 一致；新 checkpoint 正确保存 version 2 权重/reduction 合同。
- 真实验证三档 `expression_weighted / expression` 分别为 12、5.25、3；匿名档轮廓项非零，重建项仍为零，总损失逐项重建吻合。
- 正式生成入口加载 smoke checkpoint 成功，生成 6 张源图×3 档；仅作为接口冒烟，不是性能评测。

## 正式运行

4080s screen：`m2_cgan_v6_contour_decay`，2026-12-09 23:32:54 +08:00 创建。启动脚本 `/root/autodl-tmp/tmp/run_cgan_v6.sh` 会拒绝已有 checkpoint、报告或日志目录；启动记录保存实际提交、完整配置、配置 hash 和归一化定义，退出后保存退出码。

远端产物均相对于 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_alpha_v6_contour_decay/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v6_contour_decay.log
outputs/reports/validation/cgan_v6_training/training_start.json
outputs/reports/validation/cgan_v6_training/process_exit.json
checkpoints/smoke/cgan_alpha_v6_contour_decay_batch96/
outputs/reports/validation/cgan_v6_smoke/verification.json
outputs/smoke/cgan_alpha_v6_cli/
outputs/logs/m2_cgan_v6_smoke.log
outputs/logs/m2_cgan_v6_cli_smoke.log
```

数据、检查点、图片及原始报告未同步回本地。源码/配置提交已在本地与 4080s 一致；GitHub 推送因自动审批未确认该具体仓库的发布授权而暂停，等待用户选择，不影响训练。
