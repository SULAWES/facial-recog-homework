# M2-Core-1 v8：基于 v6 的 64 通道容量实验

记录日期：2026-12-10。状态：**远端测试、GPU 冒烟和首轮正式验收通过，30 轮训练正在进行，尚无最终性能结论。**

## 配置与控制变量

- 分支 `codex/m2-capacity-v8`，配置及正式训练提交 `59dd48396a8e58f3c5253b94ad9574be4de50a8d`。
- [独立配置](../../../configs/anonymizer/cgan_alpha_v8_capacity64.yaml) 以 v6 为基线，仅将 G 基础通道 32→64；G 参数 4,568,003→15,882,115（3.48×），D 仍为 2,761,153 参数。
- 沿用 v6 的全局相加 AdaIN、condition dim 256、12 维 detached 原始 AU、冻结 RepVGG、AU 权重 8、轮廓实际系数 12/5.25/3 以及其他损失；不使用 v7 的空间注入。
- CelebA-HQ Train 25,441 / Val 1,500，batch 96、BF16、30 epochs、seed 42，从头训练；每轮实际训练 25,440 张、265 updates，Val 每图 0/0.5/1 共 4,500 对。
- 数据、身份校准与代理、学习率、优化器、ADA、归一化和 best 选择规则不变。详见 [容量实验决策](../decisions/M2_CORE1_CAPACITY.md)。

## 启动前验证

- 本机仅静态编译和 diff 检查，测试及模型运行全部在 4080s。
- 远端 Ruff、105 项相关测试及 168 项完整测试通过，仅有既有 AnyIO 弃用提醒。
- 配置逐项核对，只允许 G 宽度、实验名称及输出路径与 v6 不同。
- batch 96 冒烟完成 192 张训练图、2 updates、48×3 对 Val；峰值 allocated/reserved 为 **10.662/11.359 GiB**，无需降低 batch。
- 冻结教师参数和 buffers 不变，教师无参数梯度，AU 输入为 detached FP32，AU 条件编码器已更新。
- 冒烟 best/last、G/D 有限参数、Adam step 与 scheduler epoch 正确，条件合同与 v6 相同，仍为 version 2。轮廓三档实际倍率 12/5.25/3，匿名档重建项为零。
- 48 张 Val×3 档，共 **144 张 PNG 与原生生成入口逐像素一致**。冒烟权重不用于正式训练。

## 正式训练

2026-12-10 **04:57:44 +08:00** 启动 screen `m2_cgan_v8_capacity64`。启动前本地、GitHub、4080s 提交一致，远端工作树干净。配置 SHA-256 为 `fdea9b79078451edd01a4b061e04abc4bb4da0b8567009aa190592469711ff6d`，v6 基线配置 hash 同时写入启动记录。

首轮验收通过：265 updates、25,440 张实际训练图、1,500×3 对 Val；best/last 均为 epoch 1，G/D/优化器有限状态、Adam step 和 scheduler epoch 正确，G 参数量与 strict 加载吻合，预览已生成。AU 原始尺度/权重、version 2 合同、三档实际轮廓系数 12/5.25/3、匿名档重建为零及逐项 total 重建均通过。

首轮训练平均轮廓系数 **6.293563**，Val total **7.296577**、raw AU **0.032136**；纯训练/验证耗时为 **154.67/11.04 秒**。这些数值仅用于启动正确性记录，不与 v6 最终结果比较。训练继续，尚无最终选模或外部性能结论。

## 远端产物与监控

所有路径相对于远端 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_alpha_v8_capacity64/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v8_capacity64.log
outputs/reports/validation/cgan_v8_training/{training_start.json,first_epoch_verification.json,process_exit.json}
checkpoints/smoke/cgan_alpha_v8_capacity64_batch96/
outputs/reports/validation/cgan_alpha_v8_capacity64/{gpu_smoke.json,validation_inference_parity.json}
outputs/smoke/cgan_alpha_v8_capacity64_parity/
outputs/logs/m2_cgan_v8_gpu_smoke.log
outputs/logs/m2_cgan_v8_first_epoch_verification.log
```

`process_exit.json` 仅在训练进程结束后生成。启动脚本 `/root/autodl-tmp/tmp/run_cgan_v8.sh` 拒绝已有输出并固定训练提交；冒烟及首轮审计脚本为 `cgan_v8_gpu_smoke.py` / `verify_cgan_v8_first_epoch.py`，同在远端临时目录。数据、模型、图片及原始报告均留在远端。

```bash
ssh -F ~/.ssh/config -t autodl-face-homework-4080s 'screen -r m2_cgan_v8_capacity64'
```

按 `Ctrl+A`，再按 `D` 脱离，训练继续。只看日志也可用：

```bash
ssh -F ~/.ssh/config autodl-face-homework-4080s \
  'tail -f /root/autodl-tmp/facial-recog-homework/outputs/logs/m2_cgan_v8_capacity64.log'
```

训练后需审计 best/last，再与 v6 使用同一代理身份做三点评测；当前不预判容量收益。
