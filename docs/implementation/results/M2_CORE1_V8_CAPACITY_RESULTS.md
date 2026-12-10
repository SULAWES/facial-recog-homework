# M2-Core-1 v8：基于 v6 的 64 通道容量实验

记录日期：2026-12-10。状态：**30 轮训练、best/last 审计及 v6/v8 四检查点同代理三点评测全部完成。**

结论：扩容后 AU 基本持平、整体 ECR 变化较小，Macro-ECR 在两组检查点对照中均提高；隐私没有同步改善，不默认替换 v6。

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

首轮训练平均轮廓系数 **6.293563**，Val total **7.296577**、raw AU **0.032136**；纯训练/验证耗时为 **154.67/11.04 秒**。这些数值仅用于启动正确性记录，不与 v6 最终结果比较。

## 完整训练与检查点审计

2026-12-10 **06:17:59 +08:00** 正常完成，退出码 0。30 轮、7,950 updates；纯训练累计 **4,410.91 秒**，验证 **315.19 秒**。完整 history、G/D 和优化器状态有限；每轮样本数、三档实际轮廓系数与逐项总损失重建通过。训练平均轮廓系数范围 6.254328–6.340733，末轮 6.302168。

| 检查点 | epoch | updates | Val total | Val raw AU | SHA-256 |
|---|---:|---:|---:|---:|---|
| best.pt | 22 | 5,830 | 3.908066 | 0.021197 | `022e17011df35d828c1747830d3d493b076970f03d86ca1a490fa8882475c826` |
| last.pt | 30 | 7,950 | 4.187293 | 0.020932 | `8a50566da699197bcdd29380871efc5a3e77692f18a81bd49a31619262f34382` |

第 22 轮符合最低三档平均 Val total 的保存规则，没有发现保存轮次错误。best→last 的非对抗合计 4.277436→4.199571，但对抗项 −0.369370→−0.012278，使 total 回升；非对抗合计最低为第 30 轮，AU 单项最低为第 28 轮。变动的 D 仍影响选模，不等于文件误选。版本 2 条件合同、AU 教师 hash/尺度/权重和实际训练配置均一致。v6 best 为第 21 轮，所以 best→best 是同选模规则比较；两版 last 都是第 30 轮，提供相同训练轮数的对照。

## 配对评测协议与验证

评测代码/测试提交 `b72bca4`，配置及正式运行提交 `e6122b2`。仅扩展评测入口及四份独立联合配置，模型和训练配置未修改。本机只做静态检查；4080s 上 Ruff、100 项相关测试与全部 179 项测试通过。

batch 96 冒烟生成四模型×三档×96 张，共 1,152 张 PNG；v8 best/last 共 576 张与原生推理逐像素一致。峰值 allocated/reserved 为 5.705/9.424 GiB。

正式覆盖相同 2,585 张 Pins Test、105 个身份、同样 6 张缺失几何，alpha=0/0.5/1。四模型共享每批源身份特征、路径代理、原图 AU 和身份条件张量。固定 scratch M1 epoch 69 / M3 epoch 49、256×256 几何画布、原内脸掩码与 Val FAR=1% 阈值 `0.3777791306581295`；原图 Top-1 85.73%。AU 在 PNG 保存后重新读回计算，使用未截断、未乘 5 的原始连续输出。

## 同代理三点评测结果

2026-12-10 **15:20:37–15:32:57 +08:00** 完成四检查点生成、联合评测和最终验收，共 **31,020 张 PNG**。12 组输出集合、manifest、checkpoint hash/epoch/合同、Adam step 和 scheduler epoch 均通过。v6 best/last 的 **15,510 张图片、AU 数组、全部联合指标与单调性精确复现**；源身份特征、代理向量和 AU 目标也与旧评测完全相同。

代理配对 SHA-256：`94cb99182cb0e1637906896f110ad94ffe80484ea86c2688836c926b55bcb22c`。未依据 Test 改写或重命名任何 best/last。评测与验收进程均已结束，GPU 已释放。

AU MAE 越低越好，ECR/Macro-ECR 越高越好。匿名档身份 Top-1/TAR 越低越好；alpha=0 为自重建端点，身份恢复需单独解释。ECR 为逐图预测一致率，Macro-ECR 按原图预测中出现的表情类别分别计算一致率后等权平均。

| 检查点 | alpha | AU MAE ↓ | ECR ↑ | Macro-ECR ↑ | 身份 Top-1 | 配对 TAR |
|---|---:|---:|---:|---:|---:|---:|
| v6 best | 0 | 0.028994 | 57.45% | 36.45% | 41.90% | 74.47% |
| v8 best | 0 | 0.029145 | 56.94% | 39.47% | 41.24% | 74.85% |
| v6 last | 0 | 0.029773 | 56.67% | 35.28% | 41.12% | 73.89% |
| v8 last | 0 | 0.029617 | 57.56% | 37.02% | 40.31% | 75.98% |
| v6 best | 0.5 | 0.029377 | 52.50% | 33.92% | 22.75% | 53.31% |
| v8 best | 0.5 | 0.029708 | 51.64% | 36.67% | 23.87% | 53.69% |
| v6 last | 0.5 | 0.029608 | 53.19% | 33.72% | 22.86% | 53.27% |
| v8 last | 0.5 | 0.029927 | 52.77% | 36.62% | 23.83% | 54.20% |
| v6 best | 1 | 0.035518 | 48.12% | 30.24% | 5.45% | 21.62% |
| v8 best | 1 | 0.035500 | 47.31% | 35.74% | 6.65% | 22.44% |
| v6 last | 1 | 0.035879 | 48.24% | 30.88% | 5.96% | 20.97% |
| v8 last | 1 | 0.036126 | 48.59% | 35.93% | 5.92% | 21.01% |

### v6 → v8 的变化

AU 为相对误差变化（正值更差），其余为百分点差（pp）。best 对照的轮次为 21→22，last 对照均为第 30 轮。

| 对照 | alpha | AU 误差变化 | ΔECR | ΔMacro-ECR | ΔTop-1 | ΔTAR |
|---|---:|---:|---:|---:|---:|---:|
| best → best | 0 | +0.52% | −0.50 | +3.02 | −0.66 | +0.39 |
| best → best | 0.5 | +1.13% | −0.85 | +2.75 | +1.12 | +0.39 |
| best → best | 1 | −0.05% | −0.81 | +5.49 | +1.20 | +0.81 |
| last → last | 0 | −0.52% | +0.89 | +1.74 | −0.81 | +2.09 |
| last → last | 0.5 | +1.08% | −0.43 | +2.90 | +0.97 | +0.93 |
| last → last | 1 | +0.69% | +0.35 | +5.05 | −0.04 | +0.04 |

- **AU 基本持平。** 两组对照的三档相对变化都在约 1.13% 以内。105 个身份配对 bootstrap（5,000 次、seed 42，逐图加权）的六组 MAE 差值 95% 区间全部跨零，不能宣称 AU 保持改善。
- **Macro-ECR 是主要收益。** best 三档提高 3.02/2.75/5.49 pp，last 提高 1.74/2.90/5.05 pp。类别等权平均的一致性有改善，但整体 ECR 只小幅波动（绝对差均不足 0.90 pp），不能说所有表情或整体准确率提升。这里没有人工表情真值，也没有对 ECR/Macro-ECR 做显著性检验。
- **隐私没有稳定收益。** best 的匿名两档 Top-1、TAR 和平均配对余弦均上升；last 的 alpha=0.5 同样变差，alpha=1 的 Top-1/TAR 基本持平。隐私差异仅作描述，不宣称统计显著。
- **三点身份单调性未改善。** best 从 68.16% 降到 66.11%，last 从 67.20% 降到 66.73%。
- **零端点仍有缺口。** v8 best/last 的 alpha=0 Top-1 为 41.24%/40.31%，均略低于对应 v6，远低于原图 85.73%；配对 TAR 上升不能替代闭集身份恢复指标。

### v8 best 与 last 是否误选

第 22 轮确为原 Val total 规则最低，两份文件的 hash、轮次与状态正确。last 相比 best 的 AU MAE 三档增加 **1.62%/0.73%/1.76%**，相应配对区间均大于零；ECR 增加 0.62/1.12/1.28 pp，Macro-ECR 变化为 −2.45/−0.05/+0.20 pp。alpha=1 的 Top-1/TAR 分别降低 0.74/1.43 pp，alpha=0.5 TAR 却增加 0.50 pp。

last 有不同取舍，没有全面优于 best；改用 last 也不能得出扩容改善 AU 的结论。保留两份原始 checkpoint，不依据 Test 重命名 best。

### 实验结论与限制

**G 参数扩大至 3.48 倍后，AU 和整体 ECR 收益有限，主要改善的是 Macro-ECR，隐私未同步改善。** 不默认用 v8 替换 v6；v8 作为“扩容改善类别平均表情一致性，但未突破 AU/隐私权衡”的对照保留。

本轮固定 30 轮、单个训练种子，未做等隐私水平比较；AU 是训练同教师一致性，ECR/Macro-ECR 是冻结 M3 的预测一致性，不能替代人工表情标签。bootstrap 不涵盖训练种子不确定性。尚未补跑稠密 alpha、FID、完整延迟或系统性视觉质量评测。结果只能说明当前设置下单纯加宽未带来明显综合收益，不能据此证明瓶颈来自数据集或排除其他容量/训练方案。

## 远端产物与复现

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
outputs/reports/validation/cgan_v6_v8_eval_smoke/gpu_smoke.json
outputs/anonymized_cgan_v6_v8_paired/{v6_best,v6_last,v8_best,v8_last}/cgan_alpha*/
outputs/reports/validation/cgan_v6_v8_paired/{training_completion.json,proxy_pairing.json}
outputs/reports/validation/cgan_v6_v8_paired/{paired_predictions.npz,pins_au_comparison.json,checkpoint_comparison.json}
outputs/reports/joint/m2_core1_cgan_{v6_best,v6_last,v8_best,v8_last}_paired_v6_v8.{json,csv,png}
outputs/logs/m2_cgan_v6_v8_{paired_eval,acceptance}.log
```

`process_exit.json` 已记录正常完成。启动脚本 `/root/autodl-tmp/tmp/run_cgan_v8.sh` 拒绝已有输出并固定训练提交；冒烟及首轮审计脚本为 `cgan_v8_gpu_smoke.py` / `verify_cgan_v8_first_epoch.py`，同在远端临时目录。数据、模型、图片及原始报告均留在远端。

训练 screen 已结束，保留日志可用以下命令查看：

```bash
ssh -F ~/.ssh/config autodl-face-homework-4080s \
  'tail -n 30 /root/autodl-tmp/facial-recog-homework/outputs/logs/m2_cgan_v8_capacity64.log'
```

评测已完成，数值以远端 `checkpoint_comparison.json` 和四份联合报告为准。配对与联合命令见 [远端备忘](../REMOTE_RUNBOOK.md)，验收脚本为 `/root/autodl-tmp/tmp/summarize_cgan_v6_v8.py`。
