# M2-Core-1 v6：轮廓损失平滑衰减

记录日期：2026-12-10。状态：**30 轮训练、best/last 审计与 v5/v6 四检查点同代理三点评测完成。**

主分支整合后保留 v6 best（epoch 21）为当前 AU/表情主结果。后续已完成 v6 best/last 的内部 Val 汇总与 Pins Val 联合、AU、FID、再检测，见 [完整 Val](M2_CGAN_VAL_RESULTS.md)；本文以下指标与历史提交仍对应原 Test 配对实验。

结论：v6 在中低 alpha 改善同教师 AU 保持，三档整体 ECR 提高，三点身份单调率改善；但 alpha=1 的 AU 基本持平，匿名档配对 TAR 上升，且部分 Macro-ECR 下降。它是表情与隐私的权衡调整，不能认定全面优于 v5。best/last 均无保存或加载错误，last 也没有全面优于 best。

## 配置与提交

- 分支：`codex/m2-contour-decay-v6`。代码/测试提交 `8971188`；配置及正式训练提交 `5676f48baef59fcae734d4559b1095b4a18f6f8d`。
- [正式配置](../../../configs/anonymizer/cgan_alpha_v6_contour_decay.yaml)：G 4,568,003 参数、base channels 32，相加 AdaIN 不变。其余模型、数据、教师、损失、代理和优化器与 v5 一致。
- 30 epochs、batch 96、BF16；正式启动核对 CelebA-HQ Train 25,441 / Val 1,500，每轮 265 updates。Val 每图 alpha=0/0.5/1，共 4,500 对。
- 轮廓系数 `3 + 9*(1-alpha)^2`，先逐图按轮廓像素及 RGB 通道归一化，再加权并对整个 batch 平均。三档系数为 12/5.25/3，理论训练平均系数 6.3。详见 [归一化与比较边界](../decisions/M2_CORE1_CONTOUR_DECAY.md)。
- 从头训练，不续训或改写 v5；best 继续按既有三档平均 Val total 选择。最终 best 为 epoch 21，last 为 epoch 30；两份均按固定外部协议评测。

## 启动前验证

- 本地只做静态编译和 diff 检查；目标测试、完整测试和 GPU 验证均在 4080s。
- 远端 Ruff 通过；102 项目标测试、140 项完整测试通过。
- batch 96 冒烟：192 张训练图、2 updates；48 张 Val×3 档；best/last、history 和预览生成成功，无 OOM。
- G 参数量、G/D state 形状及 AU 教师合同与 v5 一致；新 checkpoint 正确保存 version 2 权重/reduction 合同。
- 真实验证三档 `expression_weighted / expression` 分别为 12、5.25、3；匿名档轮廓项非零，重建项仍为零，总损失逐项重建吻合。
- 正式生成入口加载 smoke checkpoint 成功，生成 6 张源图×3 档；仅作为接口冒烟，不是性能评测。

## 完整训练及检查点核验

2026-12-10 00:40:17 +08:00 正常结束，退出码 0。30 轮、7,950 updates，纯训练累计 3,730.31 秒，验证 236.04 秒。全部 history、G/D 和优化器状态有限；每轮均核验 25,440 张实际训练图、1,500×3 对 Val、三档权重与总损失重建。训练平均轮廓系数范围 6.252239–6.338535，末轮 6.302168。

| 检查点 | epoch | updates | SHA-256 |
|---|---:|---:|---|
| best.pt | 21 | 5,565 | `562b09f539cd442df516eb15856bad12f95f87753e66843a56e5fd3f766a6a70` |
| last.pt | 30 | 7,950 | `8b18da116a86593368d7c8c81f7528cfeafd36f9b84ebb0cae00b8c16c7067ba` |

第 21 轮符合最低 Val total 保存规则，没有发现保存/加载错误。best→last 的 total 为 4.340441→4.461799，对抗项 −0.216719→0.038126，非对抗合计 4.557160→4.423673。非对抗合计最低轮为 30、AU 单项最低轮为 29；变动的判别器分数仍影响选模，不能只凭文件名认定任务最优。v5/v6 轮廓 reduction 与作用范围不同，不能直接比较两版 total。

## 同代理三点评测

评测代码 `18e8879`、配置/运行提交 `da6a701`。远端 Ruff、81 项目标测试及 147 项完整测试通过；batch 96 四模型冒烟生成 1,152 张 PNG。正式 screen `m2_cgan_v5_v6_paired_eval` 于 2026-12-10 00:50:20–01:00:45 +08:00 完成。验收脚本退出码 0，评测进程已结束，GPU 已释放。

四组为 v5 best/last 和 v6 best/last，均对应 epoch 21/30；覆盖相同 2,585 张 Pins Test、105 个身份、相同 6 张缺失几何，alpha=0/0.5/1，共 31,020 张 PNG。每个 batch 的原图身份特征、路径代理和原图 AU 只算一次，各模型使用同一个身份条件张量。固定 scratch M1 epoch 69 / M3 epoch 49、256×256 几何 canvas、缓存内脸掩码及 Val FAR=1% 阈值 `0.3777791306581295`；原图 Top-1 为 85.73%。AU 从实际保存后重新读回的 PNG 计算。

全部 12 组的样本、代理编号、checkpoint hash/epoch/合同、输出集合与预期一致。v5 best/last 共 **15,510 张图片与前次逐像素一致**，AU 预测与联合指标精确复现；源身份特征、代理向量及 AU 目标数组也完全相同。代理配对文件 SHA-256 为 `94cb99182cb0e1637906896f110ad94ffe80484ea86c2688836c926b55bcb22c`。没有依据 Test 改写任何 best/last。

### 三档完整指标

AU 是未经截断、未乘 5 的原始连续输出 MAE，越低越好；ECR/Macro-ECR 越高越好。身份 Top-1/TAR 在匿名档越低越好；alpha=0 是生成器自重建，此处身份指标提高代表原身份恢复改善。

| 检查点 | alpha | AU MAE ↓ | ECR ↑ | Macro-ECR ↑ | 身份 Top-1 | 配对 TAR |
|---|---:|---:|---:|---:|---:|---:|
| v5 best | 0 | 0.032938 | 51.57% | 33.64% | 37.21% | 67.93% |
| v6 best | 0 | 0.028994 | 57.45% | 36.45% | 41.90% | 74.47% |
| v5 last | 0 | 0.032617 | 50.44% | 35.88% | 36.91% | 68.05% |
| v6 last | 0 | 0.029773 | 56.67% | 35.28% | 41.12% | 73.89% |
| v5 best | 0.5 | 0.031029 | 48.32% | 32.95% | 22.67% | 51.88% |
| v6 best | 0.5 | 0.029377 | 52.50% | 33.92% | 22.75% | 53.31% |
| v5 last | 0.5 | 0.031521 | 48.16% | 34.65% | 22.55% | 50.87% |
| v6 last | 0.5 | 0.029608 | 53.19% | 33.72% | 22.86% | 53.27% |
| v5 best | 1 | 0.035408 | 42.48% | 28.90% | 5.84% | 20.46% |
| v6 best | 1 | 0.035518 | 48.12% | 30.24% | 5.45% | 21.62% |
| v5 last | 1 | 0.036033 | 42.09% | 28.11% | 5.65% | 19.03% |
| v6 last | 1 | 0.035879 | 48.24% | 30.88% | 5.96% | 20.97% |

### 相同轮次比较：v5 → v6

下表 AU 为相对误差降幅，负值表示变差；其余为百分点差（pp）。

| 对照 | alpha | AU 误差降幅 | ΔECR | ΔMacro-ECR | ΔTop-1 | ΔTAR |
|---|---:|---:|---:|---:|---:|---:|
| best → best | 0 | 11.97% | +5.88 | +2.81 | +4.68 | +6.54 |
| best → best | 0.5 | 5.33% | +4.18 | +0.97 | +0.08 | +1.43 |
| best → best | 1 | −0.31% | +5.65 | +1.34 | −0.39 | +1.16 |
| last → last | 0 | 8.72% | +6.23 | −0.60 | +4.22 | +5.84 |
| last → last | 0.5 | 6.07% | +5.03 | −0.94 | +0.31 | +2.40 |
| last → last | 1 | 0.43% | +6.15 | +2.77 | +0.31 | +1.93 |

- **AU：中低档有收益，强匿名端基本持平。** 按 105 个身份做配对 cluster bootstrap（5,000 次、seed 42，保持逐图加权均值），best→best 的 AU MAE 差值 95% 区间依次为 `[−0.004464, −0.003420]`、`[−0.002094, −0.001211]`、`[−0.000464, +0.000659]`；last→last 为 `[−0.003371, −0.002329]`、`[−0.002463, −0.001342]`、`[−0.000824, +0.000477]`。alpha=1 两组区间均跨零，且只有约一半样本 AU 误差下降，不能宣称该端点改善。
- **表情：整体一致性提高，但类别收益不均。** 两组对照的三档 ECR 均提高约 4.18–6.23 pp。best 的 Macro-ECR 三档小幅提高；last 在 0/0.5 档反而降低 0.60/0.94 pp，不能把整体 ECR 提高理解成所有表情都改善。ECR 是冻结 M3 的原图/匿名图预测一致率，不是 Pins 表情真值准确率。
- **隐私：没有同步改善。** 匿名两档的配对 TAR 在两组对照中均上升；同档平均原图配对余弦也都增加。best 在 alpha=1 的 Top-1 降低 0.39 pp，但 TAR 增加 1.16 pp，闭集排名改善不能抵消验证攻击指标变差。上述小差异只作描述，不宣称通过隐私统计显著性检验。
- **可控性：三点身份单调性改善。** best 的逐样本完全单调率由 61.16% 升至 68.16%，last 由 60.12% 升至 67.20%；四组聚合 Spearman 都为 −1。这里仅指原图配对身份余弦随三个 alpha 点下降，不能替代稠密扫描或证明 alpha=0 附近无断层。
- **原身份端点仍有明显缺口。** v6 best alpha=0 Top-1 提高至 41.90%，仍远低于同画布原图的 85.73%。没有实现原图旁路，也不能称为无损自重建。

### v6 best 与 last 是否选错

v6 last 相比 best，AU MAE 在三档分别增加 2.68%/0.79%/1.01%；相应配对 AU 差值区间均大于零。ECR 变化为 −0.77/+0.70/+0.12 pp，Macro-ECR 为 −1.17/−0.20/+0.64 pp。匿名两档 TAR 降低 0.04/0.66 pp，但 Top-1 增加 0.12/0.50 pp；三点单调率由 68.16% 降至 67.20%。last 有局部取舍，没有全面优于 best 的证据。

第 21 轮确实是原规则下 Val total 最低，checkpoint 中的 G/D Adam step、scheduler epoch 和历史记录均一致。当前选模规则仍受每轮变化的 D 影响，但这与文件误选不同。保留两份原始 checkpoint；若要调整选模标准，应先在内部 Val 定义固定评测器和隐私约束，不能按此次 Test 结果重命名 best。

### 归因与未覆盖项

容量和全局相加 AdaIN 未变，此次支持“保留较弱轮廓监督能够改善部分表情指标”，**不证明局部 AU 控制或身份—表情解耦已解决**。匿名档 TAR 上升与源图 RGB 轮廓仍带有身份外观约束相容，但不足以证明唯一原因；作用范围、曲线和 reduction 同时改变，不能把收益全部归于平滑性。

AU 使用训练同一教师，属于一致性诊断。bootstrap 只覆盖本次样本/身份抽样不确定性，不包含训练随机种子差异。尚未补跑多种子、等隐私水平 Val 对照、近零/稠密 alpha、Test FID/再检测、完整延迟及系统性视觉质量评测，因此不对局部边缘清晰度和零端点连续性作性能结论。Pins Val 的 FID/再检测已在后续补齐，不能混作本节 Test 质量结果。

上面的改进建议属于本阶段的研究边界。后续空间 AU、扩容、RGB 输入及结构分离实验已完成并留档；目前 cGAN 迭代结束，不继续安排训练，见[模型登记](../reference/MODEL_AND_EVALUATION_INDEX.md)。

## 首轮正式验收

首轮 265 updates 后，best/last 均核对为 epoch 1，G 参数有限，新合同与配置一致，预览已保存。完整 Val 覆盖 1,500×3 对。

首轮训练平均轮廓系数 **6.294366**，接近理论值 6.3；alpha=0 比例 **20.0708%**。未加权轮廓均值 0.425658、实际加权轮廓项 2.669609，其中零端点对整个 batch 的贡献为 1.014368。混合样本下以实际加权项为准。

| alpha | raw expression | expression_weighted | 实际系数 |
|---:|---:|---:|---:|
| 0 | 0.409690 | 4.916285 | 12 |
| 0.5 | 0.414268 | 2.174905 | 5.25 |
| 1 | 0.422598 | 1.267794 | 3 |

匿名两档轮廓项均非零，重建项仍为零。上述只是训练启动正确性验收，不能说明 v6 优于 v5。

## 正式运行

4080s 历史 screen：`m2_cgan_v6_contour_decay`，2026-12-09 23:32:54 +08:00 创建，现已结束。启动脚本 `/root/autodl-tmp/tmp/run_cgan_v6.sh` 会拒绝已有 checkpoint、报告或日志目录；启动记录保存实际提交、完整配置、配置 hash 和归一化定义，退出后保存退出码。

远端产物均相对于 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_alpha_v6_contour_decay/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v6_contour_decay.log
outputs/reports/validation/cgan_v6_training/training_start.json
outputs/reports/validation/cgan_v6_training/first_epoch_verification.json
outputs/reports/validation/cgan_v6_training/process_exit.json
checkpoints/smoke/cgan_alpha_v6_contour_decay_batch96/
outputs/reports/validation/cgan_v6_smoke/verification.json
outputs/smoke/cgan_alpha_v6_cli/
outputs/logs/m2_cgan_v6_smoke.log
outputs/logs/m2_cgan_v6_cli_smoke.log
outputs/anonymized_cgan_v5_v6_paired/{v5_best,v5_last,v6_best,v6_last}/cgan_alpha*/
outputs/reports/validation/cgan_v5_v6_paired/training_completion.json
outputs/reports/validation/cgan_v5_v6_paired/proxy_pairing.json
outputs/reports/validation/cgan_v5_v6_paired/paired_predictions.npz
outputs/reports/validation/cgan_v5_v6_paired/pins_au_comparison.json
outputs/reports/validation/cgan_v5_v6_paired/checkpoint_comparison.json
outputs/reports/joint/m2_core1_cgan_{v5_best,v5_last,v6_best,v6_last}_paired_v5_v6.{json,csv,png}
outputs/logs/m2_cgan_v5_v6_paired_eval.log
outputs/logs/m2_cgan_v5_v6_acceptance.log
```

配对入口为 `scripts/eval/compare_cgan_v4_v5.py --comparison v5-v6`，四个联合配置为 `configs/eval/joint_cgan_{v5_best,v5_last,v6_best,v6_last}_paired_v5_v6.yaml`；命令见 [远端备忘](../REMOTE_RUNBOOK.md)。一次性验收/汇总脚本保留于远端 `/root/autodl-tmp/tmp/summarize_cgan_v5_v6.py`。

数据、检查点、图片及原始报告未同步回本地。自动审批最初拒绝 GitHub 发布；用户随后明确授权推送到 `SULAWES/facial-recog-homework`，v6 独立分支已发布。训练提交始终固定为 `5676f48`，本次评测运行提交为 `da6a701`。
