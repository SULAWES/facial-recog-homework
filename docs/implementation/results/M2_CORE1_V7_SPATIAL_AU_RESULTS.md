# M2-Core-1 v7：AU 区域空间调制

记录日期：2026-12-10。状态：**30 轮训练、best/last 审计及 v6/v7 四检查点同代理三点评测完成。**

结论：这版空间调制未改善 AU 与整体 ECR；last 有部分隐私收益，但代价是更高的 AU 误差。继续保留 v6 best 作为 AU/表情主结果，v7 作为未获预期收益的消融记录。

## 配置与实现

- 分支 `codex/m2-spatial-au-v7`；代码/测试提交 `485df74`，配置及正式训练提交 `ad870d9f3f0208f131b74216c7ea694df68e5bad`。
- [独立配置](../../../configs/anonymizer/cgan_alpha_v7_spatial_au.yaml)：base channels 32、batch 96、BF16、30 epochs，从头训练。CelebA-HQ Train 25,441 / Val 1,500，预期每轮 265 updates；Val 每图 0/0.5/1 三档。
- 身份保持全局 AdaIN；原始 AU 按眉眼、鼻颊、嘴部三组，在五个解码层作空间调制，瓶颈仅保留身份条件。G 4,436,419 参数，比 v6 少 2.88%，D 不变。
- AU 教师、权重 8、v6 轮廓 12/5.25/3 的实际系数、其余损失、数据划分、身份校准/代理和优化器均不变；best 继续按三档平均 Val total 选择。详见 [设计记录](../decisions/M2_CORE1_SPATIAL_AU.md)。

## 启动前验证

- 本地仅静态编译及 diff/文档检查；测试和模型运行均在 4080s。
- 远端 Ruff、117 项相关目标测试、158 项完整测试通过（仅既有 AnyIO 弃用提醒）。
- 全量 26,941 张训练来源几何预检通过。眉眼/鼻颊/嘴部的零区域计数为 0/1/21，均按原掩码保留零调制，不改变样本集。
- 正式 batch 96 冒烟完成 192 张训练图、2 updates、48×3 对 Val，以及 best/last 保存；无 OOM。峰值 allocated/reserved 为 **8.347/11.025 GiB**。
- 教师 state 与 buffers 不变、无教师参数梯度，AU 输入为 detached FP32，AU 编码器已更新；checkpoint 保存 version 3 区域合同。
- 48 张内部 Val 的三档共 **144 张 PNG 与原生生成入口逐像素一致**。三档轮廓实际系数仍为 12/5.25/3，匿名档重建项仍为零。
- 首次冒烟在生成入口发现区域图漏传，修复后在新的 `r2` 目录完整重跑通过；原诊断产物保留，正式训练没有使用 smoke 权重。

## 完整训练与检查点核验

2026-12-10 03:00:10 +08:00 正常结束，退出码 0。30 轮、7,950 updates；纯训练累计 3,935.81 秒，验证 275.89 秒。完整 history、G/D/优化器状态有限，样本数、每轮三档轮廓实际系数 12/5.25/3 与逐项总损失均通过审计。训练平均轮廓系数范围 6.259411–6.349796，末轮 6.309181。

| 检查点 | epoch | updates | Val total | Val raw AU | SHA-256 |
|---|---:|---:|---:|---:|---|
| best.pt | 20 | 5,300 | 4.230248 | 0.022278 | `d9a26622e1738dc9e431123e5be90c292496d8dc54fb53a0f8400387cb231383` |
| last.pt | 30 | 7,950 | 4.449301 | 0.021799 | `e23a2f4a10d57e96608823fa6e69e029be1aa1799b26e40a34a567c03ee906e6` |

第 20 轮符合最低三档平均 Val total 的保存规则，version 3 空间条件合同与 AU 教师 hash/尺度一致。best→last 的非对抗合计 4.554665→4.400001，但对抗项 −0.324417→0.049300，使 total 排序相反；非对抗合计最低为第 30 轮，AU 单项最低为第 28 轮。变动的 D 影响选模，不等于 checkpoint 保存错误。v6 best 为第 21 轮，因此 best→best 是同选模规则比较；两版 last 都是第 30 轮，是相同训练轮数的补充对照。

## 评测协议与入口验证

评测代码/测试提交 `99bec6f`，配置提交 `4fb2bfc`，零区域边界修复及最终评测提交 `533dace`。扩展配对入口和四份独立联合配置，模型参数、损失、训练配置与 checkpoint 未修改。本机仅静态检查；初次 100 项目标测试与 166 项完整测试通过，边界修复后 Ruff、29 项直接相关测试和全部 167 项测试通过。

batch 96 四模型×三档冒烟生成 1,152 张 PNG；v7 best/last 各 96×3 张，共 576 张与原生推理逐像素一致，峰值 allocated/reserved 为 3.202/5.273 GiB。首次正式评测于 2026-12-10 03:44:01 +08:00 启动，生成 1,728 张源图对应的结果后，被后续样本的全零区域检查中止；以下正式结果以修复后完整重跑为准。

全量 Pins 几何预检：眉眼/鼻颊/嘴部零区域分别为 1/1/16 张，其中 1 张三区域均与已有内脸掩码无交集。修复仅允许该情况按既有 `zero_no_fallback` 合同返回全零空间调制；仍拒绝空内脸掩码、无效眼距及非有限坐标。不扩大掩码，不补造区域，不丢弃该样本，不修改 checkpoint。训练集此前没有三区域全零样本，训练前向数值未受影响。

修复后真实 batch 96 包含该特殊样本，best/last 三档共 576 张 GPU 生成通过，95 张普通图×2 检查点×3 档共 **570 张与修复前逐像素一致**；峰值 allocated/reserved 3.162/5.316 GiB。首次失败的目录和日志改名为 `*_failed_empty_regions` 原样保留，随后从空目录完整重跑。

使用相同 2,585 张 Pins Test、105 个身份、相同 6 张缺失几何，alpha=0/0.5/1。四模型共享每批原图身份特征、路径代理、原图 AU 和身份条件张量。固定 scratch M1 epoch 69 / M3 epoch 49、256×256 几何 canvas、缓存内脸掩码与 Val FAR=1% 阈值。AU 使用实际 PNG 重读后的原始连续输出，不截断、不乘 5。

## 同代理三点评测结果

修复后的正式评测于 **2026-12-10 03:51:53–04:02:35 +08:00** 完成，04:02:38 最终验收成功；screen 已结束、GPU 已释放。四检查点共 **31,020 张 PNG**；12 组 manifest、样本集合、checkpoint hash/epoch/合同及 Adam step、scheduler epoch 均一致。v6 best/last 的 **15,510 张 PNG、AU 数组、联合指标和单调性全部精确复现**。源身份/代理向量、AU 目标数组也与前次完全一致。

代理配对 SHA-256：`94cb99182cb0e1637906896f110ad94ffe80484ea86c2688836c926b55bcb22c`。冻结阈值为 `0.3777791306581295`，同画布原图 Top-1 85.73%。没有依据 Test 重命名或改写 best/last。

AU 是同教师原始连续输出 MAE，越低越好；ECR/Macro-ECR 越高越好。匿名档 Top-1/TAR 越低越好；alpha=0 为自重建端点，身份指标下降代表恢复变差。

| 检查点 | alpha | AU MAE ↓ | ECR ↑ | Macro-ECR ↑ | 身份 Top-1 | 配对 TAR |
|---|---:|---:|---:|---:|---:|---:|
| v6 best | 0 | 0.028994 | 57.45% | 36.45% | 41.90% | 74.47% |
| v7 best | 0 | 0.030664 | 55.28% | 32.99% | 40.62% | 72.30% |
| v6 last | 0 | 0.029773 | 56.67% | 35.28% | 41.12% | 73.89% |
| v7 last | 0 | 0.030944 | 56.52% | 33.93% | 38.76% | 71.91% |
| v6 best | 0.5 | 0.029377 | 52.50% | 33.92% | 22.75% | 53.31% |
| v7 best | 0.5 | 0.030561 | 50.21% | 32.05% | 22.01% | 51.53% |
| v6 last | 0.5 | 0.029608 | 53.19% | 33.72% | 22.86% | 53.27% |
| v7 last | 0.5 | 0.031030 | 51.41% | 34.71% | 21.16% | 50.52% |
| v6 best | 1 | 0.035518 | 48.12% | 30.24% | 5.45% | 21.62% |
| v7 best | 1 | 0.036166 | 47.08% | 31.95% | 6.23% | 21.08% |
| v6 last | 1 | 0.035879 | 48.24% | 30.88% | 5.96% | 20.97% |
| v7 last | 1 | 0.037734 | 47.16% | 33.37% | 5.57% | 19.69% |

### v6 → v7

AU 为相对误差增幅（正值更差），其余为百分点差（pp）。best 是各自既定规则选模；last 均为第 30 轮。

| 对照 | alpha | AU 误差增幅 | ΔECR | ΔMacro-ECR | ΔTop-1 | ΔTAR |
|---|---:|---:|---:|---:|---:|---:|
| best → best | 0 | +5.76% | −2.17 | −3.46 | −1.28 | −2.17 |
| best → best | 0.5 | +4.03% | −2.28 | −1.87 | −0.74 | −1.78 |
| best → best | 1 | +1.82% | −1.04 | +1.71 | +0.77 | −0.54 |
| last → last | 0 | +3.94% | −0.15 | −1.35 | −2.36 | −1.97 |
| last → last | 0.5 | +4.80% | −1.78 | +0.99 | −1.70 | −2.75 |
| last → last | 1 | +5.17% | −1.08 | +2.49 | −0.39 | −1.28 |

- **AU 保持没有改善。** 两种选模对照的三档 MAE 均变差。105 个身份配对 bootstrap（5,000 次、seed 42、逐图加权）六组差值的 95% 区间均大于零；best 的 alpha=1 最接近零，区间约 `[0.000043, 0.001234]`。这只反映当前样本的不确定性，不涵盖训练种子差异。
- **整体表情一致性未提高。** best 的 ECR 三档下降 1.04–2.28 pp；last 的零端点接近持平，匿名两档下降 1.78/1.08 pp。强匿名端 Macro-ECR 反而提高，说明类别变化不一致，不能概括为所有表情都变差。
- **隐私有局部收益，但不统一。** best 匿名两档 TAR 下降 1.78/0.54 pp；alpha=1 Top-1 却上升 0.77 pp，平均配对余弦也从 0.209494 升至 0.211119。last 匿名两档 Top-1、TAR 和平均配对余弦均下降，但同时付出了 AU/整体 ECR 的代价，不能称为全面升级。未做隐私差异显著性检验。
- **三点身份单调性下降。** best 为 68.16%→66.31%，last 为 67.20%→65.84%；聚合均值仍单调，不代表逐样本控制改善。
- **零端点没有改善。** best 的 Top-1 从 41.90% 降至 40.62%，last 从 41.12% 降至 38.76%，仍远低于原图 85.73%。

### v7 best 与 last

没有保存或加载错误。last 相比 best 的 AU MAE 分别增加 **0.91%/1.53%/4.33%**；ECR 增加 1.24/1.20/0.08 pp，Macro-ECR 增加 0.93/2.66/1.42 pp；匿名档 TAR 再降 1.01/1.39 pp，Top-1 再降 0.85/0.66 pp。last 是偏隐私的另一种取舍，不能认为换 last 就能修复 AU 收益不足。两份原始 checkpoint 均保留。

### 结论与边界

**这版近似同容量的 AU 区域空间调制没有跑赢 v6 的 AU 与整体 ECR。** 以这两个目标为主，继续保留 v6 best 作为主结果，v7 作为空间条件消融记录；若重视更低识别率，可单独报告 v7 last 的代价，而不是宣布全面替代。

该结果只评价当前的粗分区、共享投影及解码层注入组合；移除瓶颈 AU 也使 G 少 2.88%，并非精确等参数。不能据此断言空间注入普遍无效，也不能据此把上限归因于数据集或模型容量。AU 为训练同教师一致性，ECR 为冻结 M3 原图/匿名图预测一致率，均非人工表情真值。未补跑多种子、等隐私水平对照、稠密 alpha、FID 或系统性视觉质量评测。

## 正式运行与产物

4080s 历史 screen：`m2_cgan_v7_spatial_au`（已结束），2026-12-10 01:48:13 +08:00 启动。启动脚本 `/root/autodl-tmp/tmp/run_cgan_v7.sh` 拒绝已有输出目录，记录实际提交、配置与 hash，退出后记录状态和退出码。启动前本地、GitHub 与远端 HEAD 一致，远端工作树干净。

首轮正式验收：265 updates、25,440 张实际训练图、1,500×3 对 Val。best/last 均为 epoch 1，G/D/优化器状态有限，Adam step 与 scheduler epoch 正确，预览已保存。训练平均轮廓系数 6.327753，三档实际系数 12/5.25/3，总损失逐项重建通过。首轮 Val total 8.084061、raw AU 0.034537，仅作启动正确性记录，不与 v6 最终结果比较。纯训练/验证耗时为 136.84/10.45 秒。

以下路径均相对于远端 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_alpha_v7_spatial_au/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v7_spatial_au.log
outputs/reports/validation/cgan_v7_training/training_start.json
outputs/reports/validation/cgan_v7_training/first_epoch_verification.json
outputs/reports/validation/cgan_v7_training/process_exit.json
outputs/reports/validation/cgan_v7_geometry/preflight.json
checkpoints/smoke/cgan_alpha_v7_spatial_au_batch96_r2/
outputs/reports/validation/cgan_alpha_v7_spatial_au_r2/gpu_smoke.json
outputs/reports/validation/cgan_alpha_v7_spatial_au_r2/validation_inference_parity.json
outputs/smoke/cgan_alpha_v7_spatial_au_parity_r2/
outputs/logs/m2_cgan_v7_spatial_au_smoke_r2.log
outputs/reports/validation/cgan_v6_v7_eval_smoke/gpu_smoke.json
outputs/reports/validation/cgan_v7_pins_geometry/{preflight.json,gpu_smoke.json}
outputs/anonymized_cgan_v6_v7_paired/{v6_best,v6_last,v7_best,v7_last}/cgan_alpha*/
outputs/reports/validation/cgan_v6_v7_paired/{training_completion.json,proxy_pairing.json}
outputs/reports/validation/cgan_v6_v7_paired/{paired_predictions.npz,pins_au_comparison.json,checkpoint_comparison.json}
outputs/reports/joint/m2_core1_cgan_{v6_best,v6_last,v7_best,v7_last}_paired_v6_v7.{json,csv,png}
outputs/logs/m2_cgan_v6_v7_{paired_eval,acceptance}.log
```

`process_exit.json` 已确认正常完成。模型、数据、图片和原始报告均留在远端。

配对与联合评测命令见 [远端备忘](../REMOTE_RUNBOOK.md)。最终验收/汇总脚本为远端 `/root/autodl-tmp/tmp/summarize_cgan_v6_v7.py`；原始 `checkpoint_comparison.json` 为数值来源。
