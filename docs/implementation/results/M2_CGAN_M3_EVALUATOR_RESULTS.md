# cGAN 双 M3 评测器验证

记录日期：2026-12-11。状态：已完成八次同图复评和最终审计，退出码 0。静态检查、97 份严格配置、远端 Ruff、142 项目标测试和完整 318 项测试通过；batch 256 GPU 冒烟通过。

预训练 M3 在所有 12 个模型/集合/alpha 组合上的 ECR 均更低，差值为 −8.83～−17.40 pp；Macro-ECR 也全部下降。本次对照不支持“scratch M3 较弱导致 cGAN 的 ECR 被低估”的解释。两套评分均保留，scratch 继续作为历史主口径，预训练结果作为敏感性分析。

问题是 cGAN 的 ECR 对评测器有多敏感。原 M3 为 scratch ResNet-18+CBAM、epoch 49、48×48；候选为 ImageNet 预训练后完成 FER 微调的 ResNet-34、epoch 39、112×112。FER 官方 Test 准确率分别为 64.91% / 70.13%，不代表后者在无表情标注的 Pins 上必然更准确。

## 固定协议

- 使用 v6 best 与结构/RGB best 的已有 PNG，各 alpha=0/0.5/1；Pins Test 2,585 张、Val 2,604 张。结构/RGB best/last 同 epoch，不重复相同模型。没有生成、训练或重新选模。
- 固定原图、匿名图、样本顺序、256×256 canvas、缓存坐标与锁定裁剪、M1 epoch 69、FAR 阈值及 TTA。M3 使用各自训练时的输入尺寸和预处理，因此这是整套评测器替换，不能单独归因于预训练或网络深度。
- 两套 M3 均从原图与匿名图各自预测，分别计算 ECR/Macro-ECR、逐类转移、预测分布、置信筛选与 JS 散度。保留逐样本概率，报告原图预测一致率及两者共同高置信子集；各自高置信子集不可视为同一批样本。
- scratch 重新评分须复现历史报告；替换 M3 后隐私指标须保持不变。记录 PNG/manifest、评测器配置/权重、数据划分和旧报告 hash，结束时再次核验。
- ECR 差值使用身份分组、逐图加权 bootstrap（5,000 次，seed 42）区间，表示评测器导致的分数变化，不表示真实表情准确率提升，也不包含训练种子不确定性。

## 同图 ECR / Macro-ECR

单位为百分比；差值及区间为百分点，方向为 pretrained − scratch。每个集合覆盖 105 个身份。表中的 alpha=0 是生成器重建图，非原图旁路。

| 集合 | cGAN | alpha | scratch ECR | pretrained ECR | ECR 差值 [95% CI] | Macro-ECR：scratch → pretrained |
|---|---|---:|---:|---:|---:|---:|
| Test | v6 best | 0 | 57.45 | 44.26 | −13.19 [−15.95, −10.44] | 36.45 → 31.46 |
| Test | v6 best | 0.5 | 52.50 | 41.08 | −11.41 [−13.62, −9.07] | 33.92 → 28.99 |
| Test | v6 best | 1 | 48.12 | 38.68 | −9.44 [−11.55, −7.33] | 30.24 → 26.25 |
| Test | 结构/RGB best | 0 | 58.49 | 43.13 | −15.36 [−17.71, −12.87] | 40.76 → 31.12 |
| Test | 结构/RGB best | 0.5 | 56.98 | 42.09 | −14.89 [−17.40, −12.25] | 38.83 → 34.56 |
| Test | 结构/RGB best | 1 | 47.93 | 37.14 | −10.79 [−13.18, −8.44] | 32.89 → 28.79 |
| Val | v6 best | 0 | 56.26 | 44.51 | −11.75 [−14.15, −9.39] | 35.10 → 30.75 |
| Val | v6 best | 0.5 | 53.15 | 41.01 | −12.14 [−14.56, −9.58] | 33.44 → 29.66 |
| Val | v6 best | 1 | 48.20 | 39.36 | −8.83 [−11.05, −6.55] | 30.86 → 26.22 |
| Val | 结构/RGB best | 0 | 59.83 | 42.43 | −17.40 [−20.22, −14.69] | 38.73 → 31.10 |
| Val | 结构/RGB best | 0.5 | 56.14 | 40.48 | −15.67 [−18.18, −13.19] | 36.68 → 30.54 |
| Val | 结构/RGB best | 1 | 46.85 | 37.94 | −8.91 [−11.39, −6.40] | 30.59 → 29.97 |

上述逐项区间均低于零，但只是这批配对样本的身份重采样区间，未作多重比较校正；不能解读为真实表情准确率的显著变化。两模型的相对排序也依赖评测器：例如 Val alpha=0.5 的结构/RGB 优势由 scratch 的 +2.995 pp 变为 pretrained 的 −0.538 pp，不能据此重新选模。

## 原图分类与共同高置信诊断

两套 M3 对原图标签的一致率为 Test 58.57%、Val 59.41%。ECR 比较的是各自的“原图标签与匿名图标签是否相同”；换模型同时改变比较基准和对生成图的响应。Macro-ECR 依赖各自原图预测类别分组，分组本身也会变化。

Test 上原图置信度 ≥0.7 的覆盖率，scratch 为 9.98%，pretrained 为 40.70%；置信度标定不同，更自信不等于在 Pins 上更准确。下面只取两者原图置信度均 ≥0.7 的共同图片，alpha=1：

| 集合 | 共同子集 | cGAN | scratch ECR | pretrained ECR |
|---|---:|---|---:|---:|
| Test | 207 / 2,585（8.01%） | v6 best | 87.92% | 82.13% |
| Test | 同上 | 结构/RGB best | 87.44% | 82.13% |
| Val | 229 / 2,604（8.79%） | v6 best | 88.21% | 81.66% |
| Val | 同上 | 结构/RGB best | 87.34% | 82.53% |

共同高置信子集上的强匿名 ECR 仍下降，但该子集仅占约 8%～9%，不能替代全量结果，也不要求两个 M3 的原图标签相同。完整的三档共同子集指标、逐类转移和分布保存在远端报告。

## 解释与结论边界

- 本次 FER 官方 Test 准确率 64.91% / 70.13% 引自已有独立报告，没有重训或重跑 FER Test；精确资产映射见[模型索引](../reference/MODEL_AND_EVALUATION_INDEX.md)。FER 的准确率不是 ECR 的上限，不能用 70.13 / 64.91 对 ECR 作比例校正。
- 预训练 M3 对这批匿名图给出更低一致性，不等于它把所有真实表情变化判断得更准。Pins 没有人工表情标签，无法据此区分“更敏感地识别出失真”与“域偏移/分类偏差”。
- 不更换既有正式 M3、不按较高分数挑选评测器；报告需要两套指标并列。AU、FID、再检测与 M1 隐私含义独立，本次不重新计算 AU/质量，也不把 ECR 差异称为生成模型质量变化。
- 只覆盖 v6 best / 结构-RGB best，未扩展到所有历史 cGAN、ControlNet 或传统基线；未引入新模型或人工标注。

## 执行与产物

在独立工作树执行，保持原 ControlNet 分支与历史结果不变。先严格配置、Ruff/目标/完整测试，再 batch 256 冒烟，然后八次同图评分（两个 cGAN×两个集合×两个 M3）。

脚本提交 `944d932`、配置/配置测试 `5130634`、运行提交 `cc98e86`；2026-12-11 11:06:16～11:15:02 +08:00 在 screen `cgan_m3_evaluator_comparison` 完成，退出码 0。启动前 GPU 无计算进程，远端主工作树保持 `codex/controlnet-sampling-ablations`，本次使用 `/root/autodl-tmp/tmp/cgan_m3_evaluator` 独立工作树。

冻结 31,134 张既有 PNG，共 31,173 份文件，结束时 hash 全部不变。四组 scratch 重放的 `runs` 与历史报告精确一致；换 M3 后各档 M1 隐私字典完全一致。预训练 M3 的 256 张冒烟使用正式 batch 256，峰值 allocated/reserved 为 1.282/1.445 GiB，无 OOM。正式报告包含 scratch 重放及 pretrained 结果，旧报告不覆盖。

```bash
python scripts/eval/compare_cgan_m3_evaluators.py preflight
python scripts/eval/compare_cgan_m3_evaluators.py smoke
python scripts/eval/compare_cgan_m3_evaluators.py run
```

配置为 `configs/eval/joint_cgan_{v6_best,structure_rgb_best}_{test,val}_m3_pretrained.yaml`。原始 JSON/CSV/PNG/NPZ 只在远端 `outputs/reports/validation/cgan_m3_evaluator_comparison/`，含 `preflight.json`、`smoke/acceptance.json`、各集合的详细报告/概率及 `completion.json`。其中报告 PNG 是指标图，不是新生成的人脸图。
