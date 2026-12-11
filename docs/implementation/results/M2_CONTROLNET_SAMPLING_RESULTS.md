# ControlNet 轻量采样消融结果

记录日期：2026-12-11。状态：**六组生成、联合、AU、FID、再检测及完整性审计均已完成，退出码 0。**

按[消融协议](../decisions/M2_CONTROLNET_SAMPLING_ABLATIONS.md)，固定 ControlNet v1 第 12 轮 best、strength=0.80、同一 2,604 张 Pins Val 和采样随机种子。依次比较负面提示词、正面 prompt 微调、CFG=2/4.5、control_guidance_end=0.75 和颜色对齐；不训练或追加稠密扫描。

基线为[已完成扫描](M2_CONTROLNET_VAL_RESULTS.md)的 0.80 档：Top-1 18.93%、TAR 51.96%、ECR 50.81%、Macro-ECR 31.77%、raw AU L1 0.041747、FID 15.755、再检测率 97.93%。正式结果必须沿用该集合及冻结评测器，不把不同配置当作强度采样点。

## 正式运行

2026-12-11 09:08:52 +08:00 以 `f9c591ec4ad2caea469e68c2e21e0e4c93a539e8` 在 `m2_controlnet_sampling` screen 启动。代码/测试提交 `059c755`，配置提交 `fc10b60`。启动前本地和远端 HEAD 一致，远端工作树干净；09:09:12 冻结预检通过，共 276 份文件，上一轮 31,248 张 PNG/manifest 不变；随后逐组生成、联合和 AU，最后统一质量评测及完成审计。

10:02:56 +08:00 完成，screen 结束、GPU 已释放。共新增 15,624 张 PNG，276 份冻结文件和旧 31,248 张图像不变；完成审计提交 `984acaf`（运行中仅追加文档）。六组原图 AU target 与 cGAN 参考数组最大误差均为 0，原图联合指标及 FAR 阈值 `0.3777791306581295` 完全复现；复用基线 FID/再检测指标一致。

## 同口径结果

各组 strength 均为 0.80；百分比列为 Top-1/5、TAR、ECR/Macro-ECR 和再检测率。`negative` 仅加 N1；`prompt_negative` 在 N1 上改 P1；两组 CFG 使用 P1+N1；`end0p75` 和 `align_color` 各自与原始 baseline 比较。完整文本见[协议](../decisions/M2_CONTROLNET_SAMPLING_ABLATIONS.md)。

| 配置 | Top-1 ↓ | Top-5 ↓ | TAR ↓ | cosine ↓ | ECR ↑ | Macro-ECR ↑ | raw AU L1 ↓ | Clean-FID ↓ | 再检测率 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 18.93 | 42.93 | 51.96 | 0.402877 | 50.81 | 31.77 | 0.041747 | 15.755 | 97.93 |
| negative | 21.70 | 45.39 | 53.96 | 0.420111 | 54.53 | 31.65 | 0.038390 | 12.321 | 98.31 |
| prompt_negative | 21.20 | 44.93 | 53.49 | 0.418070 | 54.80 | 30.76 | 0.038006 | 12.501 | 98.66 |
| cfg2 | 20.97 | 44.70 | 53.07 | 0.414529 | 53.65 | 30.69 | 0.039197 | 12.207 | 98.04 |
| cfg4p5 | 20.35 | 44.55 | 52.46 | 0.409228 | 56.37 | 30.66 | 0.037786 | 13.337 | 98.81 |
| end0p75 | 16.01 | 37.40 | 44.05 | 0.359190 | 43.59 | 29.77 | 0.050256 | 29.174 | 96.24 |
| align_color | 20.28 | 43.47 | 52.23 | 0.408058 | 51.42 | 32.52 | 0.041728 | 15.158 | 98.00 |

## 对三个方向的判断

- **负面提示词有效，但有隐私代价。** 相对 baseline，ECR +3.73 pp、AU 误差 −8.04%、FID 15.755→12.321；TAR +2.00 pp、Top-1 +2.76 pp。Macro-ECR 基本持平（−0.12 pp），不能只根据整体 ECR 判定全面升级。
- **正面 prompt 微调的额外收益较小。** 相对 negative，ECR +0.27 pp、AU L1 0.038390→0.038006、TAR −0.46 pp；Macro-ECR −0.89 pp，FID 略高。降低 CFG 到 2 后 ECR/AU 退步，虽然 FID 最低；本轮不优先选 CFG=2。
- **P1+N1、CFG=4.5 是整体 ECR 优先的候选。** 相对 baseline，TAR +0.50 pp、Top-1 +1.42 pp，ECR +5.57 pp、AU 误差 −9.49%、FID −2.418、再检测 +0.88 pp；Macro-ECR −1.11 pp。相对同提示词 CFG=3，TAR 降低约 1.04 pp、ECR 提高约 1.57 pp，但 FID 稍差。此配置保留为候选，不自动替换默认或声称全面支配。
- **不推荐本轮的 end=0.75。** 相对 baseline，TAR 降低 7.91 pp，但 ECR 降低 7.22 pp、AU 误差上升 20.38%、FID 15.755→29.174、再检测下降 1.69 pp。旧扫描中最近 TAR 的原始 strength=0.85（TAR 46.35%）仍有 ECR 48.77%、AU 0.043957、FID 17.922；该描述性比较也没有显示提前结束控制值得采用。仅测试了 0.75，不能推断所有结束时间均无效。
- **颜色对齐收益小，AU 基本持平。** ECR +0.61 pp、Macro-ECR +0.74 pp、FID −0.597、AU 误差仅 −0.046%；同时 TAR +0.27 pp、Top-1 +1.34 pp。可保留独立对照，本轮没有与 P1+N1/CFG=4.5 组合测试，不能把单项收益相加。

与 cGAN v6 alpha=0.5 的近似隐私对照：cfg4p5 的 TAR 52.46% 对 52.76%，ECR 56.37% 对 53.15%，FID 13.337 对 35.316；但 AU L1 0.037786 对 0.028790（仍高 31.25%）、Macro-ECR 30.66% 对 33.44%、再检测 98.81% 对 99.88%。提示词/CFG 缩小了原有 AU 差距，但没有达到全面更优。

## 候选配置的 AU 与类别差异

cfg4p5 相对原始 0.80 的 12 项 raw AU L1 均下降；较大的原始误差 AU4/12/25 分别下降 12.08%/12.30%/10.66%，AU26 下降 4.27%。

| AU | baseline | cfg4p5 | 相对变化 |
|---|---:|---:|---:|
| AU1 | 0.037997 | 0.034379 | -9.52% |
| AU2 | 0.020174 | 0.018795 | -6.83% |
| AU4 | 0.090863 | 0.079887 | -12.08% |
| AU5 | 0.016871 | 0.014521 | -13.93% |
| AU6 | 0.045872 | 0.041583 | -9.35% |
| AU9 | 0.024923 | 0.023261 | -6.67% |
| AU12 | 0.066788 | 0.058574 | -12.30% |
| AU15 | 0.008993 | 0.008536 | -5.09% |
| AU17 | 0.022438 | 0.021767 | -2.99% |
| AU20 | 0.009543 | 0.008850 | -7.26% |
| AU25 | 0.102430 | 0.091516 | -10.66% |
| AU26 | 0.054075 | 0.051765 | -4.27% |

整体 ECR 改善与 Macro-ECR 下降并不矛盾。按原图冻结 M3 预测分组（不是人工表情标签），happy/neutral 合计占 70.05%，而 fear/surprise 分别只有 71/99 张：

| 原图预测类别 | 样本数 | baseline ECR | cfg4p5 ECR |
|---|---:|---:|---:|
| angry | 193 | 19.17% | 19.69% |
| disgust | 45 | 13.33% | 11.11% |
| fear | 71 | 16.90% | 4.23% |
| happy | 949 | 75.13% | 80.51% |
| neutral | 875 | 46.17% | 58.63% |
| sad | 372 | 36.56% | 38.44% |
| surprise | 99 | 15.15% | 2.02% |

下一步若继续采用提示词/CFG，应同时约束小类别保持和身份泄露；不能把整体 ECR 上升视作所有表情均改善。本轮只完成六组指定采样实验，没有追加组合、多强度或训练。

## 产物与验证

入口 `scripts/eval/run_controlnet_sampling.sh`；严格配置 `configs/anonymizer/controlnet_sampling_*.yaml`、`configs/eval/joint_controlnet_sampling_*.yaml` 和 `configs/eval/quality_controlnet_sampling.yaml`。原始产物仅保存在算力远端：

```text
outputs/smoke/controlnet_sampling/verification.json
outputs/val/anonymized/controlnet_sampling/<variant>/controlnet_strength0p8/
outputs/reports/val/controlnet_sampling/preflight.json
outputs/reports/val/controlnet_sampling/<variant>/{joint.json,joint.npz,au.json,au.npz}
outputs/reports/val/controlnet_sampling/{quality.json,completion.json,process_start.json,process_exit.json}
outputs/logs/controlnet_sampling.log
```

远端 Ruff、142 项目标测试及完整 314 项 pytest 通过。七组冒烟共 56 张 PNG，默认配置前八张与旧 0.80 逐像素一致；六组变体各 8/8 张发生变化，峰值 allocated/reserved 为 3.794/4.938 GiB，无 OOM。最终完成状态以 `completion.json`、退出状态以 `process_exit.json` 为准。

本轮仅单 seed、单 strength；Val 同时用于 FAR 标定，不是独立 Test。AU 为冻结教师一致性，ECR 为冻结 M3 预测一致性，均非人工表情真值。没有对统计显著性或个体强度单调性作结论；FID/再检测也不能证明具体视觉伪影已消除。
