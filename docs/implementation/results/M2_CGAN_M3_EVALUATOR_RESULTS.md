# cGAN 双 M3 评测器验证

记录日期：2026-12-11。状态：配置与对照入口已准备，尚未开始正式 GPU 评测。

问题是 cGAN 的 ECR 对评测器有多敏感。原 M3 为 scratch ResNet-18+CBAM、epoch 49、48×48；候选为 ImageNet 预训练后完成 FER 微调的 ResNet-34、epoch 39、112×112。FER 官方 Test 准确率分别为 64.91% / 70.13%，不代表后者在无表情标注的 Pins 上必然更准确。

## 固定协议

- 使用 v6 best 与结构/RGB best 的已有 PNG，各 alpha=0/0.5/1；Pins Test 2,585 张、Val 2,604 张。结构/RGB best/last 同 epoch，不重复相同模型。没有生成、训练或重新选模。
- 固定原图、匿名图、样本顺序、256×256 canvas、缓存坐标与锁定裁剪、M1 epoch 69、FAR 阈值及 TTA。M3 使用各自训练时的输入尺寸和预处理，因此这是整套评测器替换，不能单独归因于预训练或网络深度。
- 两套 M3 均从原图与匿名图各自预测，分别计算 ECR/Macro-ECR、逐类转移、预测分布、置信筛选与 JS 散度。保留逐样本概率，报告原图预测一致率及两者共同高置信子集；各自高置信子集不可视为同一批样本。
- scratch 重新评分须复现历史报告；替换 M3 后隐私指标须保持不变。记录 PNG/manifest、评测器配置/权重、数据划分和旧报告 hash，结束时再次核验。
- ECR 差值使用身份分组、逐图加权 bootstrap（5,000 次，seed 42）区间，表示评测器导致的分数变化，不表示真实表情准确率提升，也不包含训练种子不确定性。

## 执行与产物

在独立工作树执行，保持原 ControlNet 分支与历史结果不变。先严格配置、Ruff/目标/完整测试，再 batch 256 冒烟，然后八次同图评分（两个 cGAN×两个集合×两个 M3）。

```bash
python scripts/eval/compare_cgan_m3_evaluators.py preflight
python scripts/eval/compare_cgan_m3_evaluators.py smoke
python scripts/eval/compare_cgan_m3_evaluators.py run
```

配置为 `configs/eval/joint_cgan_{v6_best,structure_rgb_best}_{test,val}_m3_pretrained.yaml`。原始 JSON/CSV/PNG/NPZ 只在远端 `outputs/reports/validation/cgan_m3_evaluator_comparison/`，含 `preflight.json`、`smoke/acceptance.json`、各集合的详细报告/概率及 `completion.json`。其中报告 PNG 是指标图，不是新生成的人脸图。
