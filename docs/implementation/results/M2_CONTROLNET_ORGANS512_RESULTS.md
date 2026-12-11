# ControlNet 分器官条件图与内部 512 实验

2026-12-11，训练提交 `0df868b`。正式三轮微调已启动，Pins Val 配对指标待评测。

## 训练与生成

- 远端逐张读取源图尺寸。CelebA-HQ Train 共 27,000 张，26,941 张有几何缓存，这些源图均为 256×256。沿用 seed 42 的划分，训练 25,441 张，内部验证 1,500 张。RGB 在训练和推理时双三次上采样到 512×512。
- 从缓存的源图浮点 landmarks 直接转换至 512 画布。三个通道依次绘制眉、眼、嘴，使用 1 像素宽的抗锯齿折线和 1/256 像素精度的顶点。训练翻转同步作用于条件、图像和 mask。旧配置仍使用缓存的单通道膨胀轮廓。
- 保留普通 SD1.5，从 `checkpoints/anonymizer/controlnet_v1/best/controlnet` 加载第 12 轮分支权重。重新创建 AdamW、学习率调度器及步数。物理 batch 8，累积 4 次，每轮 795 次完整更新，三轮共 2,385 次。每轮丢弃不足 32 张的打乱尾批。
- 使用 P1/N1、CFG 4.5、DDIM 20 步、strength 0.8（与基线相同，实际执行 16 个去噪步）。生成 RGB 抗锯齿缩回 256×256，再用原图与缓存的羽化内脸 mask 合成。

## 验证与配对口径

远端 Ruff、目标测试和完整 pytest 均通过。40 张 smoke 留 8 张内部验证，完成 1 次新优化器更新，峰值预留显存 11.70 GiB。推理 smoke 使用 batch 8，已核对 8 张最终 PNG 均为 256×256。

对照组使用已有 CFG4.5 的 256 结果。按 Pins Val、相同几何和清单顺序逐图核对 seed（42 加有效样本序号）。用冻结 M1 在同一 FAR=1% 阈值下计算配对 TAR。五套 M3 各自以原图预测类别为分组、在有样本的类别上等权计算 Macro-ECR。五套数值分列，区间按身份配对重采样。原图与 256 端点的五模型预测沿用已验收的逐图归档。[256 采样结果](M2_CONTROLNET_SAMPLING_RESULTS.md) · [五模型 Val 复评](M3_EXTERNAL_VAL_RESULTS.md)

## 远端路径

| 内容 | 路径 |
|---|---|
| 模型 | `checkpoints/anonymizer/controlnet_organs512/{best,last}/` |
| 最终图像 | `outputs/val/anonymized/controlnet_organs512/controlnet_strength0p8/` |
| 预检、联合及配对报告 | `outputs/reports/val/controlnet_organs512/` |
| 训练日志 | `outputs/logs/controlnet_organs512_train.log` |
| 冒烟产物 | `outputs/smoke/controlnet_organs512/` |

训练入口配置为 `configs/anonymizer/controlnet_organs512.yaml`。训练后运行 `bash scripts/eval/run_controlnet_organs512.sh`，脚本先核验三轮记录与最佳、末轮权重，再执行生成、M1 联合评测及五模型配对。该对照同时改变条件编码、内部尺寸并增加三轮微调，只能解释组合变化。Pins Val 同时用于 FAR 标定，表情指标衡量冻结模型预测一致性。
