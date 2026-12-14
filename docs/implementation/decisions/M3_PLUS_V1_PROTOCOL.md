# M3+ v1 的投票对齐和评测口径

M3+ v1 只训练一个九维模型，研究单张 FER 人脸能否预测多人投票分布。七分类对照采用[原 FER Test 评测](../results/M3_EXTERNAL_VAL_RESULTS.md#有标签-fer-test-与正式-gpu-冒烟)中冻结的 scratch 和预训练 R34。M1、M2 和旧 M3 的训练、候选排序与正式联合评测保持原样。原实验提交与 `codex/m3-plus` 的对应关系见[结果记录](../results/M3_PLUS_V1_RESULTS.md#提交溯源)。

## 数据来源与行序

依据 [Microsoft FERPlus 的行序说明](https://github.com/microsoft/FERPlus#fer)，只将[根目录 fer2013new.csv](https://github.com/microsoft/FERPlus/blob/ae2128abf776409c93e50cf7c9d87180673314e6/fer2013new.csv)与 [FER-2013 原始像素 CSV 的 Kaggle 镜像](https://www.kaggle.com/datasets/deadskull7/fer2013)按原行序配对。逐行检查 Usage。拒绝 `data/` 中的 `label.csv`，也不使用 FER+ 文件名推算序号。原始图片仍从项目的 `data/raw/fer2013` 读取。

[审计入口](../../../scripts/preprocess/audit_ferplus.py)依赖[数据合同](../../../src/facial_recog/datasets/ferplus.py)中固定的 SHA-256。以下路径均为算力项目相对路径。

| 输入 | SHA-256 |
|---|---|
| `data/raw/ferplus/fer2013new.csv` | `9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c` |
| `data/raw/ferplus/fer2013-kaggle.csv` | `3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b` |
| `data/processed/fer2013/splits.csv` | `a27d952a56ae7c0d984a0bbe0a5f25c715d148356e23158f5f9cc3a34c34d0a6` |

1. 用原表 2,304 个灰度值重建 48×48 图像，以质量 95 编码为单通道 JPEG。用文件字节 SHA-256、Usage、原始 FER-2013 类别三个条件共同匹配项目图片，要求各组重数完全相等，并排除不同原像素被压成相同 JPEG 的情况。项目文件名只提供 Usage 前缀。
2. Train、Val 沿用原清单对 Training 的分层划分。PublicTest 和 PrivateTest 一起构成 Test。原 FER-2013 数字标签 0–6 对应项目索引 `[0,1,2,3,5,6,4]`。原硬标签只用于对齐和七类评测。
3. 仅保留 NF 为 0 或 1 的行，保留单票、最高票并列及低共识行。FER+ 原表的 `anger, disgust, fear, happiness, neutral, sadness, surprise, contempt, unknown` 依次映射为 `angry, disgust, fear, happy, neutral, sad, surprise, contempt, unknown`。去掉 NF 后逐图按剩余票数和归一化，每张图等权。
4. 若同一匹配组同时落在 Train 和 Val，无法确定每份投票的归属，整组隔离。同一划分内的完全相同副本按清单顺序各使用一次，保留每行独立投票，绝不平均或硬化。此时 `path` 只指向等价文件，`row_id` 为去掉表头后从零开始的原表行号，`alignment.csv` 记录全部候选路径。
5. 用解码灰度图及其水平镜像中字节序较小者的哈希检查交叉。Val 排除与原 Train 相同的图，Test 排除与原 Train 或 Val 相同的图，即使另一侧已因 NF 被过滤。这样两个冻结 M3 也不会在共同 Test 上遇到训练或选模时的相同图片。没有改变任何原图的集合归属。此检查不保证近似图或同一身份完全独立。

## 训练与评测

- [配置](../../../configs/fer/m3_plus_v1.yaml)与原 ImageNet R34 保持相同输入、预处理、增强、种子和优化参数。使用九维浮点目标的 `F.cross_entropy(logits, targets)`，无平滑、重加权或额外损失。固定 40 轮，按不带 TTA 的 Val 全样本平均软交叉熵严格下降保存 best。平局保留较早的轮次。只评测 best。
- Test 复用旧 M3 的水平翻转 TTA，对两个方向的九维 softmax 概率取算术平均。固定基线为实际 Train 每张图归一化向量的均值。CE、JS 和熵用自然对数，JS 使用散度。总体 MSE 为每张图九个平方误差的均值再按样本平均。
- 逐类报告 Pearson、并列取平均秩的 Spearman、MSE、均值和校准曲线。恒定预测的相关系数未定义，在 JSON 中为 `null`。用预测概率分箱，横坐标为箱内平均预测，纵坐标为实际票占比均值。边界为 0、0.005、0.01、0.02、0.03、0.05、0.075、0.1，之后每 0.1 一档至 1。左闭右开，末箱含 1，空箱不连作零值。ECE 按箱内张数加权绝对偏差。
- 配对差取恒定基线误差减模型误差。按像素组有放回重采样 5,000 次，种子 42，组内保留每份投票，每次按样本数计算均值。报告 2.5% 和 97.5% 分位点。区间反映本批图像的抽样不确定性，未覆盖换种子重训、标注者差异或多重比较。
- 用预测熵与投票熵的相关性、按最高票占比分组的均值检查歧义。Contempt 与 Unknown 另按 0、1、至少 2 票查看响应，并比较预测最高一成的实际票占比，不用 Top-1 出现次数代替概率评测。
- 七分类仅对九维 TTA 结果的前七维重新归一化，与原 FER-2013 硬标签计算 Accuracy、Macro-F1、逐类召回及混淆矩阵。只读核对冻结 M3 归档哈希和两份历史全量混淆矩阵，逐图按路径匹配并检查硬标签。共同子集指标与历史 7,178 张的指标分开汇报。

投票标注出自 Barsoum 等的 [Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution](https://arxiv.org/abs/1608.01041)（ICMI 2016）。本实验使用项目既有划分和本轮指定的 NF 规则。
