# 外部表情评测协议

基点为 `65bfc8c`，其祖先包含 ControlNet 消融与双 M3 同图复评。评测问题是同一批生成图上的表情判断能否跨模型复现。保留历史 scratch 主口径，各模型独立报告。Pins 没有人工表情真值。

## 模型证据与输入合同

| 评测器 | 输入及输出 | 权重、训练域与限制 |
|---|---|---|
| scratch、预训练 R34 | 灰度、抗混叠缩放、CLAHE，分别为 48、112 像素。保留水平翻转 TTA，平均两个方向的概率 | 使用项目已冻结的 epoch 49 / 39。在 FER-2013 上训练，R34 另有 ImageNet 初始化。历史 Val 原图逐张核对预测，FER Test 核对混淆矩阵 |
| EmotiEffLib | 锁定框的 RGB，PIL 缩放至 260，ImageNet 归一化。调用官方 Torch `predict_emotions(logits=False)` | `enet_b2_7.pt`，AffectNet 七类。官方 0.9 系列 timm 与旧版权重序列化结构有关。代码 Apache-2.0。未获得逐张训练清单，无法证明与网络名人图像无交集 |
| POSTER++ | 锁定框 RGB，224×224，ImageNet 归一化，输出 logits。MobileFaceNet 从模型内部 112 输入提取关键点特征，无逐图人脸重检测 | AffectNet-7 主权重、MS-Celeb-1M 预训练 IR50、MobileFaceNet 三份文件。官方构造器的两个 Windows 路径参数化，最终分类器及双分支按全量键集严格加载。代码 MIT，辅助权重的独立再分发授权未核实 |
| Py-Feat Detectorv2 多任务网络 | 缓存框中心，长边 ×1.2，正方形反射填充到 256，再将完整裁块抗混叠缩至 224，ImageNet 归一化。FER 已是概率。20 个 AU 为激活概率，VA 为两个连续量 | v28 safetensors；ConvNeXt-V2 Tiny。模型卡列出 AffectNet、RAF-DB、FER+、ExpW、DISFA、BP4D 等。研究用途；骨干和多项训练数据另有条件。与 LibreFace 权重、头和输出任务独立，但 DISFA 训练来源有交集 |

EmotiEffLib 版本与文件见[作者仓库](https://github.com/sb-ai-lab/EmotiEffLib/tree/8de2d590c5d6174cd6c381848db64da54daff46f)、[原 HSEmotion](https://github.com/av-savchenko/hsemotion)及[轻量模型论文](https://arxiv.org/abs/2103.17107)。原生顺序为 Anger、Disgust、Fear、Happiness、Neutral、Sadness、Surprise。

POSTER++ 的 `main.py` 使用 `ImageFolder`，checkpoint 未内嵌类别名；早期核查因此暂缓纳入。论文附录图 7 的 AffectNet-7 两轴给出 Neutral、Happy、Sad、Surprise、Fear、Disgust、Anger，RAF-DB 子图使用另一顺序。用七类各 100 张 FER **训练**图片交叉核验该预先指定的映射。实现按列重排为项目顺序。官方论文与仓库的表格成绩有版本差异，本实验绑定实际发布文件。[论文图 7](https://arxiv.org/pdf/2301.12149#page=13) · [官方源码与权重链接](https://github.com/Talented-Q/POSTER_V2/tree/18de5591c3fa0b7b22bb9fe2d61e7f813e6e3b08) · [作者仓库中的类序问题](https://github.com/Talented-Q/POSTER_V2/issues/6)

Py-Feat 模型卡写的是中心裁剪；所固定源码的 `Detectorv2` 调用 `extract_face_square_pad_torch`，`MultitaskModel.preprocess` 对全 chip 做 resize。评测遵循这两个官方函数，关闭 AMP 与 compile。通过 checkpoint 提供的 `emotion_names` 和 `au_names` 验证语义。模型卡对 DISFA+ 的 AU 出现判定使用预测阈值 0.5；本实验沿用该判定报告状态一致性。AU20 的外部验证很弱，AU06/15 也要谨慎。[模型卡及许可](https://huggingface.co/py-feat/face_multitask_v2/tree/d710b6f48edfed379ba422953ee2f123e250e698) · [推理源码](https://github.com/cosanlab/py-feat/blob/4ebb4ecade769d02e962d18c5e6704f01045d931/feat/multitask/inference.py) · [检测与裁块](https://github.com/cosanlab/py-feat/blob/4ebb4ecade769d02e962d18c5e6704f01045d931/feat/detector_v2.py)

v28 来源登记把 MediaPipe/img2pose 列为几何蒸馏教师，LibreFace 出现在公开基准的比较列。本项目调用的是 v28 的 AU 概率头。两套 AU 输出可作独立模型交叉核验；共享 DISFA、人脸几何来源和相关人群仍会产生相关误差。[v28 来源登记](https://github.com/cosanlab/py-feat/blob/4ebb4ecade769d02e962d18c5e6704f01045d931/LICENSES/PYFEAT-V2.md)

工具箱论文描述检测、AUs 和类别预测多来源验证的方法；v28 的具体实现和数据范围以该 checkpoint 的实现与模型卡为准。[Py-Feat 方法论文](https://doi.org/10.1007/s42761-023-00191-4)

## 配对、资产和统计量

- 只取 `splits.csv` 的 Pins Val。缺几何的原图逐路径登记；成功 manifest 必须覆盖完全相同的路径集合，输出须是对应无损 PNG、缓存内脸 mask、256×256 几何画布。按划分清单重排，在原图上将缓存源坐标映射到画布并锁定框，所有强度和匿名方法重复使用相同框。Py-Feat 的扩框在两边固定使用。FER Test 已是小型脸部裁块，整图作输入框。该合同衡量固定几何的表情效用；端到端检测失败率是另一项实验。
- 原始数据、几何、每张 PNG、生成 manifest、引用 checkpoint、评测器权重和程序、每份历史联合报告都做 SHA256 冻结，阶段切换和最终验收重新计算。M1 epoch 69 与阈值绑定历史报告，直接读取各档完整 privacy 字典。每档同时复现历史 scratch ECR 和 Macro-ECR。
- 验证阶段单列 FER 有标签准确率、宏平均类召回、支持数和混淆矩阵。FER+ 重新标注了 FER-2013，Py-Feat 虽声明保留 FER+ 的验证和测试划分，本仓库未完成跨来源逐图查重。FER 对两个自研模型属于域内测试。原图分类分布和标签熵是群体统计；逐图后验熵衡量模型内部不确定性。JS 使用自然对数。
- 原图取各模型最大概率 ≥0.70、≥0.80 两档。共同子集对所有可用模型取交集，固定后再比较同一批匿名图；同时报告分母。严格过半为多数，达不到严格多数为分歧。模型置信度未在 Pins 校准，票数不能充当真值。
- ECR 逐图比较同一评测器的两个 Top-1；Macro-ECR 在原图有支持的预测类别上等权平均。每个模型的类别分组会变化。转移矩阵行是原图、列是匿名图。身份聚类 bootstrap 使用 5,000 次、有放回、seed 42，同一次重采样保留配对，按图像数加权，输出百分位 95% 区间及两两 ECR 配对差。区间不包含训练种子变动，未作多重比较校正。
- AU 按全部 20 个及逐 AU 报概率差的 MAE、RMSE、有符号均差、Pearson 与二值状态一致性；与 LibreFace 的 12 个交集只比较同图、同档方向。VA 单列 MAE、RMSE、Pearson 与 Lin CCC。常量导致的未定义系数保留空值。
- 方法比较同时看历史 M1 Top-1 / TAR 和 ECR / Macro-ECR。同一配置内部考察强度；六个 0.80 消融是平行比较。接近隐私水平的锚点沿用既有文档的 v6 0.5 对 ControlNet 基线 0.80 及 CFG4.5，不能把相同数值的 alpha 与 strength 当成相同匿名程度。
- 仅在上述验证完成后启用 Val 匿名图评分。Pins Test 另行决策。没有新增训练或生成步骤。

## 验证中修正的两处实现

POSTER++ 的作者主权重将训练记录器随模型存为 pickle，需要原类定义和绘图默认参数的导入。暂存脚本从固定版本的 `main.py` 取这两个类。FER Train 核查按现有清单顺序取各类前 100 张，七类对角正确数分别为 52、56、37、77、66、59、58，每行最多的预测均为对应类。这个探针仅核实映射，正式准确率另取完整 FER Test。

第一版归一化在 GPU 上执行，Pins 原图出现 1/2,604 张 scratch Top-1 翻转。历史 posterior 在该图的 fear/surprise 为 0.340012/0.340418，初版为 0.340323/0.340131。直接对历史 Dataset 的首个 256 张 batch 核对，锁定框、灰度像素及 CPU 归一化张量一致；恢复 CPU 先除以 127.5 再减 1，两套自研 M3 在该 batch 对历史输出最大差均为 0。外部模型使用各自原生预处理，外部卷积关闭 TF32；自研模型保留历史 cuDNN TF32 与 batch 256。失败的 `m3_external_v1` 只含第一阶段诊断。

宏平均区间在每个身份重采样内按原有支持类别重新计算，缺任一原有支持类别的抽样单列无效。额外脚本同时校验历史 12 AU NPZ 的 SHA256 和路径顺序，在各自单位内比较结构/RGB 相对 v6 的平均误差差值与身份区间。

## 冻结结果的可靠性诊断

[同一批 A 成品的复核](../results/M3_RELIABILITY.md)保留 scratch 主口径。每套模型按自身原判分别计算 ECR 和宏平均。七类贡献只在类别齐全时分解。双端同扰动的逐类比较固定未扰动原图分组，原图稳定组只用原图三次复测定义。扰动翻类率、独立一致率和事后候选覆盖都不能用于修正正式 ECR、反选成品或调整门槛。现有证据不能分离跨域误判与真实表情变化。[AI 辅助盲评](../results/M3_RELIABILITY.md#ai-辅助盲评)单列单端标签一致性和双端共识对上的保持判断。相同底模的多次评阅可能共享偏差，不计入真人多数意见，不用于调整筛选或正式结果。

[单人人工标注参考](../results/M3_RELIABILITY.md#单人人工标注参考)单独报告。单图比较只要求该端给出有效类别，保持率要求两端均有效。与 AI 对比时还要求相应端有 AI 共识。问卷未记录逐题信心，不能把未选择“看不清”解释为高置信。三人共识规则和正式指标不变。
