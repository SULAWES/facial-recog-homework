# M2-Core-1：连续 AU 保持损失

## 实验边界

在修复 ADA 统计的 v3 cGAN 上增加训练用 AU 教师，保留对抗、身份、轮廓、掩码重建和身份推远五项损失及原权重。v4 从随机初始化训练，独立保存产物；本次不修改 ControlNet。LibreFace 提供 AU 识别器，把它用于生成器保持损失是本项目的训练设计，不等同于复现论文中的生成任务。

## 固定教师与输出尺度

- 使用 [LibreFace 官方实现](https://github.com/ihp-lab/LibreFace/tree/b98b2598f2ef14979f17a71b8fd280326d4d9748) 的 `AU_Recognition/new_checkpoints_fm_repvgg/DISFA/all/repvgg.pt`；SHA-256 为 `6b50fa3421de494fa6c4325477716b652878a27242ab37976d492e4c9fa0d8f5`。
- `timm==1.0.9` 的 `repvgg_a0` 保留原 1280→1000 分类层，再接 1000→512；任务头为 512→128、ReLU、BatchNorm、Dropout、128→12。用完整任务权重严格加载，不下载 ImageNet 初始化。
- AU 顺序固定为 `1,2,4,5,6,9,12,15,17,20,25,26`。使用未经 sigmoid、截断、舍入的原始连续回归输出；它处于归一化强度单位，数值可超出 `[0,1]`。官方物理强度换算为 `raw × 5`，高层 API 还会截断至 `[0,5]`，本损失不使用这两步，也不再除以 5。
- 教师始终处于 eval，参数全部冻结，预处理与网络均在 FP32 下运行；只冻结参数不会阻断输入梯度。教师独立于正式 M3 表情评测器。v4 仅将其用于 loss，推理无需加载；后续 [v5 AU 条件版本](M2_CORE1_AU_CONDITIONING.md) 的推理需要原图 AU 教师前向。

## 可微预处理与损失

从缓存 MediaPipe landmarks 经显式坐标转换得到 256×256 canvas 上的眼、口几何，再计算 LibreFace 对齐四边形。原图和最终合成图复用同一四边形，水平翻转时同时反射并重排四角，不在生成图上重新检测人脸。

RGB `[0,1]` → Torch 双线性 `grid_sample` 对齐至 512（零填充）→ 抗混叠双线性缩小到 256 → 中心裁剪 224 → ImageNet mean/std。全流程可微，不经过 PIL、NumPy 图片转换或高层图片分析接口。

```text
target = stop_gradient(T(P(original, quad)))
prediction = T(P(final, quad))
L_AU = mean(abs(prediction - target))  # batch × 12 AU；所有 alpha
L_total = L_existing + 8.0 × L_AU
```

目标分支使用 `no_grad`，生成分支保留计算图。损失作用于颜色对齐和羽化合成后的最终图；它不随 alpha 衰减。已有轮廓损失继续提供空间监督，AU 提供连续语义监督。

这是已核验的可微近似：零填充和双线性重采样不等同于官方 PIL 的边界填充、模糊和 Lanczos。此前四图审计的原始 AU 平均绝对差约为 0.002276，最大绝对差约为 0.012225；小样本不足以证明全数据等价。预处理版本写入 checkpoint，后续改变时应作为新实验。

## 首轮权重与续训约束

在远端 16 张训练样本、随机初始化 G、预热谱归一化 D 后，分别于 alpha=0/1 测量生成器参数梯度。单位 AU 梯度范数约 1.342，现有加权轮廓项约 44.778，原总损失约 117.756/108.615。首轮 `lambda_au=8` 对应约 24% 的轮廓项梯度范数、9%–10% 的原总梯度范数。范数比未反映梯度方向，只用于避免尺度失配，不代表最优权重。

运行时 schema 仅在显式提供 `aux_au` 和正且有限的 `losses.au_weight` 时开启；旧配置仍可用。checkpoint 登记权重 hash、源版本、AU 顺序、预处理、精度、损失归约和权重；续训必须一致，禁止把无 AU 的旧模型静默续训成 v4。

实现位于 [教师与预处理](../../../src/facial_recog/models/anonymizer/au.py)、[几何计算](../../../src/facial_recog/preprocessing/au.py) 和 [训练器](../../../src/facial_recog/trainers/cgan.py)。独立 [训练配置](../../../configs/anonymizer/cgan_alpha_v4_au.yaml)、[实验记录](../results/M2_CORE1_V4_AU_RESULTS.md) 与 [依赖登记](../reference/EXTERNAL_DEPENDENCIES.yaml) 共同约束复现。

## 首轮实验反馈

2026-12-09 完成 30 轮训练与 Pins 三点评测。alpha=1 的同教师 AU MAE 相对 v3 下降 27.96%，独立 M3 的 ECR 提升 1.70 pp，但 Macro-ECR 仅提升 0.28 pp；身份 Top-1 与配对 TAR 分别升高 1.24/5.69 pp。因此保留此实现作为有效的 AU 约束实验，但不把 lambda=8 认定为最优默认值，也不宣称 v4 全面替代 v3。

下一步若调整权重或采用 AU 逐项权重，应先在验证集比较隐私—效用曲线及类别均衡性，再做固定方案的独立验收；本轮不自动启动新实验。高 alpha 下的 AU 改善不等于独立 AU 标注准确率提升，仍需注意共享训练教师带来的评价偏向。
