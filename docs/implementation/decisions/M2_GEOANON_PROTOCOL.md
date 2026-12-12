# GeoAnon 首版协议

GeoAnon（Geometry-guided Face Anonymization）是独立的 All New M2 后端。首版执行完整身份替换，生成强度固定为 1。它沿用 Pins Val、几何画布与冻结评测器。cGAN v6 best 的 alpha=1、256 ControlNet CFG4.5 的 strength=0.8 提供同图对照，两个端点直接读取远端历史 PNG。

## 生成条件

1. 官方 FFHQ 生成器取 G_ema，1024 像素、truncation 0.7、固定噪声。首版从 seed 42 开始，按序保留 32 张通过人脸检测、眼间距与倾斜检查的图。每张 PNG 与其 NPZ 通过图像哈希和代理库清单绑定。NPZ 保存同图 D3DFR 的 80 维形状、ArcFace→ID2Token 和 CLIP→Image2Token 的两个 77×768 条件。seed、来源版本、筛除原因写入代理库清单。
2. 复用项目 MediaPipe 几何选脸，按原图像素框裁剪 512，使用 Face-Adapter 原生五点模板对齐到 256。目标缓存仅携带表情、旋转、平移、视线、语义标签和两次仿射变换。源图像和项目几何文件均参与缓存签名。
3. 每张图固定用 42 加在几何有效 Val 清单中的序号作为扩散种子，按同一种子从库中选代理。BFM 使用代理形状与目标动态系数，原生 draw_pts70_batch 绘制 68 个关键点和两处视线。null 的正向外观和两路负向条件取官方空 embedding。donor 的正向外观取同一代理的外观 tokens。交给扩散的 RGB 条件只保留联合人脸区域外的背景。Euler、CFG 5、25 步、FP16、batch 1，每张由随机 latent 生成一次。
4. 原几何内脸、解析的人脸类别与重组 BFM 全顶点投影包络组成替换区域。512 空间外扩 8 像素、外侧羽化 8 像素。保护原眼口区域始终覆盖，其他位置按语义解析保留头发、帽子、镜框等遮挡。将预乘颜色和透明度一起抗混叠逆变换至原几何 256 画布，保存 RGB PNG。遮挡处理依赖语义解析，手持物与罕见姿态仍需查看样例。

## 验收与分母

- 从有效 Val 按近似侧转分成五组，在组内再按张口幅度二等分，每层固定抽五张，首张进入代表图。先检查 10 张的原图、控制图、融合权重和最终结果，再在固定 50 张上比较 null/donor。每次核对路径、完整清单序号、代理、扩散种子和控制图哈希。
- 小样本和全量都由相同的历史 Val 原图标定 M1 FAR=1%。主指标在最终 PNG 上使用原始几何，包括原图—匿名图 cosine/TAR、105 类 Top-1/5，五套 M3 的 ECR、Macro-ECR，以及原图坐标对齐的 LibreFace raw AU L1。小样本 Macro-ECR 只平均该评测器有原图预测的类别。
- 独立检测最终 PNG 后，用检测到的五点重对齐并重新计算冻结 M1。报告检测成功样本的 TAR、全部尝试中的验证通过比例、检测失败原因和路径。主指标保留全部成功生成的 PNG，独立检测失败不会删去主指标样本。生成失败登记于尝试日志和 manifest，并阻止该批出具完整分母上的正式报告。
- 固定几何有效 Val 共有 2,604 张，原始 Val 共 2,616 张。两种分母的差来自上游几何缺失。正式配置在小样本结果检查后确定，只跑一个模式。阶段间校验后硬链接复用已有 GeoAnon PNG。计时包括逐图读取、融合与落盘，模型初始化、离线建库和目标缓存另计；峰值显存采用 PyTorch CUDA allocated。

## 上游与资产

本地项目只跟踪配置、代码、测试、版本和摘要。计算机上的独立资产目录为 `/root/autodl-tmp/geoanon`。Face-Adapter 源码为 `6e313885`，配套权重为 `8b400d37`；FFHQ 使用 NVIDIA PyTorch 实现 `d72cc7d0`，VAE 为 `31f26fde`。文件级校验位于[资产锁](../../../scripts/geoanon/assets.json)和[下载入口](../../../scripts/geoanon/prepare_assets.py)。SD 1.5 的基座沿用项目[冻结资产登记](../reference/EXTERNAL_DEPENDENCIES.yaml)。上游原生管线的兼容副本只移除未使用的 fastai 导入，构建时核验原文件 SHA-256。

实测设备为 RTX 4080 SUPER，数据盘独立环境使用 Python 3.12.3、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130、diffusers 0.26.0、Transformers 4.37.1、NumPy 1.26.4、OpenCV 4.11.0.86。NVIDIA 旧版自定义算子在此环境回退到上游的 PyTorch 参考实现，单图 GPU 前向及 32 张离线建库都已完成。

来源见 [Face-Adapter 代码](https://github.com/FaceAdapter/Face-Adapter/tree/6e313885188e05740a7c40e12c1b9015c748bf08)、[Face-Adapter 模型](https://huggingface.co/FaceAdapter/FaceAdapter/tree/8b400d3774aec840910933255c28dc4e8eabdbcf)、[NVIDIA StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch/tree/d72cc7d041b42ec8e806021a205ed9349f87c6a4)、[Stability VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)。

配对表的三行代理对照及上游整脸检测框的独立实测见[表情诊断](../results/M2_GEOANON_EXPRESSION_DIAGNOSTIC.md)。

## v2 相容性感知选择

Compatibility-aware GeoAnon 单独维护 64 个 StyleGAN2-FFHQ 合成代理。原有的 32 人库仅供 A 组使用。三组沿用首版的 `target_v1` 几何缓存、Face-Adapter 及评测协议。v2 配置只更新代理目录与数量。正式对照全部使用 null，不向扩散输入目标脸的 CLIP 条件或 latent。

- **建库。** 按 [v1 诊断](../results/M2_GEOANON_EXPRESSION_DIAGNOSTIC.md)的测量方式，保留内唇间距绝对值 ≤0.025、嘴角上提量绝对值 ≤0.09 的合成脸。目视排除眼镜、遮挡、强表情、异常头姿和明显幼态，尽量覆盖不同脸型、外观年龄、面部明暗和胡须。按[固定种子清单](../../../scripts/geoanon/reviewed_seeds.json)建库。同图计算 BFM 形状、身份与外观 tokens 及独立身份特征，逐图记录 PNG 和 NPZ 指纹。
- **身份约束。** 对生成前的源图与每张代理图按项目五点模板独立对齐至 112，用单独的 buffalo_s 识别网络取单位向量。余弦相似度达到 0.20 即剔除。0.20 是预设的辅助筛选上限，未按本次生成结果校准。M1 和五套 M3 仅在生成后使用。
- **相容性距离。** 冻结的 genderage.onnx 输出两类外观预测和粗年龄段（分界为 35、50），只用于外观匹配。按人脸网格测两侧面颊亮度及下颌相对暗度。面颊亮度除以 255，下颌阴影取两侧相对变暗比例的中位数乘 2，截断到 [0,1]。它是胡须的近似特征，受光照和妆容影响。外观距离取类别不一致指示值、年龄段差除以 2、面颊亮度差和阴影差的绝对值之和。
- **静态几何。** 用原始 D3DFR 重新提取源图的 80 维身份形状，仅在选择进程内使用。原图与代理均将表情置零，在原生 BFM 三维空间中取 68 点，去中心、除以颌线两端距离。令 d 为对应点欧氏距离的均值，m 为该源图对全库的 d 中位数。总距离为外观距离加 d/(d+m)。通过身份约束的候选按总距离升序、代理编号次序排列，从前五名均匀抽一个，少于两名即报错。辅助身份相似度只作排除条件。
- **冻结对照。** A 复用历史 null，B 从新库均匀抽取，C 采用上述选择。B、C 均使用 42 加几何有效 Val 序号初始化各自的 NumPy 随机数生成器，三组扩散种子与源图逐一相同。预生成清单记录全部 64 个候选的成本分项、身份相似度、是否合格、短名单、抽样位次和输入指纹。评测重放抽样，核查三组输入、处理代码、配置、代理、原图几何和最终 PNG。

## 独立单帧实验的边界

[LivePortrait 单帧代理实验](../results/M2_PORTRAIT_VAL.md)复用 v2 代理和固定 Pins Val 输入。输出更换整幅肖像，原场景保留能力未验证。该实验有单独的生成、冻结清单及离线评测入口，不修改 GeoAnon 的局部替换协议。受约束上界只作候选互补性诊断。

[384 张分层复核](../results/M2_PORTRAIT_VAL.md#384-张分层复核)只比较第一初稿与四初稿独立选一。四选一加权主 ECR 提升 6.39 个百分点，原判非中性的样本合计未见改善。保留四选一作对照，优先检查现有候选中非中性表情的生成和选图偏差，暂不启动完整 Val。

[独立教师自适应复核](../results/M2_PORTRAIT_VAL.md#自适应选择器复核)减少了中性输出，但原判非中性保持数没有增加，原判中性净损失 5 张。维持旧四选一作为研究对照。类别奖励和中性惩罚仅保留为实验记录，避免根据同一批正式预测反复调权。

[固定代理的单步校正](../results/M2_PORTRAIT_MOTION.md)将人物选择固定在 No-geometry 基线上。实测动作响应能降低独立 AU 误差，非中性保持数净增 5 张、中性净减 4 张，主比较的配对区间跨零。考虑每张新增的 12 次探针渲染和一次 C 成品渲染，暂不将 C 纳入默认方案，实验停在已反复使用的 384 张 Val。

[六方向控制诊断](../results/M2_PORTRAIT_MOTION.md#六方向控制与限幅诊断)显示，原约束下直接求解的线性预测优于统一缩放。眼部 AU 与眼裂误差改善量的相关系数仅 0.033，几何目标需另行采集探针关键点再验证。暂不据此放宽幅度或扩大样本。

[固定上限的 C+ 实测](../results/M2_PORTRAIT_CPLUS.md)验证了真实 PNG 的辅助 AU 收益。相对 C，主模型中性救回 8 张、弄丢 0 张，非中性救回 4 张、弄丢 5 张。五模型均值仅增加 0.02 个百分点，独立 AU 误差基本持平。未观察到可靠的整体分类收益，保留 A 为本轮固定代理方案的默认方法，停止扩量。
