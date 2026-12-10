# M2 ControlNet Pins Val 基线与稠密扫描协议

按用户要求，先补齐 ControlNet v1 的 Pins Val 基线和 AU，与 cGAN v6 同口径对齐，再按 0.05 步长扫描 strength=0.60～0.95 区间。不训练、不调整权重或采样超参数；cGAN 保持已冻结结果。

## 集合与冻结资产

- 使用 `splits.csv` 中 2,616 张 Pins Val 的 2,604 张几何有效共同子集，105 身份，共同跳过 12 张。路径顺序 SHA-256 与既有 cGAN Val 一致。
- 使用缓存 `256×256 geometry_canvas`、`inner_face_mask`、原图几何坐标与既有抗混叠/CLAHE 链路。
- ControlNet v1 best 为第 12 轮（metadata 的零起始 epoch=11）、9,540 updates。冻结 SD v1.5、ControlNet 和所有评测器。
- 正式 M1/M3 为 scratch epoch 69/49，配置与 `joint_val_v6_best.yaml` 一致；M3 使用翻转 TTA。
- 从旧 cGAN preflight 承接冻结文件，并补充 cGAN Val 报告/AU 数组与 ControlNet best 的 hash。新产物只写独立目录。

## 执行顺序

1. 五档基线：strength=0/0.25/0.5/0.75/1；联合、AU、FID、再检测和完整性验收全部通过后，才进入稠密生成。
2. 新增 0.60/0.65/0.70/0.80/0.85/0.90/0.95 七档，复用基线 0.75，形成八档扫描。基线与扫描共 12 个唯一强度、31,248 张 PNG；八档扫描覆盖 20,832 张。原五档不重生成，结束时逐文件 hash 核验。
3. 所有档位保持 DDIM 20 步、trailing 时间步、CFG=3、conditioning scale=1、eta=0、BF16、生成 batch=8、seed=42。每张图使用 seed 加几何有效 manifest 序号，各档共享随机种子。
4. strength 同时改变去噪起点和实际步数；扫描区间 0.60～0.95 对应 12～19 步，manifest 记录实际步数。strength=0 是原图旁路。

## 同口径指标

- 联合：Top-1/5、原图/匿名图配对 cosine、TAR、ECR/Macro-ECR、置信筛选与类别分布。保留逐图 cosine 和表情概率 NPZ。
- FAR=1% 阈值沿用同一 Pins Val 标定实现，并核验与 cGAN 的数值一致；明确 `evaluated_on_calibration_set=true`，不称作独立 Test。
- AU：最终 PNG 重读，原图缓存几何对齐、冻结 FP32 LibreFace、12 个 raw 连续输出，不做 sigmoid 或裁剪；报告整体和逐 AU L1。逐样本重算原图 AU，并与 cGAN Val 数组在 1e-6 内核对。
- 保留 cGAN 的 CPU 原图归一化 / GPU PNG 归一化路径。冒烟确认同像素下最大输入差约 5.96e-8，可形成约 7e-6 的 AU L1 底噪；零强度报告实际值，不强制改零，旁路另外要求 PNG 像素完全一致。
- FID：Clean-FID clean 模式，同一批原图 canvas。为避免修改 cGAN 缓存 manifest，使用独立但同内容的参考缓存。
- 再检测：同一 MediaPipe 模型、阈值与配置。失败样本仍在联合和 AU 评测分母中，不按再检测结果筛选。
- 同时保留 ControlNet 的 0/0.5/1 三点、五点基线及 0.60～0.95 八点单调性；只有三点统计可与 cGAN 三点并列，强度参数不视作同等隐私水平。

AU 是教师一致性诊断，不是人工表情真值；对 cGAN 还是训练教师口径。ECR 是冻结 FER 预测一致率。沿用单训练 seed、单生成 seed，历史 Test 已分析，Val 已参与 FAR 标定。本轮不恢复任何数据集的“未触碰”属性。

## 验证与产物

本地 compileall、严格配置、diff 检查 → 远端 Ruff、目标测试、完整 pytest → 正式 batch 的独立生成/联合/AU/FID 冒烟 → screen 正式运行 → 基线验收 → 稠密扫描与冻结资产验收。

入口：`scripts/eval/run_controlnet_val.sh`；审计：`scripts/eval/audit_controlnet_val.py`。配置为 `configs/eval/{joint,quality}_controlnet_val_{baseline,dense_band}.yaml`。

```text
outputs/val/anonymized/controlnet_v1/
outputs/val/cache/controlnet_pins_canvas256/
outputs/reports/val/controlnet_v1/preflight.json
outputs/reports/val/controlnet_v1/{baseline,dense_band}/{joint.json,joint.npz,au.json,au.npz,quality.json,completion.json}
outputs/reports/val/controlnet_v1/detection_geometry/
outputs/logs/controlnet_val_dense_band.log
```

全部原始产物留在算力远端。当前实施进度与最终数字见[结果记录](../results/M2_CONTROLNET_VAL_RESULTS.md)。

## 用户范围补充

2026-12-11 运行中用户明确仅需 0.60～0.95。原 0～1 全区间计划取消，旧 `*_controlnet_val_dense.yaml` 保留作初始冻结配置追溯，未执行对应稠密生成。当前使用 `*_controlnet_val_dense_band.yaml`。

切换时 0/0.25/0.5 三档共 7,812 张完整 PNG 及 manifest 先记录 hash；未完成的 0.75 目录保留到 `outputs/smoke/controlnet_scope_change_partial/`。恢复入口为 `bash scripts/eval/run_controlnet_val.sh --resume-baseline`，先验证旧冻结资产和三档内容，再仅补缺失基线。变更证据 `scope_amendment.json`，恢复冻结证据 `scope_preflight.json`，均位于原报告根目录。

## 完成后的比较解释

2026-12-11 已完成基线和八档全部评测与审计，退出码 0。按同一 Val TAR 选取扫描后最近的离散档位作描述性比较：v6 alpha=0/0.5 对应 ControlNet strength=0.60/0.80，TAR 差分别为 +1.11/−0.81 pp；这不是严格等隐私实验，也没有新增插值生成。v6 alpha=1 的 TAR 低于本轮扫描及既有 1.00 基线，不能补写等隐私强端结论。

中档 AU 差距与八点个体非单调性支持把下一轮诊断重点放在条件编码和表情保持；本轮只补全评测依据，没有训练或替换当前模型。原有三点、五点结果继续保留，八点统计只在本区间解释。完整数值及限制见[结果记录](../results/M2_CONTROLNET_VAL_RESULTS.md)。
