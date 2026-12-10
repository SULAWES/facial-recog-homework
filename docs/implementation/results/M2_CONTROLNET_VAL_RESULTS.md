# M2 ControlNet Pins Val 结果

记录日期：2026-12-11。状态：**五档 Pins Val 联合、AU、FID、再检测与完整性审计已完成；0.60～0.95 八档扫描正在运行。**

本轮仅评测 ControlNet v1 第 12 轮 best，不训练或重选权重。按[评测协议](../decisions/M2_CONTROLNET_VAL_PROTOCOL.md)，先完成与 cGAN v6 同口径的 2,604 张 Pins Val 五档联合、AU、FID 与再检测，再按 0.05 步长扫描 0.60～0.95 共八档。

下表均为本轮已验证 Pins Val 指标；历史 Test 数字不混入。正式产物写入远端 `outputs/reports/val/controlnet_v1/`，原始 PNG 写入 `outputs/val/anonymized/controlnet_v1/`。

## 运行前验证

代码提交 `a6b281f`，配置与测试 `6461c16`，旁路验收修正 `9c60407`。远端 Ruff、112 项配置/对齐目标检查及完整 288 项 pytest 通过；本地 compileall、严格配置与相对 Markdown 链接检查通过。

独立 288 张×三档冒烟共 864 PNG，生成 batch=8、联合 batch=256、AU batch=96、FID batch=64 全部通过。峰值 allocated/reserved GiB 分别为 3.806/4.908、1.307/1.521、0.912/1.414、0.953/1.309。原图旁路像素完全一致，原图 AU 与 cGAN 参考数组最大误差 0，FAR 阈值精确复现 `0.3777791306581295`。

旁路 AU raw L1 为 0.000007015：CPU 原图与 GPU PNG 归一化的浮点舍入形成数值底噪，保持与 cGAN 相同计算路径，报告实际值。初次严格零误差检查失败的产物保留在 `outputs/smoke/controlnet_val_v1/`；诊断见其中 `au_zero_diagnostic.json`，有效冒烟见 `outputs/smoke/controlnet_val_v1_verified/verification.json`。

## 正式运行

2026-12-11 03:03:07 +08:00 在 `m2_controlnet_val_dense` screen 启动，评测提交 `1e484afff6ff69a4557c9cf3356a5770968948c9`。启动时远端工作树干净，本地与远端 HEAD 一致；235 份冻结文件预检通过，2,604 张 Val 样本顺序与 cGAN 一致。主日志 `outputs/logs/controlnet_val_dense.log`，启动/退出记录在 `outputs/reports/val/controlnet_v1/process_{start,exit}.json`。

03:12 用户补充范围后停止旧全区间队列。已完成 0/0.25/0.5 三档（7,812 张）保留，未完成 0.75 单独保存，旧日志和启动记录不改写；原退出记录标记 `stopped_for_scope_change`。新队列补完五档基线后只新增七档，合计 12 个唯一强度、31,248 张 PNG。

03:15:56 +08:00 以 `b5ce826106ed3f37ee95f4e782f7a91b791d0d29` 在 `m2_controlnet_val_band` 恢复，Ruff、114 项配置/对齐目标检查和完整 290 项测试通过；恢复预检核验旧 235 份冻结文件及三档 PNG/manifest 不变。新日志为 `outputs/logs/controlnet_val_dense_band.log`，启动/退出记录为 `process_scope_{start,exit}.json`。

## 已完成的五档 Pins Val 基线

2026-12-11 03:36:37 +08:00 完成，2,604 张×五档共 13,020 张 PNG；235 份旧冻结资产不变，原图指标与 cGAN v6 精确一致，原图 AU 数组最大误差为 0。FAR=1% 阈值 `0.3777791306581295` 在同一 Val 上标定，以下 TAR 是标定集配对 TAR，不是独立 Test。

Top-1/5、TAR、ECR、Macro-ECR、再检测均为百分比。AU 为冻结 LibreFace raw 连续输出的平均 L1。

| strength | Top-1 | Top-5 | TAR | 配对 cosine | ECR | Macro-ECR | raw AU L1 | Clean-FID | 再检测率 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 86.87 | 94.12 | 100.00 | 1.000000 | 100.00 | 100.00 | 0.000006786 | 0.000001 | 99.92 |
| 0.25 | 67.20 | 85.41 | 98.43 | 0.835128 | 73.66 | 51.15 | 0.019100 | 6.991 | 99.88 |
| 0.50 | 44.05 | 70.47 | 85.98 | 0.638687 | 65.09 | 42.72 | 0.027386 | 8.882 | 99.85 |
| 0.75 | 22.12 | 47.62 | 57.18 | 0.436678 | 52.84 | 31.98 | 0.039231 | 13.798 | 98.31 |
| 1.00 | 8.56 | 24.31 | 26.50 | 0.249318 | 38.59 | 24.87 | 0.056220 | 35.605 | 92.67 |

0/0.5/1 三点逐样本完全单调率为 95.43%，五点为 74.69%；两者的聚合均值 Spearman 均为 −1。三点统计的采样数与 cGAN 相同，但 ControlNet 零端点是原图旁路、cGAN 零端点是生成重建，端点语义仍有区别；八点区间统计另列。

对照[同集合 cGAN v6 best](M2_CGAN_VAL_RESULTS.md)：alpha=0.5 的 TAR/ECR/AU 为 52.76%/53.15%/0.028790。ControlNet strength=0.75 为 57.18%/52.84%/0.039231，尚未实现等隐私比较，AU 更差且 FID 更低（13.798 对 35.316）。强端点 ControlNet 的 TAR 26.50%、ECR 38.59%、AU 0.056220；v6 alpha=1 为 20.08%、48.20%、0.035025，ControlNet 在这些指标上较差，但 FID 35.605 低于 v6 的 45.167。不能把图像分布质量收益表述为匿名或表情性能升级。

完成审计 `outputs/reports/val/controlnet_v1/baseline/completion.json`；详细联合、AU、逐样本 NPZ 和质量报告同目录。

## 0.60～0.95 稠密扫描

已在基线审计通过后启动，只新增 0.60/0.65/0.70/0.80/0.85/0.90/0.95 七档，复用 0.75。当前尚未完成八档全部指标，完整数字待最终审计后填写。
