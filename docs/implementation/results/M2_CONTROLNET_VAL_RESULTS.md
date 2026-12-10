# M2 ControlNet Pins Val 结果

记录日期：2026-12-11。状态：**用户已将扫描缩小为 0.60～0.95；已保留三档基线，正在验证调整后的恢复队列，尚无完整 Val 新指标。**

本轮仅评测 ControlNet v1 第 12 轮 best，不训练或重选权重。按[评测协议](../decisions/M2_CONTROLNET_VAL_PROTOCOL.md)，先完成与 cGAN v6 同口径的 2,604 张 Pins Val 五档联合、AU、FID 与再检测，再按 0.05 步长扫描 0.60～0.95 共八档。

尚无本轮已验证指标；历史 Test 数字不填入 Val 结果。正式产物计划写入远端 `outputs/reports/val/controlnet_v1/`，原始 PNG 写入 `outputs/val/anonymized/controlnet_v1/`。

## 运行前验证

代码提交 `a6b281f`，配置与测试 `6461c16`，旁路验收修正 `9c60407`。远端 Ruff、112 项配置/对齐目标检查及完整 288 项 pytest 通过；本地 compileall、严格配置与相对 Markdown 链接检查通过。

独立 288 张×三档冒烟共 864 PNG，生成 batch=8、联合 batch=256、AU batch=96、FID batch=64 全部通过。峰值 allocated/reserved GiB 分别为 3.806/4.908、1.307/1.521、0.912/1.414、0.953/1.309。原图旁路像素完全一致，原图 AU 与 cGAN 参考数组最大误差 0，FAR 阈值精确复现 `0.3777791306581295`。

旁路 AU raw L1 为 0.000007015：CPU 原图与 GPU PNG 归一化的浮点舍入形成数值底噪，保持与 cGAN 相同计算路径，报告实际值。初次严格零误差检查失败的产物保留在 `outputs/smoke/controlnet_val_v1/`；诊断见其中 `au_zero_diagnostic.json`，有效冒烟见 `outputs/smoke/controlnet_val_v1_verified/verification.json`。

## 正式运行

2026-12-11 03:03:07 +08:00 在 `m2_controlnet_val_dense` screen 启动，评测提交 `1e484afff6ff69a4557c9cf3356a5770968948c9`。启动时远端工作树干净，本地与远端 HEAD 一致；235 份冻结文件预检通过，2,604 张 Val 样本顺序与 cGAN 一致。主日志 `outputs/logs/controlnet_val_dense.log`，启动/退出记录在 `outputs/reports/val/controlnet_v1/process_{start,exit}.json`。

03:12 用户补充范围后停止旧全区间队列。已完成 0/0.25/0.5 三档（7,812 张）保留，未完成 0.75 单独保存，旧日志和启动记录不改写；原退出记录标记 `stopped_for_scope_change`。新队列补完五档基线后只新增七档，合计 12 个唯一强度、31,248 张 PNG。
