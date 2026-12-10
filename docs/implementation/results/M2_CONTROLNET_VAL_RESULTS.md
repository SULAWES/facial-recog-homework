# M2 ControlNet Pins Val 结果

记录日期：2026-12-11。状态：**静态、完整测试与正式 batch GPU 冒烟已通过，准备启动正式基线，尚无完整 Val 新指标。**

本轮仅评测 ControlNet v1 第 12 轮 best，不训练或重选权重。按[评测协议](../decisions/M2_CONTROLNET_VAL_PROTOCOL.md)，先完成与 cGAN v6 同口径的 2,604 张 Pins Val 五档联合、AU、FID 与再检测，再按 0.05 步长补齐 0～1 共 21 档。

尚无本轮已验证指标；历史 Test 数字不填入 Val 结果。正式产物计划写入远端 `outputs/reports/val/controlnet_v1/`，原始 PNG 写入 `outputs/val/anonymized/controlnet_v1/`。

## 运行前验证

代码提交 `a6b281f`，配置与测试 `6461c16`，旁路验收修正 `9c60407`。远端 Ruff、112 项配置/对齐目标检查及完整 288 项 pytest 通过；本地 compileall、严格配置与相对 Markdown 链接检查通过。

独立 288 张×三档冒烟共 864 PNG，生成 batch=8、联合 batch=256、AU batch=96、FID batch=64 全部通过。峰值 allocated/reserved GiB 分别为 3.806/4.908、1.307/1.521、0.912/1.414、0.953/1.309。原图旁路像素完全一致，原图 AU 与 cGAN 参考数组最大误差 0，FAR 阈值精确复现 `0.3777791306581295`。

旁路 AU raw L1 为 0.000007015：CPU 原图与 GPU PNG 归一化的浮点舍入形成数值底噪，保持与 cGAN 相同计算路径，报告实际值。初次严格零误差检查失败的产物保留在 `outputs/smoke/controlnet_val_v1/`；诊断见其中 `au_zero_diagnostic.json`，有效冒烟见 `outputs/smoke/controlnet_val_v1_verified/verification.json`。
