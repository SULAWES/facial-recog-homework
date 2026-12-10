# M2 cGAN Val 结果

记录日期：2026-12-10。本地静态检查、严格配置、远端 Ruff、155 项目标测试与完整 282 项测试通过；待 GPU 冒烟与正式 Val 运行，尚无新性能结论。

范围与口径见 [Val 协议](../decisions/M2_CGAN_VAL_PROTOCOL.md)。仅补齐 v6 与结构/RGB 分离模型各 best/last、三档 alpha；不进行新训练。M1/M3 仅作为冻结评测器。

预计 Pins Val 共同子集 2,604 图 / 105 身份，12 张缺失几何；四检查点×三档共 31,248 张。CelebA-HQ 内部 Val 1,500×3 的既有 history 将另列，不与 Pins Val 指标混用。

远端独立产物前缀：

```text
outputs/val/anonymized/cgan_paired/
outputs/val/cache/pins_canvas256/
outputs/reports/val/cgan_preflight.json
outputs/reports/val/cgan_paired/
outputs/reports/val/joint/
outputs/reports/val/quality/
outputs/reports/val/cgan_completion.json
outputs/logs/complete_cgan_val.log
```
