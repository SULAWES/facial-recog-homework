# ControlNet 轻量采样消融结果

记录日期：2026-12-11。状态：**实现与六组配置已完成，远端 Ruff、142 项目标测试及完整 314 项测试通过；七组 batch=8 GPU 冒烟通过，六组正式实验正在运行。**

按[消融协议](../decisions/M2_CONTROLNET_SAMPLING_ABLATIONS.md)，固定 ControlNet v1 第 12 轮 best、strength=0.80、同一 2,604 张 Pins Val 和采样随机种子。依次比较负面提示词、正面 prompt 微调、CFG=2/4.5、control_guidance_end=0.75 和颜色对齐；不训练或追加稠密扫描。

基线为[已完成扫描](M2_CONTROLNET_VAL_RESULTS.md)的 0.80 档：Top-1 18.93%、TAR 51.96%、ECR 50.81%、Macro-ECR 31.77%、raw AU L1 0.041747、FID 15.755、再检测率 97.93%。正式结果必须沿用该集合及冻结评测器，不把不同配置当作强度采样点。

## 正式运行

2026-12-11 09:08:52 +08:00 以 `f9c591ec4ad2caea469e68c2e21e0e4c93a539e8` 在 `m2_controlnet_sampling` screen 启动。代码/测试提交 `059c755`，配置提交 `fc10b60`。启动前本地和远端 HEAD 一致，远端工作树干净；09:09:12 冻结预检通过，共 276 份文件，上一轮 31,248 张 PNG/manifest 不变；随后逐组生成、联合和 AU，最后统一质量评测及完成审计。

## 产物与验证

入口 `scripts/eval/run_controlnet_sampling.sh`；严格配置 `configs/anonymizer/controlnet_sampling_*.yaml`、`configs/eval/joint_controlnet_sampling_*.yaml` 和 `configs/eval/quality_controlnet_sampling.yaml`。原始产物仅保存在算力远端：

```text
outputs/smoke/controlnet_sampling/verification.json
outputs/val/anonymized/controlnet_sampling/<variant>/controlnet_strength0p8/
outputs/reports/val/controlnet_sampling/preflight.json
outputs/reports/val/controlnet_sampling/<variant>/{joint.json,joint.npz,au.json,au.npz}
outputs/reports/val/controlnet_sampling/{quality.json,completion.json,process_start.json,process_exit.json}
outputs/logs/controlnet_sampling.log
```

七组冒烟共 56 张 PNG，默认配置前八张与旧 0.80 逐像素一致；六组变体各 8/8 张发生变化，峰值 allocated/reserved 为 3.794/4.938 GiB，无 OOM。当前尚无正式结果，不根据配置名称预判哪组更好。具体字段和对照关系见协议。
