# M2-Core-1 v5：AU 条件实验

记录日期：2026-12-09。状态：**实现与远端验证完成，30 轮正式训练已启动；尚无训练完成或性能结论**。

## 版本、数据与配置

- 分支 `codex/m2-au-conditioned-v5`；代码/测试提交 `f29f8a3`，正式训练提交 `c846a60d68e605332e9f740db4e0d30003d13606`。后续文档提交不改变训练实现。
- [训练配置](../../../configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml) SHA-256：`46b3bb0e287371e9dae3068a7f9cd702780fa08755bed6247d5c5e716045400c`。
- 从随机初始化训练，seed 42，batch 96，30 epochs；G/D 使用 BF16，冻结的 LibreFace RepVGG 保持 FP32。教师与身份校准沿用 v4 已核验资产。
- CelebA-HQ Train 几何有效 26,941 张，缺失 59 张；固定 Train 25,441 / Val 1,500。drop_last 后每轮 25,440 张、265 updates。Val 每张图都评估 alpha=0/0.5/1，共 4,500 对。
- 新增独立的 12 维 AU 条件 MLP 与逐解码块调制；RGB 轮廓损失只在 alpha=0 使用；AU loss 权重仍为 8，并作用于所有 alpha。详细边界见 [设计决策](../decisions/M2_CORE1_AU_CONDITIONING.md)。
- 设备为 `autodl-face-homework-4080s` 的 RTX 4080 SUPER（驱动报告 32 GiB）；缓存与临时文件均位于 `/root/autodl-tmp`。

## 已验证

本地仅静态编译、配置加载与 diff 检查；模型和测试均在远端。

| 检查 | 结果 |
|---|---|
| Ruff / 目标测试 / 完整 pytest | 全部通过 / 85 passed / 123 passed |
| 条件通路 | 独立身份/AU 条件均能影响输出并传回梯度；旧架构 state-dict 兼容 |
| 轮廓门控 | alpha=0 有轮廓梯度；alpha=0.5/1 的轮廓项及其梯度为零；AU 仍覆盖全部样本 |
| 代理与验证 | 路径选择不依赖顺序/分批/RNG；每张验证图覆盖所有 alpha，原图 AU 复用 |
| 配置与恢复 | 非法组件/范围/seed 失败；改变条件、轮廓或验证合同拒绝续训 |
| GPU 冒烟 | batch 96，192 张训练图、2 updates；48 张 Val×3 档；预览、best/last、history 有效 |
| 教师与新分支 | 教师参数/buffers 不变，AU 条件为 detached FP32；AU 编码器两步后发生更新 |
| 显存 | peak allocated 7.577 GiB，peak reserved 9.500 GiB，无 OOM |
| 真正生成入口复核 | 同一 smoke checkpoint/48 张内部 Val/三档，144 张生成 PNG 与验证结果逐像素完全一致 |

冒烟 train total 17.4231，Val 均衡 total 9.7977，Val raw AU 0.069877。上述数字仅验证执行、条件链路和口径，不用于判断模型性能。

## 正式训练

启动时间 **2026-12-09 21:00:28 +08:00**，screen 会话 `m2_cgan_v5_au_conditioned`。启动前本地、GitHub 和远端均对齐到训练提交，远端工作树干净，数据数量、权重 hash 与独立输出目录通过预检。

启动后已观察到首轮完整结束并进入第二轮，日志按三档分别报告 Val。首轮均衡 Val total 6.3768，仅作为训练运行记录，不代表最终性能。

best epoch、最终内部 Val、Pins 隐私/ECR、AU 一致性和质量指标均待完成后填写。Val 按 alpha 分开记录，汇总为三档等权均值；与 v4 的 total 数值不直接可比。

训练结束后先核验 30 轮 history、best/last、AU 和条件合同，再生成三档。归因比较需固定新旧模型相同的代理身份配对；已有 v4 随机代理 PNG 不能直接作为严格配对对照。独立分支尚不证明完全解耦，原图轮廓/mask/外脸仍含身份信息，隐私—效用权衡仍需验收。

## 远端产物

均相对于 `/root/autodl-tmp/facial-recog-homework`，模型、图片和原始报告不下载本地、不纳入 Git：

```text
outputs/reports/validation/cgan_alpha_v5_au_conditioned/{preflight,gpu_smoke,validation_inference_parity}.json
outputs/reports/validation/cgan_alpha_v5_au_conditioned/{smoke_val_manifest.csv,expected_val_pixels.json}
checkpoints/smoke/cgan_alpha_v5_au_conditioned_batch96/{best.pt,last.pt,history.json}
outputs/smoke/cgan_alpha_v5_au_conditioned_parity/
outputs/logs/m2_cgan_v5_gpu_smoke.log
outputs/logs/m2_cgan_v5_au_conditioned_20261209.log
checkpoints/anonymizer/cgan_alpha_v5_au_conditioned/  # 正式训练中
outputs/anonymized_cgan_alpha_v5_au_conditioned/     # 待生成
outputs/reports/joint/m2_core1_cgan_alpha_v5_au_conditioned.{json,csv,png}  # 待评测
outputs/reports/quality/m2_core1_quality_v5_au_conditioned.{json,csv}      # 待评测
```

正式启动脚本位于远端 `/root/autodl-tmp/tmp/run_m2_cgan_v5_au_conditioned.sh`，冒烟脚本为 `/root/autodl-tmp/tmp/cgan_v5_gpu_smoke.py`。本机仅保留脚本副本 `/tmp/cgan_v5_gpu_smoke.py`。
