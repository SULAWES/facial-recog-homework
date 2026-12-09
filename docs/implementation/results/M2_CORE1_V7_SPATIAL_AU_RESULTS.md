# M2-Core-1 v7：AU 区域空间调制

记录日期：2026-12-10。状态：**远端验证及首轮正式验收通过，30 轮训练正在进行，尚无外部性能结论。**

## 配置与实现

- 分支 `codex/m2-spatial-au-v7`；代码/测试提交 `485df74`，配置及正式训练提交 `ad870d9f3f0208f131b74216c7ea694df68e5bad`。
- [独立配置](../../../configs/anonymizer/cgan_alpha_v7_spatial_au.yaml)：base channels 32、batch 96、BF16、30 epochs，从头训练。CelebA-HQ Train 25,441 / Val 1,500，预期每轮 265 updates；Val 每图 0/0.5/1 三档。
- 身份保持全局 AdaIN；原始 AU 按眉眼、鼻颊、嘴部三组，在五个解码层作空间调制，瓶颈仅保留身份条件。G 4,436,419 参数，比 v6 少 2.88%，D 不变。
- AU 教师、权重 8、v6 轮廓 12/5.25/3 的实际系数、其余损失、数据划分、身份校准/代理和优化器均不变；best 继续按三档平均 Val total 选择。详见 [设计记录](../decisions/M2_CORE1_SPATIAL_AU.md)。

## 启动前验证

- 本地仅静态编译及 diff/文档检查；测试和模型运行均在 4080s。
- 远端 Ruff、117 项相关目标测试、158 项完整测试通过（仅既有 AnyIO 弃用提醒）。
- 全量 26,941 张训练来源几何预检通过。眉眼/鼻颊/嘴部的零区域计数为 0/1/21，均按原掩码保留零调制，不改变样本集。
- 正式 batch 96 冒烟完成 192 张训练图、2 updates、48×3 对 Val，以及 best/last 保存；无 OOM。峰值 allocated/reserved 为 **8.347/11.025 GiB**。
- 教师 state 与 buffers 不变、无教师参数梯度，AU 输入为 detached FP32，AU 编码器已更新；checkpoint 保存 version 3 区域合同。
- 48 张内部 Val 的三档共 **144 张 PNG 与原生生成入口逐像素一致**。三档轮廓实际系数仍为 12/5.25/3，匿名档重建项仍为零。
- 首次冒烟在生成入口发现区域图漏传，修复后在新的 `r2` 目录完整重跑通过；原诊断产物保留，正式训练没有使用 smoke 权重。

## 正式运行与产物

4080s screen：`m2_cgan_v7_spatial_au`，2026-12-10 01:48:13 +08:00 启动。启动脚本 `/root/autodl-tmp/tmp/run_cgan_v7.sh` 拒绝已有输出目录，记录实际提交、配置与 hash，退出后记录状态和退出码。启动前本地、GitHub 与远端 HEAD 一致，远端工作树干净。

首轮正式验收：265 updates、25,440 张实际训练图、1,500×3 对 Val。best/last 均为 epoch 1，G/D/优化器状态有限，Adam step 与 scheduler epoch 正确，预览已保存。训练平均轮廓系数 6.327753，三档实际系数 12/5.25/3，总损失逐项重建通过。首轮 Val total 8.084061、raw AU 0.034537，仅作启动正确性记录，不与 v6 最终结果比较。纯训练/验证耗时为 136.84/10.45 秒。

以下路径均相对于远端 `/root/autodl-tmp/facial-recog-homework`：

```text
checkpoints/anonymizer/cgan_alpha_v7_spatial_au/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v7_spatial_au.log
outputs/reports/validation/cgan_v7_training/training_start.json
outputs/reports/validation/cgan_v7_training/first_epoch_verification.json
outputs/reports/validation/cgan_v7_training/process_exit.json
outputs/reports/validation/cgan_v7_geometry/preflight.json
checkpoints/smoke/cgan_alpha_v7_spatial_au_batch96_r2/
outputs/reports/validation/cgan_alpha_v7_spatial_au_r2/gpu_smoke.json
outputs/reports/validation/cgan_alpha_v7_spatial_au_r2/validation_inference_parity.json
outputs/smoke/cgan_alpha_v7_spatial_au_parity_r2/
outputs/logs/m2_cgan_v7_spatial_au_smoke_r2.log
```

`process_exit.json` 仅在训练进程结束后生成。模型、数据、图片和原始报告均留在远端。训练后需核验 best/last，再与 v6 固定相同代理做三点比较；当前不预判性能提升。
