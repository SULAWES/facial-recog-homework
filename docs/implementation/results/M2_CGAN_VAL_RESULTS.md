# M2 cGAN Val 结果

记录日期：2026-12-10。已完成内部 Val 汇总、Pins Val 四份联合报告及十二组 AU / FID / 再检测评测。正式运行时间 23:11:06–23:26:43 +08:00，退出码 0，screen 已结束；完整性审计通过。cGAN 迭代按用户要求结束，本轮只评测已有权重。

范围与口径见 [Val 协议](../decisions/M2_CGAN_VAL_PROTOCOL.md)。仅补齐 v6 与结构/RGB 分离模型各 best/last、三档 alpha；不进行新训练。M1/M3 仅作为冻结评测器。

Pins Val 共同子集 2,604 图 / 105 身份，12 张缺失几何；四检查点×三档共 31,248 张。CelebA-HQ 内部 Val 1,500×3 的既有 history 将另列，不与 Pins Val 指标混用。

## 实现与运行验证

评测实现 `5ca799f`、配置 `5a1b150`、正式运行提交 `4cfa737339199bb9ada8f2b955be06242c9aba8c`。启动时本地/GitHub/算力远端一致，远端工作树干净。训练 YAML、权重和选模规则不变。

GPU 冒烟使用独立 288 张 Val：四检查点×三档共 3,456 张 PNG 与各自原生生成入口逐像素相同，路径均属于 Val；联合入口另验收 256 张，质量入口验收 288 张。下表为 PyTorch allocated/reserved 峰值，均未 OOM。

| 入口 | batch | allocated / reserved GiB |
|---|---:|---:|
| 配对生成 | 96 | 3.101 / 5.209 |
| 联合评测 | 256 | 1.307 / 1.521 |
| Clean-FID | 64 | 0.953 / 1.309 |

冒烟证据：`outputs/reports/val/smoke/gpu_and_parity.json`；其性能数字不作为完整 Val 结论。

## CelebA-HQ 内部 Val

以下读取既有 history 对应 checkpoint 的固定 1,500 张×三档验证记录，没有重新训练或重选权重。source/target cosine 使用训练辅助身份教师，不是后文 Pins 冻结 scratch M1 的配对 cosine。结构/RGB best 与 last 均为 epoch 30。

| 模型 / epoch | alpha | source cosine | target cosine | raw AU L1 |
|---|---:|---:|---:|---:|
| v6 best / 21 | 0 | 0.833004 | 0.833004 | 0.020678 |
| v6 best / 21 | 0.5 | 0.547042 | 0.787759 | 0.021541 |
| v6 best / 21 | 1 | 0.139694 | 0.851595 | 0.024355 |
| v6 last / 30 | 0 | 0.847089 | 0.847089 | 0.020446 |
| v6 last / 30 | 0.5 | 0.558941 | 0.798570 | 0.020937 |
| v6 last / 30 | 1 | 0.133410 | 0.861317 | 0.023690 |
| 结构/RGB best=last / 30 | 0 | 0.863472 | 0.863472 | 0.019352 |
| 结构/RGB best=last / 30 | 0.5 | 0.562888 | 0.792881 | 0.020399 |
| 结构/RGB best=last / 30 | 1 | 0.145235 | 0.862831 | 0.022635 |

| checkpoint | Val total | 非对抗合计 | raw AU L1 均值 | 原选模标准 |
|---|---:|---:|---:|---|
| v6 best | 4.340441 | 4.557160 | 0.022192 | total |
| v6 last | 4.461799 | 4.423673 | 0.021691 | total |
| 结构/RGB best=last | 2.890400 | 2.982375 | 0.020796 | non_adv_total |

v6 非对抗合计由 `total - adversarial` 得到；两版损失定义不同，不能用总损失跨模型判定优劣。内部 Val AU 改善也不能替代 Pins 上的独立 ECR 或隐私评测。

## Pins Val 联合指标

冻结 scratch M1 epoch 69 / M3 epoch 49，三档全用相同的 2,604 张、代理身份和 256×256 几何画布。原图 Top-1/5 为 86.87% / 94.12%。FAR=1% 阈值 `0.3777791306581295` 来自本批 Val（50,000 负对、32,335 正对），故以下 TAR 明确是 **Val 标定集上的配对 TAR**，不是独立 Test TAR；原图与自身配对的 TAR=100% 也不是身份验证正对的 TAR。

表中 Top-1/5、TAR、ECR、Macro-ECR 均为百分比。结构/RGB 两份 epoch 30 检查点的下列指标相同，合并展示；远端仍保留四份独立完整报告。

| checkpoint | alpha | Top-1 | Top-5 | TAR | 配对 cosine | ECR | Macro-ECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6 best | 0 | 41.40 | 67.47 | 74.39 | 0.556499 | 56.26 | 35.10 |
| v6 best | 0.5 | 23.46 | 48.81 | 52.76 | 0.413705 | 53.15 | 33.44 |
| v6 best | 1 | 5.26 | 17.47 | 20.08 | 0.208890 | 48.20 | 30.86 |
| v6 last | 0 | 39.98 | 65.75 | 73.50 | 0.546410 | 56.18 | 34.06 |
| v6 last | 0.5 | 22.66 | 47.73 | 52.46 | 0.410922 | 53.26 | 32.36 |
| v6 last | 1 | 5.07 | 16.97 | 19.16 | 0.203573 | 48.27 | 31.59 |
| 结构/RGB best=last | 0 | 52.42 | 76.15 | 87.44 | 0.673934 | 59.83 | 38.73 |
| 结构/RGB best=last | 0.5 | 37.14 | 63.17 | 71.39 | 0.538115 | 56.14 | 36.68 |
| 结构/RGB best=last | 1 | 6.76 | 19.89 | 22.20 | 0.225731 | 46.85 | 30.59 |

三点逐样本单调率：v6 best 67.82%、v6 last 66.09%、结构/RGB best/last 66.86%；三点聚合均值 Spearman 均为 −1。不能据此推断十一点或连续 alpha 单调。

相对 v6 best，结构/RGB 在 alpha=0.5 的 ECR 增加 3.00 pp，但 TAR 增加 18.63 pp；alpha=1 的 ECR 降低 1.34 pp、TAR 增加 2.11 pp，未显示全面提升。ECR 是冻结 FER 预测一致率，不是人工表情真值准确率。完整报告另保留逐类别转移、JS 散度、置信筛选与分布统计；原图置信度≥0.7 仅 272 张，≥0.8 仅 12 张，不宜过度解释小子集。

## Pins Val AU 与质量

AU 从最终 PNG 重读，采用冻结 FP32 LibreFace 原始连续输出；FID 参考同一 Val 原图几何 canvas，使用 Clean-FID clean 模式；再检测采用冻结 MediaPipe。以下仍是同一 2,604 张，不能直接把不同子集的历史 Test FID 拼进本表。

| checkpoint | alpha | raw AU L1 | Clean-FID | 再检测率 | 检出 / 总数 |
|---|---:|---:|---:|---:|---:|
| v6 best | 0 | 0.028837 | 28.989 | 99.92% | 2602 / 2604 |
| v6 best | 0.5 | 0.028790 | 35.316 | 99.88% | 2601 / 2604 |
| v6 best | 1 | 0.035025 | 45.167 | 99.39% | 2588 / 2604 |
| v6 last | 0 | 0.029453 | 29.219 | 99.88% | 2601 / 2604 |
| v6 last | 0.5 | 0.029289 | 35.451 | 99.88% | 2601 / 2604 |
| v6 last | 1 | 0.035402 | 45.198 | 99.50% | 2591 / 2604 |
| 结构/RGB best=last | 0 | 0.028214 | 28.359 | 99.88% | 2601 / 2604 |
| 结构/RGB best=last | 0.5 | 0.028091 | 30.663 | 99.88% | 2601 / 2604 |
| 结构/RGB best=last | 1 | 0.036094 | 43.013 | 99.65% | 2595 / 2604 |

结构/RGB 的 FID 三档均低于 v6 best，但强匿名 AU 误差高出 3.05%，且联合隐私与表情指标没有同步改善；保留 v6 主结果，不认定全面升级。AU 使用训练教师，FID 是分布距离，再检测仅表示检测器能找到人脸，三者都不能替代独立表情或匿名性结论。未补历史 cGAN 全系列、多 seed、稠密 alpha 或等隐私水平比较。

## 完整性与可追溯性

- 本地静态/严格配置、远端 Ruff、155 项目标测试、完整 282 项测试通过；GPU 正式 batch 冒烟与原生像素一致性通过。没有新增训练。
- 完整审计核验四份报告、十二组 AU/质量、31,248 张 PNG 的精确样本集与 256×256 尺寸，以及 checkpoint、代理配对和掩码来源。结构/RGB best/last 的全部汇总指标一致。
- 预先冻结的 168 个文件 SHA-256 全部不变，覆盖训练配置、best/last、history、评测器/教师与历史报告。旧 Test 产物未覆盖。Val 路径与 Train/Test 无交集，路径序列 SHA-256 为 `708f08328e659069537d8dcdc8319d8d28e9981b360d8822460147d571686710`。
- CelebA-HQ 内部 Val 用于原选模，Pins Val 用于 FAR 标定，两者不同；本轮没有改变权重选择。全部原始 JSON / CSV / PNG / NPZ 仅保存在算力远端，未同步到本地或 Git。

远端项目根目录 `/root/autodl-tmp/facial-recog-homework` 下的独立产物：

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

`cgan_completion.json` 汇总每份检查点、每档完整指标与对应内部 history；`joint/{v6_best,v6_last,structure_rgb_best,structure_rgb_last}.{json,csv,png}` 保存详细联合结果，`quality/cgan.{json,csv}` 保存质量结果，`cgan_paired/` 保存代理、逐样本 AU 数组和检查点审计。冻结协议见 [Val 口径](../decisions/M2_CGAN_VAL_PROTOCOL.md)，复现入口见 [远端备忘](../REMOTE_RUNBOOK.md#cgan-val-补齐)。
