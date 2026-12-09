# M2-Core-1 v4：AU 保持实验

记录日期：2026-12-09。当前状态：**正式训练已启动，尚无训练完成或外部评测结论**。

## 配置、数据与版本

- 代码提交：`9a01e98`；正式训练提交（含配置）：`8ab43f4ad63156a3b77da6d436fbbf2509fc2035`；分支 `codex/m2-au-preservation`。随后文档提交不改变此次训练代码。
- [训练配置](../../../configs/anonymizer/cgan_alpha_v4_au.yaml) SHA-256：`78559b0461d7114605d20f916afe59bc8915869e29051cd57645ca53a4541056`。
- 保留 v3 的五项损失、正确 ADA 统计、seed 42、batch 96、30 epochs、G/D BF16；新增冻结 FP32 RepVGG 教师，原始连续 AU 的 mean L1 权重为 8。详见 [设计决策](../decisions/M2_CORE1_AU_PRESERVATION.md)。从头训练，不续训 v3。
- CelebA-HQ Train 共 26,941 张几何有效图，59 张缺失几何按既有规则跳过；固定内部划分为 Train 25,441 / Val 1,500，drop_last 后每轮训练 25,440 张（265 steps）。官方 Test 未用于训练或选权重。
- 启动前扫描全部 26,941 份几何与对应图片：画布均为 256×256、AU 四边形均有效；沿用 v1 身份代理校准，q50=0.1157、q95=0.3510。
- 设备：`autodl-face-homework-4080s`，RTX 4080 SUPER（驱动报告 32 GiB），Python 3.12.3、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130、timm 1.0.9。

## 已验证

本机仅执行静态编译、配置加载和 diff 检查；模型、梯度、单元测试与 GPU 验证全部在远端。

| 检查 | 结果 |
|---|---|
| Ruff / 目标测试 / 完整 pytest | 全部通过 / 66 passed / 104 passed |
| 权重加载 | SHA-256 一致，362 个 state-dict 项严格匹配，参数 9,688,948 |
| 梯度与冻结 | 原图目标无梯度；生成分支有有限非零梯度；教师参数无梯度，参数与 BN buffers 不变 |
| 翻转与尺度 | 图像和四边形同步翻转；保留负的原始 AU 输出；BF16 外层下教师仍输出 FP32 |
| 旧行为和续训 | 原五项损失保留；旧配置可用；AU 合同改变或开关不一致时拒绝续训 |
| 正式 batch 冒烟 | batch 96，1 个训练 step + 24 张 Val，预览、best/last、history 与 AU 元数据均有效 |
| 冒烟显存 | peak allocated 7.645 GiB，peak reserved 10.354 GiB，无 OOM |

冒烟 Train raw AU 为 0.070513、加权为 0.564104；Val raw AU 为 0.052712、加权为 0.421697。它们只证明端到端执行和数值有效，不是模型效果。

首轮权重依据 16 张训练样本的初始化梯度诊断：alpha=0/1 时加权 AU 梯度范数约为加权轮廓项的 24%，为原总损失的 9%–10%。尚未进行权重消融，不能称为最优值。

## 正式运行与待验收项

启动时间为 **2026-12-09 19:10:40 +08:00**。screen 会话 `m2_cgan_v4_au`，启动 PID 31205；日志已核实数据数量、训练提交、配置 hash、教师 hash 和 raw/FP32/weight=8 合同。启动验收已推进到首轮 step 100/265，累计 G/D loss 为 13.2493/2.0163，吞吐约 193.6 samples/s，无 OOM 或异常退出。

当前 best epoch、最终内部 Val、Pins 隐私/ECR、质量和单调性指标均待训练与评测完成后填写。v4 total loss 新增 AU 项，不能直接用其数值与 v3 total 判断优劣。

训练结束后先核验 history、best/last、AU 合同与 ADA 状态，再用 best checkpoint 生成 Pins 共同 Test 子集的 alpha=0/0.5/1 三档，运行 [联合评测](../../../configs/eval/joint_cgan_alpha_v4_au.yaml)。与 [v3](M2_CORE1_V3_ADA_RESULTS.md) 保持相同的 2,585 张、geometry canvas、冻结 scratch M1/M3 和三个采样点；v3 Top-1 为 32.88%/16.71%/4.10%，ECR 为 47.93%/42.51%/41.04%。[质量配置](../../../configs/eval/quality_cgan_alpha_v4_au.yaml) 已备好，尚未运行。

连续 AU 保持是否改善 ECR、是否损害隐私、对边界裁剪的敏感性，以及 alpha=0 的重建表现均尚无正式结论；ControlNet 未接入 AU。

## 远端产物

以下均相对于 `/root/autodl-tmp/facial-recog-homework`，不下载到本机，不纳入 Git：

```text
checkpoints/external/libreface/repvgg_disfa_all.pt
outputs/reports/validation/cgan_alpha_v4_au/{preflight,gradient_probe,gpu_smoke}.json
checkpoints/smoke/cgan_alpha_v4_au_batch96/{best.pt,last.pt,history.json}
outputs/logs/m2_cgan_v4_au_20261209.log
checkpoints/anonymizer/cgan_alpha_v4_au/          # 训练写入
outputs/anonymized_cgan_alpha_v4_au/            # 待生成
outputs/reports/joint/m2_core1_cgan_alpha_v4_au.{json,csv,png}  # 待评测
outputs/reports/quality/m2_core1_quality_v4_au.{json,csv}      # 待评测
```

查看日志：`tail -f outputs/logs/m2_cgan_v4_au_20261209.log`。启动脚本位于远端 `/root/autodl-tmp/tmp/run_m2_cgan_v4_au.sh`，明确设置数据盘缓存和 TMPDIR 后执行模块入口。
