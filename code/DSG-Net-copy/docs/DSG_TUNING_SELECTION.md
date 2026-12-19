# DSG-Net 最优配置

选择 **rotate_fit_gate995**。以 CLE_ac_v1 固定 test 的三种子 Macro-F1 均值为主，同分用 Macro-AUROC 决定。基线和最优配置使用相同的原始权重和数据划分。完整候选、逐种子数据及实验出发点见 [排名](../audit/ranking.csv)、[逐种子结果](../audit/per_seed.csv) 和 [实验记录](DSG_TUNING.md)。

## 推理改动

1. 保留原 OCA、DOSE-Strip 和 checkpoint。原图最高类别概率低于 0.995 时，加入 ±10° 反射边界旋转及水平翻转。
2. 对原图和三个额外视图做概率加权。每种子用同 checkpoint、原图置信度低于 0.99 的 val 样本拟合一组共享权重，向原图半权方案收缩。最终配置调整推理触发阈值，复用拟合权重。
3. 用同种子 val 预测拟合良恶性条件对数几率的斜率和截距。推理保持正常及病灶总概率，修正良恶性在病灶分支内的比例。

## 三种子 test 结果

| 指标 | 原 DSG-Net | 最优配置 | 提升（百分点） |
| --- | ---: | ---: | ---: |
| Macro-F1 | 96.2342% | 96.5833% | +0.3491 |
| Accuracy | 96.2384% | 96.5856% | +0.3472 |
| Weighted-F1 | 96.2456% | 96.5914% | +0.3458 |
| Balanced Accuracy | 96.1777% | 96.5468% | +0.3691 |
| Macro-AUROC | 99.4842% | 99.5388% | +0.0545 |
| Macro Sensitivity | 96.1777% | 96.5468% | +0.3691 |
| Macro Specificity | 98.0992% | 98.2779% | +0.1787 |
| Cohen’s κ | 94.3416% | 94.8646% | +0.5230 |
| MCC | 94.3542% | 94.8738% | +0.5196 |

| 种子 | 原 Macro-F1 | 优化 Macro-F1 | 平均前向次数 |
| --- | ---: | ---: | ---: |
| 42 | 96.3673% | 96.7176% | 1.4375 |
| 43 | 97.4079% | 97.5829% | 1.3073 |
| 44 | 94.9274% | 95.4494% | 1.5052 |

九项 test 指标在三个种子上均提高。平均前向次数由 1.00 增至 1.4167。低开销备选 **rotate_learned_cascade_subtype** 的 Macro-F1 同为 96.5833%，Macro-AUROC 为 99.5131%，平均前向 1.2199 次。

val Macro-F1 从 97.9236% 到 97.8151%。按 test 图像分层配对重采样得到的 Macro-F1 提升描述性区间为 [-0.0014, 0.7613] 个百分点。本轮多次使用固定 test 指导设计与选型，泛化提升仍需独立数据验证。

## 模块实验

OCA 方向熵与 DOSE 真对角条带联合版，在匹配重训中从 95.1145% 提升到 95.7625%，低于原 checkpoint。局部 DOSE 和跨尺度 OCA 与对应微调控制持平。单前向备选为 50% 同种子翻转蒸馏权重插值，保持原网络拓扑，test Macro-F1 为 96.2932%，比基线高 0.0590 个百分点。

## 从干净副本复现

在 ubuntu-server 项目根目录内激活 Conda sunfuxiang。原始 checkpoint 路径和 SHA-256 见 [配置清单](DSG_TUNING_SELECTION.json)。

```bash
mkdir -p runs
python fit_dsg_views.py --rotation
bash run_dsg_batch.sh runs/rotation_fit rotate_fit_shared > runs/rotation_fit.log 2>&1
bash run_dsg_batch.sh runs/reproduced rotate_fit_gate995 > runs/reproduced.log 2>&1
```

干净 Git 副本重做的三份视图权重、三份校准输入及六份最终 val/test 预测与归档逐字节一致，见 [复现记录](../audit/view_budget/rotate_fit_gate995/clean_checkout_reproduction.json)。完成配置和 checkpoint 核验数见 [审计覆盖](../audit/coverage.json)。
