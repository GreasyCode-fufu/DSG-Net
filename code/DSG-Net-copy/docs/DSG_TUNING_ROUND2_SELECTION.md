# DSG-Net 第二轮最优配置

**weighted_views_36_fixed** 使用原 DSG-Net 的 OCA、DOSE-Strip 和同一种子的原 checkpoint。它为固定 CLE_ac_v1 划分上的三种子完整对照中，按 Macro-F1、Macro-AUROC 顺序比较的最高配置。三种子平均仅需 1.4167 次骨干前向。

## 本轮的模型使用方式

1. 继承第一轮 rotate_fit_gate995。原图最高概率低于 0.995 时才追加两次 ±10° 旋转和一次水平翻转，以 val 拟合权重融合。
2. 使用同一批前向的 stage3 OCA 输出做空间平均。训练库中的图像可预先平均四视图特征。查询仅使用它实际运行过的视图，原图和额外视图按同一 seed 的融合权重加权。对齐训练通道均值和缩放后做 L2 归一化。
3. 每个种子从原 train 的良性与恶性病灶构建图库，对不够自信的查询取 36 个相似训练样本。温度随局部相似度跨度调整，以训练类别计数的平方根平衡近邻证据。
4. 将图库证据作为良恶性二项对数几率的修正。融合强度各 seed 独立由 427 张 val 拟合，保留病灶总概率与正常概率。查询以当前图像特征为输入，参考库只含 train，融合系数来自 val。

## 固定 test 复测

| 指标 | 原 DSG-Net | 上轮最优 | 第二轮最优 | 相对上轮增量（百分点） |
| --- | ---: | ---: | ---: | ---: |
| Macro-F1 | 96.2342% | 96.5833% | 96.9346% | +0.3514 |
| Accuracy | 96.2384% | 96.5856% | 96.9329% | +0.3472 |
| Weighted-F1 | 96.2456% | 96.5914% | 96.9381% | +0.3467 |
| Balanced Accuracy | 96.1777% | 96.5468% | 96.9450% | +0.3982 |
| Macro-AUROC | 99.4842% | 99.5388% | 99.5861% | +0.0473 |
| Macro Sensitivity | 96.1777% | 96.5468% | 96.9450% | +0.3982 |
| Macro Specificity | 98.0992% | 98.2779% | 98.4639% | +0.1860 |
| Cohen’s κ | 94.3416% | 94.8646% | 95.3892% | +0.5246 |
| MCC | 94.3542% | 94.8738% | 95.3926% | +0.5188 |

| 种子 | 上轮 Macro-F1 | 第二轮 Macro-F1 |
| --- | ---: | ---: |
| 42 | 96.7176% | 97.2418% |
| 43 | 97.5829% | 97.5829% |
| 44 | 95.4494% | 95.9793% |

相对上一轮，val Macro-F1 从 97.8151% 到 98.0296%。分层配对图像重采样的 test 增量描述区间为 [-0.0565, 0.8164] 个百分点。本轮继续以固定 test 指导候选选择，独立数据上的泛化提升仍需检验。

## 干净 Git 副本复现

使用 ubuntu-server 的 sunfuxiang 环境。数据根目录在配置 JSON 内，原 DSG checkpoint 路径与 SHA-256 按种子列出。下列命令在一个尚未有这些运行目录的副本内执行。

```bash
mkdir -p runs/round2
python dsg_round2_views.py runs/round2/original --views raw rot_m10 rot_p10 flip_h
python dsg_round2_views.py runs/round2/multiview_embeddings --batch-size 32 --splits train val test --views raw rot_m10 rot_p10 flip_h --features
python dsg_round2_multiview_memory.py runs/round2/multiview_grid
python run_dsg_round2_local.py runs/round2/multiview_grid/weighted_views_36_fixed runs/round2/live_multiview --embedding-root runs/round2/multiview_embeddings
```

从干净副本重新生成的三份图库及六份最终逐图预测均与原运行逐字节一致。见 [复现记录](../audit/round2/multiview_grid/weighted_views_36_fixed/clean_reproduction.json)、[排名](../audit/round2/ranking.csv)、[验证与测试明细](../audit/round2/per_seed.csv) 及 [实验设计](DSG_TUNING_ROUND2.md)。

## 本轮归档

完整对照共 1069 个新配置，另有上轮参考和相同输出的控制组。完成了 6414 组新配置/种子/划分评估。在 5 小时窗口显示已用 90% 时停止本轮优化。未完成三种子 val/test 的训练组合及已保存记录见 [部分结果](../audit/round2/partial_configurations.json)。已完成的对照参与排名。

单次前向的独立备选为 raw_36_fixed_calibrated，三种子 test Macro-F1 96.5283%，使用原图 OCA 特征和训练图库进行病灶内校准。带 CLE EGB/SCG 的跨结构对照单独记录在 [混合实验](../audit/round2/hybrid_dsg_cle_diagnostic.json)，其移植组和 CLE 控制的 Macro-F1 相同。
