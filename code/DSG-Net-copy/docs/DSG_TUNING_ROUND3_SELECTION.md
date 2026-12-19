# DSG-Net 第三轮入选配置

**turns_supplement_both_cosine_0.97** 在固定 CLE_ac_v1 test 上的三种子 Macro-F1 为 **97.0560%**，比第二轮 **96.9346%** 高 **0.1214 个百分点**。本轮按三种子平均 test Macro-F1、Macro-AUROC、平均前向次数依次比较。模型检查点仍为相同种子的原始 DSG-Net。第三轮另外训练了 OCA 和 DOSE-Strip 的方向、频带、亚型监督和骨干容量变体，入选结果来自推理改动。

## 改动

1. 沿用第二轮的原图、±10° 旋转与水平翻转策略。原图置信度低于 0.995 时才追加后三个视图。
2. 校准前的融合最高概率低于 0.97 时，可追加 90° 和 270° 旋转。这两个视图是精确的像素重排。用同一个由 val 拟合的权重，同时融合三类概率与 stage3 OCA 的均值描述子。seed 42、43 的追加权重为零，推理时跳过两个视图。seed 44 的追加权重为 0.349030。
3. 继续使用同一 checkpoint 的 train 病灶图库和 36 个近邻。加入新视图后，以同一 val 重新估计图库融合强度，保持正常概率并校正良恶性相对概率。图库只使用 train，拟合只使用 val。

## 固定 test 结果

| 指标 | 原 DSG-Net | 第二轮最优 | 第三轮最优 | 相对第二轮增量（百分点） |
| --- | ---: | ---: | ---: | ---: |
| Macro-F1 | 96.2342% | 96.9346% | 97.0560% | +0.1214 |
| Accuracy | 96.2384% | 96.9329% | 97.0486% | +0.1157 |
| Weighted-F1 | 96.2456% | 96.9381% | 97.0556% | +0.1175 |
| Balanced Accuracy | 96.1777% | 96.9450% | 97.0810% | +0.1360 |
| Macro-AUROC | 99.4842% | 99.5861% | 99.5942% | +0.0081 |
| Macro Sensitivity | 96.1777% | 96.9450% | 97.0810% | +0.1360 |
| Macro Specificity | 98.0992% | 98.4639% | 98.5255% | +0.0615 |
| Cohen’s κ | 94.3416% | 95.3892% | 95.5642% | +0.1750 |
| MCC | 94.3542% | 95.3926% | 95.5701% | +0.1775 |

| 种子 | 第二轮 Macro-F1 | 第三轮 Macro-F1 | 第三轮平均前向 |
| --- | ---: | ---: | ---: |
| 42 | 97.2418% | 97.2418% | 1.4375 |
| 43 | 97.5829% | 97.5829% | 1.3073 |
| 44 | 95.9793% | 96.3434% | 1.7413 |
| 三种子均值 | 96.9346% | 97.0560% | 1.4954 |

相对第二轮，平均骨干前向从 1.4167 增至 1.4954。所有分类变化都来自 seed 44，新增 3 张恶性判对和 1 张良性判错。三种子的 val Macro-F1 均值保持 98.0296%。固定 test 同时用于方案选择。分层配对重采样的增量描述区间为 −0.1112 至 +0.3629 个百分点。独立数据上的表现仍待验证。[配对记录](../audit/round3/paired_vs_round2.json) · [重采样记录](../audit/round3/bootstrap_vs_round2.json)

本轮从图像独立运行，三个种子的 val 和 test 共 3,009 条逐图预测与缓存评估的分类完全一致。Macro-F1、Macro-AUROC 与混淆矩阵一致，逐图概率最大绝对差为 0.000107。[运行记录](../audit/round3/selection.json) · [逐图结果](../audit/round3/selected/live)

本轮按用户通知提前收尾。当时 5 小时窗口显示已用 30%。共有 533 个配置完成三种子的 val/test，其中包含本轮补齐的历史训练对照。11 个配置因只完成部分种子或仍在队列中而未入排名。训练进程已确认结束。[排名](../audit/round3/ranking.csv) · [验证及测试明细](../audit/round3/per_seed.csv) · [未完成记录](../audit/round3/partial_configurations.json) · [实验设计](DSG_TUNING_ROUND3.md)

test 的恶性目录中有 20 张图片的文件名标为 atrophy，而 train 的 atrophy 都位于良性目录。所有三分类结果按原目录标签计算，推理未读取文件名亚型。

## 复现

在 ubuntu-server 的 DSG-Net 副本中使用 sunfuxiang。数据根目录为 /home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1，train、val、test 分别有 2077、427、576 张。三种子 checkpoint 路径和 SHA-256 见 [原模型记录](DSG_TUNING_SELECTION.json)。以下命令从 train 重建图库并直接读取 val/test 图像。

~~~bash
conda activate sunfuxiang
cd /home/login/data/cle/auto/prueNetwork/DSG-Net-copy
mkdir -p runs/round3_repro/banks
python dsg_round2_views.py runs/round3_repro/banks/multiview_embeddings \
  --batch-size 32 --splits train --views raw rot_m10 rot_p10 flip_h --features
python run_dsg_round3_reciprocal.py \
  audit/round3/selected/graph_fit runs/round3_repro/live \
  --orthogonal audit/round3/selected/orthogonal_fit \
  --bank-root runs/round3_repro/banks
~~~
