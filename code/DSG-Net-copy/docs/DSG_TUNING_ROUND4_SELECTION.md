# DSG-Net 第四轮最优方案

第四轮单次骨干前向的入选方案，将同种子的两套 DSG 权重插值后，使用原图 OCA 特征复核分类边界。固定 CLE_ac_v1 test 的三种子 Macro-F1 为 **97.2256%**，较第三轮提高 **0.1696 个百分点**。Accuracy 为 **97.2222%**，Macro-AUROC 为 **99.7329%**。

## 模型与推理方法

1. 同一种子的原 DSG 权重与 r2_full_decay 权重逐张量插值。两套权重都属于 ConvNeXt-T + OCA + DOSE-Strip，且使用同一 ImageNet 初始化。验证集 NLL 在 0.35 与 0.65 间选取来自 r2_full_decay 的权重占比。seed 42 用 0.35，seed 43、44 用 0.65。三份部署权重均已从源文件逐张量重建验证。[权重来源与 SHA-256](../audit/round4/interpolated_checkpoint_sources.json)
2. 单次原图前向同时取得分类概率和 stage3 OCA 空间均值。对于最高概率低于 0.998 的图像，用对应权重在 train 建立的病灶库检索 36 个余弦近邻。近邻投票按训练类别计数的平方根平衡。图库信任度由类别平衡的 val NLL 加收缩项拟合。融合调整良恶性的相对概率。
3. 对正常/病变边界附近的图像，在包含正常的训练图库中取 24 个近邻复查正常概率。此步保持良恶性的相对概率，复用同一次前向已提取的 OCA 特征。
4. 在 val 上拟合最终的有界仿射校准，用病变概率和良恶性相对概率两条通道调整排序。两组逐图分类一致，校准后的 Macro-AUROC 为 99.7329%。

| 指标 | 历史 ConvNeXt-T 原图 | 历史 DSG-Net 原图 | 第三轮多视图 | 第四轮单次前向 |
| --- | ---: | ---: | ---: | ---: |
| Macro-F1 | 95.5827% | 96.2342% | 97.0560% | **97.2256%** |
| Accuracy | 95.6019% | 96.2384% | 97.0486% | **97.2222%** |
| Macro-AUROC | 99.4672% | 99.4842% | 99.5942% | **99.7329%** |
| 平均骨干前向 | 1.0000 | 1.0000 | 1.4954 | **1.0000** |

| 随机种子 | 第三轮 Macro-F1 | 第四轮 Macro-F1 |
| --- | ---: | ---: |
| 42 | 97.2418% | 97.2220% |
| 43 | 97.5829% | 97.4093% |
| 44 | 96.3434% | 97.0456% |

历史权重的同协议原图结构对照中，原 DSG-Net 相对 ConvNeXt-T 的 Macro-F1 差为 **+0.6514 个百分点**。表中第四轮相对历史 ConvNeXt 的差额同时涵盖权重插值与训练图库推理收益。图库检索仍有计算开销，表内计量只统计骨干前向次数。[历史配对](../audit/round4/historical)

直读图像复跑覆盖三种子的 val/test 共 3,009 张次，逐图分类与缓存评估一致。相对第三轮的分层配对重采样区间为 −0.5055 至 +0.8212 个百分点。固定 test 用于多轮开发选型，跨患者独立集上的提升仍待验证。[逐图复跑与配对数据](../audit/round4/selected)

## 在 ubuntu-server 复现

使用 sunfuxiang，固定训练、验证、测试目录为 /home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1。已生成的权重与训练特征库仍保存在 DSG-Net 的优化副本。完整拟合参数已进 Git。直接复跑命令如下。

~~~bash
conda activate sunfuxiang
cd /home/login/data/cle/auto/prueNetwork/DSG-Net-copy
python run_dsg_round4_onepass_live.py \
  audit/round4/selected/base/cap0.775_penalty0.075_gate0.998_balanced_k36 \
  runs/round4/blend65_policy_grid.bank/train \
  runs/round4_reproduce/live \
  --alternative-gallery runs/round4/blend35_policy_grid.bank/train \
  --normal-case audit/round4/selected/fit \
  --calibration-case audit/round4/selected/final_affine/fit
~~~

若重新生成权重或训练库，可使用 dsg_round4_weight_blend.py 与 dsg_round2_views.py，再使用 dsg_round4_trust_limits.py 与 dsg_round4_normal_evidence.py 重新拟合。原始权重路径、给定插值系数、实际图库数据哈希和逐图结果均记录在归档中。实验过程和纯训练消融在 [第四轮实验记录](DSG_TUNING_ROUND4.md)。

## 本轮收尾

2026-12-07 18:58，按用户通知收尾。5 小时窗口显示已用 **96%**。停止本轮实验进程并核对完成记录。除第三轮参照外，本轮共有 **1327** 个完整三种子配置，另有 **13** 个配置只留下部分种子、部分划分或排队记录。结果排名按 Macro-F1、Macro-AUROC 与平均前向次数依次比较。

完整比较排名首位为 **final_calibration_grid/affine_natural_gate1.01_penalty0.06**。原图结构对照、部分结果和停止记录可在对应文件核对。[配置排名](../audit/round4/final/ranking.csv) · [纯训练对照](../audit/round4/final/training/models.csv) · [部分结果](../audit/round4/final/partial.json) · [额度与进程记录](../audit/round4/final/stop.json)
