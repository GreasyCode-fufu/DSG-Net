# DSG-Net 实验数据索引

[优化说明](../优化说明.md) 给出原模型、四轮优化、ConvNeXt 对照和复现方法。除计量次数和以百分点标注的差值外，指标 CSV 使用 0 到 1 的比例，乘以 100 后得到百分比。

| 文件或目录 | 用途 |
| --- | --- |
| [指标总表](指标总表.csv) | 历史 ConvNeXt-T、原 DSG-Net 和四轮入选方案的三种子 test 均值 |
| [逐种子对比](逐种子对比.csv) | 上述方案每个种子的 val/test 指标 |
| [第一轮](round1/) · [第二轮](round2/) · [第三轮](round3/) | 各轮排名、指标和选型归档 |
| [第四轮排名](round4/final/ranking.csv) · [完整种子明细](round4/final/per_seed.csv) | 复核 1,327 个完整配置和上一轮参照 |
| [训练对照](round4/final/training/) · [不完整记录](round4/final/partial.json) | 核对重新训练的模块与 ConvNeXt-T 配对结果 |
| [历史原图与同类推理对照](round4/historical/) | 历史 ConvNeXt-T 与原 DSG-Net 配对预测、协议元数据及指标 |
| [最终方案](round4/selected/final_affine/) | 最终仿射校准参数、复跑的六份逐图预测和指标 |
| [权重来源](round4/interpolated_checkpoint_sources.json) · [搬迁前复跑校验](round4/final/archive_replay.json) | 权重来源、哈希和逐图预测校验值 |

原始 CLE 图像、插值权重和训练图库由现有数据目录与优化仓库提供。历史 JSON 和 CSV 保持原始内容，其中记录的绝对路径可能对应搬迁前的目录。同目录的 [复现脚本](replay_round4.py) 从现在的优化仓库读取所需文件。
