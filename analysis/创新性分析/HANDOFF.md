# 交接文件：DSG-Net 最终方案相对 ConvNeXt-T 的创新性分析

> 任务：结合代码，分析 `DSG-Net-copy` 中最终（第四轮）方案相对 baseline ConvNeXt-T 的创新性，输出技术文档到
> `/home/login/data/cle/auto/OptimizeNetwork/DSG-Net/DSG-Net-copy/创新性分析/`。
> 服务器：本机 `ssh ubuntu-server`（login@192.168.1.160）。

## 进度

| 阶段 | 状态 |
|---|---|
| 1. 梳理目录 | ✅ 完成 |
| 2. baseline ConvNeXt-T 代码（`models/Convnext.py`） | ✅ 完成 |
| 3. DSG-Net 结构（`models/optimize/convnext_cle_dsg.py`，正式网络 `convnext_tiny_cle_oca_strip`） | ✅ 完成 |
| 4. 最终方案推理链路（第四轮）代码 | ✅ 完成 |
| 5. 撰写 `创新性分析/DSG-Net最终方案创新性分析.md` | ✅ 完成并已上传 |

## 已确认结论（附代码位置）

1. **两个目录的网络结构相同**。`DSG-Net-copy/models/optimize/convnext_cle_dsg.py` 与原版只差：depths/dims 参数化、`pool_features` 钩子（默认还是 GAP）。最终方案的骨干仍是 `convnext_tiny_cle_oca_strip` = ConvNeXt-T + OCA(stage 索引 1、2 输出后) + DOSE-late(stage3 的 block 2/5/8，k=15)，新增 38,592 参数（OCA 576 + DOSE 38,016）。
2. **OCA**（`_OCACore`）：在 fp32 下做有限差分 → 4 方向 |gx|,|gy|,|gx+gy|,|gx−gy| 的 3×3 局部均值 → 方向集中度 dom=max/sum → 逐图 z-score 后取 sigmoid 得到 w → `x + s⊙x⊙w`，s 零初始化。
3. **DOSE**（`_DOSECore`/`DOSEBlock`）：作用在 dwconv 输出上；全局 4 方向能量归一化得到逐通道门控 g(B,4,C)，对 1×15 条带 h、15×1 条带 v、组合 h(v)、v(h) 四路加权 → `y + s⊙Σg_i b_i`，s 零初始化。
4. **最终第四轮方案**（`run_dsg_round4_onepass_live.py`）：
   - (a) 同种子权重插值（`dsg_round4_weight_blend.py`）：`torch.lerp(原DSG, r2_full_decay, f)` 作用于全部浮点张量，f∈{0.35,0.65}，用 val NLL 选：s42=0.35，s43/s44=0.65。r2_full_decay 的结构同为 oca_strip（`models/dsg_round2.py` FROM_IMAGENET，不挂残差）；训练见 `train_dsg_trial.py`：从 ImageNet 初始化、300ep、早停 30、lr 1e-4，分层学习率：stage 按 0.77^(3−i) 衰减，OCA/DOSE 2.5× 且 wd=0，head/norm 1.5×。
   - (b) 单次前向：用 hook 取 `model.oca2` 输出的空间均值（384 维），即"OCA 特征"（`run_dsg_round2_local.raw_and_feature`）。
   - (c) 病灶图库复核：train 中良/恶性（labels<2）原图的 OCA 特征，经 `standardized`（按 train 均值、sqrt(std) 标准化后 L2 归一化）→ 余弦相似 → 取 top-36（`dsg_round4_extended_gallery.neighborhood/vote`：以 top-1 差值 δ 做 softmax，温度=clip(0.5·spread, 0.012, 0.08)，按类别计数^0.5 平衡）→ 投票 r。门控 max p<0.998（`dsg_round2_memory_gate.apply`，kind=overall）：只改良恶性相对 logit：`q = σ((1−α)·logit(p_mal/p_ben) + α·logit(r))`，病变总概率保持不变。α 由 `dsg_round4_trust_limits.fit_local` 在 val 上拟合：类别平衡 NLL + 0.075α²，上界 0.775（s43 的 α≈0.371）。
   - (d) 正常/病变复核（`dsg_round4_normal_evidence` + `dsg_round3_coarse.correct`）：用同一 OCA 特征，在含正常类的全 train 图库上取 24 近邻投票得到正常 logit；只在 |logit(p_norm) − log max 条件亚型| < margin=5 时按三角支持度 support 生效：`σ(score + support·w·clip(local−score,±5))`，w 由 val 拟合（s43≈0.134），良恶性比值保持不变。
   - (e) 有界仿射校准（`dsg_round2_calibration.transform`）：threshold=1.01（作用于全部样本），lesion logit 与 malignant logit 各做 `(1+s)·z+b`，界 b∈±0.32，s∈±0.16，val 上自然 NLL + 0.06‖θ‖²。
5. **逐步消融（三种子 test 均值）**，数据来自 `实验数据/round4/final/ranking.csv`、`per_seed.csv`、`实验数据/指标总表.csv`：
   | 阶段 | Macro-F1 | Acc | Macro-AUROC |
   |---|---|---|---|
   | ConvNeXt-T | 95.5827 | 95.6019 | 99.4672 |
   | 原 DSG-Net（结构） | 96.2342 | 96.2384 | 99.4842 |
   | r2_full_decay 单独 | 95.8237 | 95.8333 | 99.5606 |
   | + 权重插值（逐种子 val 选择） | 96.3436 | 96.3542 | 99.6928 |
   | + 病灶图库 k36（trust_size_grid） | 97.2256 | 97.2222 | 99.7273 |
   | + 正常/病变复核 | 97.2256 | 97.2222 | 99.7289 |
   | + 仿射校准（最终） | 97.2256 | 97.2222 | 99.7329 |
   第三轮：97.0560，平均前向 1.4954；第四轮为 1.0。
6. **必须如实说明的局限**：64ep 严格重训对照中 r4_dsg 95.630 < r4_plain 95.739（`round4/final/training/models.csv`）；test 在开发阶段被反复用于选型；相对第三轮配对 bootstrap 区间为 −0.51~+0.82pp；图库检索有额外开销。

## 状态
- 主文档已完成、经逐项数据校验并上传：`创新性分析/DSG-Net最终方案创新性分析.md`。
- 已补齐 `r2_full_decay` / 插值精确均值、三种子全部拟合参数（α、w、仿射参数）、累计混淆矩阵与 bootstrap 描述性区间。
- 可选的后续工作：补充前三轮演进的叙述；把文档转成 docx 或论文格式。
