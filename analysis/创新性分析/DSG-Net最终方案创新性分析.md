# DSG-Net 最终方案创新性分析（以 ConvNeXt-T 为基准）

> 分析对象：`DSG-Net-copy` 第四轮入选方案（排名首位配置 `final_calibration_grid/affine_natural_gate1.01_penalty0.06`）
> 基准：ConvNeXt-Tiny（`models/Convnext.py`，ImageNet-1k EMA 预训练，同一训练协议）
> 数据：CLE_ac_v1（train/val/test = 2,077 / 427 / 576 张，三类：良性病灶 Benign、恶性病灶 Malignant、胃体正常 Normal）
> 指标：固定 test 上 seed 42/43/44 三种子均值
> 本文所有结论都对应到具体代码行为，代码路径相对 `DSG-Net-copy/`。

---

## 0. 一句话结论

最终方案在 ConvNeXt-T 上做了三层改动，可概括为 **"方向结构先验网络 + 权重空间集成 + OCA 特征记忆检索的层级后验校正"**：

1. **网络层**：加入两个零初始化、恒等起步的方向结构模块，即 OCA 方向相干性门控和 DOSE-Strip 方向门控条带上下文，参数只增加 0.14%。
2. **权重层**：同架构、同种子、同 ImageNet 初始化的两条训练轨迹做逐张量线性插值（同种子 model soup）。
3. **推理层**：网络内部的 OCA 特征被复用为检索嵌入，只在 train 上建图库。检索结果按"良/恶性 → 正常/病变 → 有界仿射校准"三级层级，对分类概率做置信度门控、验证集拟合、幅度有界的修正。整个过程仍然**只需一次骨干前向**。

| 指标（test，三种子均值） | ConvNeXt-T | 最终方案 | 提升 |
|---|---:|---:|---:|
| Macro-F1 | 95.5827% | **97.2256%** | **+1.6429 pp** |
| Accuracy | 95.6019% | **97.2222%** | +1.6203 pp |
| Macro-AUROC | 99.4672% | **99.7329%** | +0.2657 pp |
| Cohen's Kappa | 93.3855% | **95.8244%** | +2.4389 pp |
| MCC | 93.4274% | **95.8265%** | +2.3991 pp |
| 平均骨干前向次数 | 1 | **1** | 0 |

---

## 1. 基准：ConvNeXt-T 做了什么

代码：`models/Convnext.py`

- Stem：4×4/4 卷积 + LayerNorm；4 个 stage，depth = [3,3,9,3]，dim = [96,192,384,768]。
- Block：7×7 depthwise 卷积 → LN → Linear(4×) → GELU → Linear → LayerScale(γ=1e-6) → DropPath 残差。
- 分类头：`self.norm(x.mean([-2,-1]))` 全局平均池化（GAP）→ `Linear(768, 3)`。
- 推理：单张图、单次前向、softmax 取 argmax，没有任何后处理。

**它在 CLE 任务上的三个短板**（也就是本方法创新的出发点）：

| 短板 | 具体表现 |
|---|---|
| (1) 感受野各向同性 | 7×7 dwconv 对所有方向一视同仁，没有显式建模腺体、隐窝排列的"方向组织度"，而这正是区分规则（正常/良性）与紊乱（恶性）结构的组织学线索。 |
| (2) 单一训练轨迹 | 最终权重只来自一次 SGD 轨迹，三种子的 test Macro-F1 在 95.24%~95.85% 之间波动，概率排序（AUROC）也受此限制。 |
| (3) 纯参数化决策 | 决策完全由线性头给出。对训练集中已有的"相似病例"没有利用；对最难的良/恶性边界和正常/病变边界没有层级化处理，也没有校准。 |

---

## 2. 最终方案总体结构

```mermaid
flowchart TD
    A["输入图像 224×224（单次前向）"] --> S0["Stem + Stage1"]
    S0 --> S1["Stage2"]
    S1 --> O1["OCA-1 方向相干门控 (192通道)"]
    O1 --> S2["Stage3：block 2/5/8 替换为 DOSE-Strip Block"]
    S2 --> O2["OCA-2 方向相干门控 (384通道)"]
    O2 --> S3["Stage4 → GAP → LN → Head"]
    S3 --> P["softmax 概率 p"]
    O2 -- "forward hook：空间均值 384 维" --> F["OCA 特征 f"]

    subgraph W["权重层（离线）"]
      W1["原 DSG 权重 θA"] --> WL["θ = (1−λ)θA + λθB，λ∈{0.35,0.65}，val NLL 选择"]
      W2["r2_full_decay 权重 θB（分层学习率重训）"] --> WL
    end
    WL -.部署权重.-> A

    subgraph M["OCA 记忆检索（仅 train 图库）"]
      G1["病灶图库：1,201 张良/恶性 train 图"]
      G2["全类图库：2,077 张 train 图"]
    end

    P --> C1{"max p < 0.998 ?"}
    F --> K1["top-36 余弦近邻，类频平衡软投票"]
    G1 --> K1
    C1 -- 是 --> R1["良/恶性相对 logit 融合，信任度 α 由 val 拟合，α ≤ 0.775"]
    K1 --> R1
    C1 -- 否 --> R2
    R1 --> R2["正常/病变边界复核：24 近邻，三角支持度门控"]
    F --> K2["24 近邻投票"]
    G2 --> K2
    K2 --> R2
    R2 --> R3["层级有界仿射校准：lesion logit 与 malignant logit"]
    R3 --> Y["最终三类概率"]
```

代码入口：`run_dsg_round4_onepass_live.py`（直接读图复跑三种子 val/test 共 3,009 张次，逐图结果与缓存评估一致）。

---

## 3. 创新点逐条分析

### 创新点 1：OCA 方向相干性门控（Orientation-Coherence Attention）

**代码**：`models/optimize/convnext_cle_dsg.py` 中的 `_OCACore`；挂载位置 `DSGConvNeXt.forward_features` 里的 `oca1`/`oca2`，在 stage2 和 stage3 输出之后。

**baseline 怎么做**：stage 输出直接进入下一个下采样层，没有空间重标定。

**本方法怎么做**（fp32 下计算，避免 AMP 下差分精度不够）：

1. 对特征 x 做有限差分得到 gx、gy（`_diffs`，边缘复制填充）。
2. 计算 4 个方向的局部能量：|gx|、|gy|、|gx+gy|、|gx−gy|，各做 3×3 平均：e_i(c,h,w)。
3. 逐通道、逐位置计算方向集中度：

$$\mathrm{dom}=\frac{\max_i e_i}{\sum_i e_i}\in[0.25,1]$$

4. 每张图内做 z-score，再取 sigmoid，得到空间组织度图：

$$w=\sigma\left(\frac{\mathrm{dom}-\mu_{hw}}{\sigma_{hw}+10^{-5}}\right)$$

5. 用零初始化的逐通道增益 s 做乘性残差调制：

$$x \leftarrow x + s\odot(x\cdot w)$$

**创新性**：

- **用组织学先验设计算子**：dom 本质上是"局部方向分布熵"的单调替代量。腺体规则排列时方向集中、w 高；恶性结构紊乱时方向分散、w 低。这条组织学判别证据被直接编码成空间注意力。普通 SE/CBAM 类注意力从数据中隐式学习权重，没有这种先验。
- **核心零参数**：OCA 只有逐通道增益 s 一组参数，两处合计 192 + 384 = **576 个参数**。权重 w 完全由特征统计决定，不会在 2,077 张的小样本上过拟合。
- **恒等起步**：s=0 时 OCA 严格等价于恒等映射，ImageNet 预训练函数在训练开始时被完整保留，state-dict 键名也完全兼容。
- **双重角色（最终方案特有）**：`oca2` 的输出还被 forward hook 取出，作为第 4~6 点中检索记忆的嵌入（`run_dsg_round2_local.raw_and_feature`：`layer = model.oca2`）。同一个模块既在网络内部重标定特征，又提供带方向组织度的检索空间，第 4 点会详细说明。

### 创新点 2：DOSE-Strip 方向门控条带上下文（Direction-gated Strip Context）

**代码**：`_DOSECore`、`DOSEBlock`；`DSGConvNeXt(dose='late', dose_k=15)` 只替换 stage3 的 block 2/5/8（`for j in (depths[2]*i//3 - 1 for i in (1,2,3))`，也就是第 3、6、9 个 block）。

**baseline 怎么做**：Block 只有一个固定的 7×7 正方形 depthwise 卷积，感受野形状与图像内容无关。

**本方法怎么做**（插在 dwconv 之后、LN 之前）：

1. 对 dwconv 输出 y，按空间均值计算每通道 4 个方向的能量，归一化为方向分布 g ∈ ℝ^{B×4×C}（`_orientation_energy`）。
2. 构造 4 路方向基响应：水平条带 h = Conv(1×15)，垂直条带 v = Conv(15×1)，以及两路共享权重的组合响应 d1 = h(v(y))、d2 = v(h(y))，后两路用来近似对角或块状结构。
3. 按内容方向分布加权，再做零初始化的残差注入：

$$y \leftarrow y + s\odot\left(g_1 h + g_2 v + g_3 d_1 + g_4 d_2\right)$$

**创新性**：

- **感受野形状由内容决定**：StripConv、SegNeXt 这类条带卷积是无条件的固定条带。DOSE 让每张图、每个通道按自己的方向能量谱分配条带上下文：方向能量强的方向获得更长的上下文。
- **长程低代价**：1×15 和 15×1 两个可分离条带的参数量和计算量远小于 15×15 大核，却让 stage3（14×14 分辨率）几乎覆盖全图的方向上下文。
- **稀疏布置**：只在 stage3 的 3 个 block 插入，共 **38,016 个参数**。代码里保留了 `dose='all'`（stage1~3 全部 block）等候选变体，正式网络选的是稀疏的 late 版本。
- **与 OCA 协同**：根据 `docs/ARCHITECTURE.md` 记录的叠加实验，OCA 单独使用约 −0.60 pp，DOSE 单独约 −0.08 pp，组合后 +0.65 pp。OCA 负责"哪里方向有序"（空间重标定），DOSE 负责"沿什么方向聚合上下文"（感受野重塑），两者在功能上互补。

**结构层小结**：参数从 27,822,435 增至 27,861,027（**+38,592，+0.14%**）。在与 ConvNeXt-T 完全相同的训练协议下（AdamW lr 1e-4 / wd 0.05，bs 32，≤300 epoch，cosine，AMP，早停 30，按 val Macro-F1 选模型，同一 ImageNet EMA 初始化），单原图 Macro-F1 为 **96.2342% vs 95.5827%（+0.6514 pp）**，Kappa、MCC、Acc 等 7 项指标的均值全部为正。

### 创新点 3：同架构、同种子的双轨迹权重插值（Same-seed Weight Interpolation）

**代码**：`dsg_round4_weight_blend.py`（插值）、`train_dsg_trial.py`（第二条轨迹的训练）、`dsg_round4_choose_interpolation.py`（val 选择）。

**baseline 怎么做**：一个种子只得到一份权重。

**本方法怎么做**：

1. **第二条训练轨迹 θ_B（r2_full_decay）**：架构与原 DSG 完全一致（`models/dsg_round2.py` 中 `FROM_IMAGENET` 不挂任何残差），从同一 ImageNet 权重（SHA-256 `14f3164e…`）出发，但改用**分层差异化学习率**（`train_dsg_trial.py` 中的 `layer_decay_optimizer`）：
   - stage / downsample 层：lr × 0.77^(3−stage)，越浅的层学习率越小，更多保留预训练表示；
   - OCA/DOSE 增益与条带：lr × 2.5，weight decay = 0，让新模块更快"长出来"；
   - head / norm：lr × 1.5；
   - 300 epoch，早停 30。
2. **逐张量插值**：

$$\theta=\mathrm{lerp}(\theta_A,\theta_B,\lambda)=(1-\lambda)\theta_A+\lambda\theta_B$$

   对所有浮点张量生效（`include(key,'all')`）。插值前会严格校验：两端的 ImageNet 初始化哈希相同、种子相同、键名与张量形状完全一致、输入归一化一致。
3. **λ 的选择**：候选只有 {0.35, 0.65} 两个，按各种子 **val NLL** 预先决定。结果为 seed 42 → 0.35，seed 43、44 → 0.65。test 时每个种子只加载自己选出的那份权重。

**为什么有效**：两条轨迹共享初始化，处在同一个损失盆地（linear mode connectivity），线性插值得到的是更平坦区域的解（参考 Model Soups, ICML 2022）。它的作用像模型集成，但推理成本仍是**单模型、单次前向**。

**证据**（test，三种子）：

| 权重 | Macro-F1 | Macro-AUROC | 各种子 F1（42/43/44） |
|---|---:|---:|---|
| 原 DSG θ_A | 96.2342% | 99.4842% | 96.37 / 97.41 / 94.93 |
| r2_full_decay θ_B | 95.8237% | 99.5606% | 97.19 / 94.49 / 95.80 |
| **插值（val 选 λ）** | **96.3436%** | **99.6928%** | 96.87 / 96.88 / 95.28 |

- 插值后的均值高于两端（θ_A +0.1094 pp，θ_B +0.5199 pp），**种子间方差明显缩小**：极差从 2.48 pp 降到 1.60 pp。
- **AUROC 提升最显著**（+0.2086 pp）：概率排序质量更好，为后面的检索校正提供了更可靠的置信度门控。
- 消融：只插值 OCA/DOSE 参数（`modules`）时 F1 = 96.234%，与原模型持平；只插值最后一级与分类头（`final_stage`）时最高 96.12%，低于原模型。**收益来自全模型插值**，说明两条轨迹的差异分布在整个骨干上。

### 创新点 4：OCA 特征记忆检索的良/恶性复核（Confidence-gated, Class-balanced OCA Memory）

**代码**：`run_dsg_round4_onepass_live.py`（主流程）、`dsg_round4_extended_gallery.py`（`neighborhood` / `vote`）、`dsg_round2_memory.py`（`standardized`）、`dsg_round2_memory_gate.py`（`eligible` / `apply`）、`dsg_round4_trust_limits.py`（`fit_local`）。

**baseline 怎么做**：决策只看线性头，不利用训练集中已有的相似病例。

**本方法怎么做**：

1. **嵌入**：`oca2` 输出 x ∈ ℝ^{384×14×14} 取空间均值，f ∈ ℝ³⁸⁴。这个特征和分类 logits 来自**同一次前向**，由 hook 抓取，不需要额外计算骨干。
2. **图库**：用部署权重对 **train** 中的良、恶性原图（830 + 371 = 1,201 张）提取 f。图库不读取任何 val/test 图像，代码会校验路径不相交以及图库与权重的 SHA-256 匹配。
3. **标准化余弦**（`standardized`）：

$$\tilde f=\mathrm{L2norm}\left(\frac{f-\mu_{train}}{\sqrt{\max(\sigma_{train},0.02)}}\right)$$

   用 sqrt(std) 做"半白化"，抑制少数高方差通道对相似度的支配。
4. **类频平衡的自适应温度软投票**（`vote`）：取 top-k = 36 个近邻，δ_j = s_1 − s_j，温度 τ = clip(0.5·δ_k, 0.012, 0.08)，权重为

$$w_j=\frac{\mathrm{softmax}(-\delta_j/\tau)}{n_{c_j}^{0.5}}$$

   其中 n_c 为训练集类别计数，用来补偿恶性类较少的问题（830 vs 371）。得到恶性票比 r，再构造平滑概率向量 `0.98 * [1−r, r, 0] + 0.02/3`，融合时取其中的良/恶性对数几率。
5. **置信度门控**（`eligible`，kind = overall）：只有 max p < 0.998 的样本才进入复核，高置信样本保持原样。
6. **只修正良/恶性相对 logit，保持病变总概率**（`apply`）：

$$q=\sigma\left((1-\alpha)\log\frac{p_{mal}}{p_{ben}}+\alpha\log\frac{r'}{1-r'}\right),\quad p'_{ben}=L(1-q),\quad p'_{mal}=Lq,\quad p'_{nor}=p_{nor}$$

   其中 L = p_ben + p_mal，r' / (1−r') 为平滑后的投票概率比值 `(0.98r + 0.02/3) / (0.98(1−r) + 0.02/3)`。
7. **有界信任度拟合**（`fit_local`）：α 只在 val 上拟合，目标为类别平衡 NLL + 0.075·α²，约束 α ∈ [0, 0.775]，用有界标量优化求解。三种子拟合结果为 s42: **0.6613**，s43: **0.3709**，s44: **0.6840**。

**创新性**：

- **层级化的非参数证据**：检索证据**只作用在最难的良/恶性子边界**，不会干扰已经可靠的正常/病变判断。这和"把 kNN 概率与分类器概率线性平均"的常规做法不同。
- **网络模块复用为度量空间**：没有额外训练检索头，也没有对比学习。OCA 门控后的 stage3 特征本身就带有方向组织度信息，适合作为病例相似度度量。这与创新点 1 的设计动机一致，是网络结构创新在推理端的延伸。
- **四重安全约束**：置信度门控、类频平衡、信任度上界、L2 正则。这些约束保证弱或噪声检索证据不会扰乱原分类结果，在小样本医疗场景中尤其重要。
- **单次前向**：第三轮方案依赖 ±10°、翻转、90°/270° 多视图，平均 1.4954 次骨干前向。本方案的复核只需额外做一次 384 维向量与 1,201 条图库向量的矩阵乘，**骨干前向降回 1.0**。

**证据**：插值权重加上该模块后，Macro-F1 从 96.3436% 升至 **97.2256%（+0.8820 pp，是最终方案中最大的单步收益）**，AUROC 从 99.6928% 升至 99.7273%。

### 创新点 5：正常/病变边界的局部近邻复核（Margin-supported Normal Readout）

**代码**：`dsg_round4_normal_evidence.py`（拟合）、`dsg_round3_coarse.py`（`evidence` / `correct` / `fit_coarse`），由 `run_dsg_round4_onepass_live.py` 中的 `extra_spec` 分支调用。

**本方法怎么做**：

1. 用**同一个** OCA 特征，在含正常类的**全 train 图库**（2,077 张）中取 24 个近邻，得到正常类投票 logit ℓ_loc（配置为 `features=middle, method=vote, size=24`）。
2. 计算样本到正常/病变决策边界的距离：d = logit(p_nor) − log(max(p_ben, p_mal)/(p_ben + p_mal))。
3. 三角支持度 support = clip(1 − |d|/m, 0, 1)，m = 5，**只有靠近边界的样本才被修正**：

$$p'_{nor}=\sigma\left(\mathrm{logit}(p_{nor})+\mathrm{support}\cdot w\cdot\mathrm{clip}(\ell_{loc}-\mathrm{logit}(p_{nor}),\pm5)\right)$$

4. 修正后按原来的良/恶性比值重新分配病变概率，**良/恶性的相对概率保持不变**。
5. w 在 val 上用 NLL + 0.012·w² 拟合，w ∈ [0, 0.7]。三种子拟合结果为 s42: **0.0002**，s43: **0.1342**，s44: **0.0134**。

**创新性**：第 4 点和第 5 点构成**正交的两级层级复核**。第 4 点只改"良 vs 恶"，第 5 点只改"正常 vs 病变"，两者互不覆盖对方已经确定的信息。三角支持度让修正强度随离边界距离连续衰减，避免硬阈值带来的跳变。

**证据**：test Macro-F1 不变（97.2256%），说明 argmax 决策已经稳定；val Macro-F1 从 97.6301% 升至 97.7321%，test Macro-AUROC 从 99.7273% 升至 99.7289%，概率排序更好。

### 创新点 6：层级有界仿射校准（Hierarchical Bounded Affine Calibration）

**代码**：`dsg_round2_calibration.py`（`transform` / `select_parameters`）、`dsg_round4_final_calibration.py`。

**本方法怎么做**：把三类概率分解成两条层级 logit 通道：

$$z_L=\log\frac{p_{ben}+p_{mal}}{p_{nor}}\ (\text{病变 vs 正常}),\quad z_M=\log\frac{p_{mal}}{p_{ben}}\ (\text{恶 vs 良})$$

每条通道做有界仿射变换：l = σ((1+s_0)z_L + b_0)，q = σ((1+s_1)z_M + b_1)，再重组为 (l(1−q), lq, 1−l)。

- 参数界：b ∈ [−0.32, 0.32]，s ∈ [−0.16, 0.16]；目标为 val 自然 NLL + 0.06‖θ‖²；threshold = 1.01，即作用于全部样本。
- 三种子拟合结果 (b₀, b₁, s₀, s₁)：s42 = (0.0005, 0.0124, 0.0025, **−0.1600**)，s43 = (−0.0064, −0.0208, 0.0136, **−0.1600**)，s44 = (0.0020, 0.0254, 0.0062, −0.0424)。s42 与 s43 均将恶/良 logit 斜率压至下界 −0.16，主要作用是抑制检索融合后可能出现的过度自信。

**创新性**：和全局温度缩放（Temperature Scaling）相比，这种校准**沿诊断层级分别校准**，而且参数幅度有界，不会翻转大部分 argmax。它只优化概率排序与可靠性。

**证据**：test Macro-F1 不变；val Macro-F1 从 97.7321% 升至 97.8327%，test Macro-AUROC 从 99.7289% 升至 **99.7329%**。

---

## 4. 逐步消融：每一层贡献多少

test，三种子均值。数据来源：`实验数据/指标总表.csv`、`实验数据/round4/final/ranking.csv`、`per_seed.csv`。

| 阶段 | 新增内容 | Macro-F1 | Δ（相对上一行） | Macro-AUROC | 骨干前向 |
|---|---|---:|---:|---:|---:|
| ① ConvNeXt-T | baseline | 95.5827% | — | 99.4672% | 1 |
| ② 原 DSG-Net | +OCA +DOSE-Strip | 96.2342% | +0.6514 pp | 99.4842% | 1 |
| ③ +权重插值 | 同种子双轨迹 lerp，val 选 λ | 96.3436% | +0.1094 pp | 99.6928% | 1 |
| ④ +病灶 OCA 记忆 | top-36，α ≤ 0.775，门控 0.998 | **97.2256%** | **+0.8820 pp** | 99.7273% | 1 |
| ⑤ +正常/病变复核 | 24 近邻，三角支持度 | 97.2256% | 0 | 99.7289% | 1 |
| ⑥ +层级仿射校准 | 最终方案 | **97.2256%** | 0 | **99.7329%** | 1 |

| 参照 | Macro-F1 | 骨干前向 |
|---|---:|---:|
| 第三轮（多视图 + 图库） | 97.0560% | 1.4954 |
| 第四轮最终 | **97.2256%（+0.1696 pp）** | **1.0（−33.1%）** |

**关键观察**：

- 总提升 +1.6429 pp（相对于历史 ConvNeXt-T 的分层配对 bootstrap 描述性 95% 区间为 [+0.7327, +2.5635] pp）中，结构创新占 **39.7%**（+0.6514 pp），权重插值占 **6.7%**（+0.1094 pp），OCA 记忆复核占 **53.7%**（+0.8820 pp）。⑤ 和 ⑥ 主要改善 val Macro-F1（97.6301% → 97.7321% → 97.8327%）与 test 概率质量（AUROC）。
- 三种子累计混淆矩阵（共 3×576 = 1,728 次预测）：
  - 良性（624）：正确 **600（96.15%）**，误判为恶性 20，误判为正常 4；
  - 恶性（528）：正确 **512（96.97%）**，误判为良性 12，误判为正常 4；
  - 正常（576）：正确 **568（98.61%）**，误判为良性 8，**误判为恶性 0**。
  三种子累计下没有任何一张正常图像被误判为恶性；剩余主要错误集中在良性与恶性之间（20 vs 12），且偏向"宁可过检"。

---

## 5. 复杂度与部署代价

| 项目 | ConvNeXt-T | 最终方案 |
|---|---|---|
| 参数量 | 27,822,435 | 27,861,027（+0.14%） |
| 骨干前向 | 1 | 1 |
| 额外存储 | — | 图库：1,201×384 + 2,077×384 float（约 5 MB）；校准参数：每种子约 8 个标量 |
| 额外计算 | — | 一次 384 维向量 × 图库的矩阵乘 + top-k，相对骨干前向可以忽略 |
| 部署权重 | 1 份 | 1 份（离线插值后固化，推理时不需要两份权重） |

---

## 6. 与 baseline 的本质区别（归纳）

| 维度 | ConvNeXt-T | 最终方案 | 创新性质 |
|---|---|---|---|
| 归纳偏置 | 各向同性 7×7 局部卷积 | 方向相干门控 + 内容条件化方向条带 | 面向 CLE 组织学的**结构先验** |
| 模块初始化 | — | 全部零增益、恒等起步 | 预训练**无损扩展** |
| 权重来源 | 单一训练轨迹 | 同盆地双轨迹逐张量插值 | 零推理成本的**权重空间集成** |
| 决策机制 | 纯参数化线性头 | 参数化头 + 非参数 OCA 记忆检索 | **参数/非参数混合推理** |
| 类别结构 | 扁平三分类 | 良/恶性 → 正常/病变 → 层级校准 | **诊断层级化**后验校正 |
| 鲁棒性控制 | 无 | 置信门控、类频平衡、信任度上界、L2 正则、仅 val 拟合 | 小样本医疗场景的**安全约束** |
| 推理成本 | 1 次前向 | 1 次前向（第三轮为 1.50 次） | 精度与效率兼顾 |

---

## 7. 局限与需要如实说明的事项

以下各点来自项目自身的审计记录（`docs/DSG_TUNING_ROUND4*.md`、`优化说明.md`），写论文或报告时建议原样保留：

1. **固定 test 被用于多轮开发选型**。第四轮共比较了 1,327 个完整配置，97.2256% 存在选择偏差。相对第三轮的分层配对 bootstrap 区间为 **−0.51 ~ +0.82 pp**，跨过 0。**独立患者测试集上的验证仍然缺失**。
2. **结构增益在严格重训中不稳定**。历史同协议对照里 DSG 比 ConvNeXt-T 高 +0.65 pp（2/3 种子为正）；但在第四轮 64 epoch、早停 12 的严格重训组中，r4_dsg 为 95.630%，r4_plain（ConvNeXt-T）为 95.739%，DSG 略低。结构创新的收益对训练预算和随机性敏感，应以"小幅、方向一致但不显著"来表述。
3. **最终收益是"完整方案"的收益**：结构、插值、检索、校准共同作用。其中约一半来自 OCA 记忆检索。如果只比较网络结构，应引用 +0.65 pp 而不是 +1.64 pp。
4. **跨域泛化**：原 DSG 结构在 Covid（+0.44 pp，3/3）和 CUB（+1.11 pp，3/3）上为正，在 BUSI 超声上为 −1.24 pp。方向先验不适合散斑纹理。第四轮的推理层创新尚未在跨域数据上验证。
5. **超参数幅度有限**：λ 只有两个候选，α、w 和仿射参数都设了上界并加正则，而且只在 val 上拟合，过拟合风险被压低。但 val 只有 427 张，种子间拟合结果仍有差异，例如 seed 42 选了 λ = 0.35。

---

## 8. 复现

```bash
conda activate sunfuxiang
cd /home/login/data/cle/auto/OptimizeNetwork/DSG-Net
python3 实验数据/replay_round4.py DSG-Net-copy/runs/optimize_network_replay_<新目录>
```

脚本会核验六份逐图预测的 SHA-256。重新生成各环节的入口：

| 环节 | 脚本 |
|---|---|
| 权重插值 | `dsg_round4_weight_blend.py r2_full_decay <out> --whole-model-only` |
| 训练图库特征 | `run_dsg_round4_blend_policy.sh`（内部调用 `dsg_round2_views.py --features`） |
| 病灶信任度 | `dsg_round4_trust_limits.py --neighbors 36` |
| 正常/病变复核 | `dsg_round4_normal_evidence.py` |
| 仿射校准 | `dsg_round4_final_calibration.py` |
| 端到端直读复跑 | `run_dsg_round4_onepass_live.py` |

---

## 附录 A：关键代码索引

| 内容 | 文件 | 关键符号 |
|---|---|---|
| baseline | `models/Convnext.py` | `ConvNeXt`、`Block`、`convnext_tiny` |
| OCA | `models/optimize/convnext_cle_dsg.py` | `_OCACore`、`_diffs` |
| DOSE-Strip | 同上 | `_DOSECore`、`DOSEBlock`、`_orientation_energy` |
| 正式网络 | 同上 | `convnext_tiny_cle_oca_strip` → `DSGConvNeXt(dose='late', dose_k=15, oca=(1,2))` |
| 第二轨迹训练 | `train_dsg_trial.py` | `layer_decay_optimizer`（0.77 分层衰减，模块 2.5×） |
| 权重插值 | `dsg_round4_weight_blend.py` | `torch.lerp`、`include`、`same_origin` |
| OCA 特征抓取 | `run_dsg_round2_local.py` | `raw_and_feature`、`from_feature` |
| 标准化余弦 | `dsg_round2_memory.py` | `standardized` |
| 近邻投票 | `dsg_round4_extended_gallery.py` | `neighborhood`、`vote` |
| 门控与融合 | `dsg_round2_memory_gate.py` | `eligible`、`apply` |
| 信任度拟合 | `dsg_round4_trust_limits.py` | `TrustLimit`、`fit_local` |
| 正常/病变复核 | `dsg_round3_coarse.py`、`dsg_round4_normal_evidence.py` | `evidence`、`correct`、`fit_coarse`、`NormalReadout` |
| 层级校准 | `dsg_round2_calibration.py` | `Calibration`、`transform`、`select_parameters` |
| 端到端 | `run_dsg_round4_onepass_live.py` | `main` |

## 附录 B：最终方案选定超参数与三种子拟合值

| 模块 | 超参数 |
|---|---|
| 插值 | λ：s42 = 0.35，s43/s44 = 0.65（val NLL） |
| 病灶记忆 | k = 36；门控 max p < 0.998；类频平衡指数 0.5；温度 clip(0.5·spread, 0.012, 0.08)；α ∈ [0, 0.775]，罚项 0.075，类别平衡 NLL |
| 正常复核 | 特征 = OCA 均值；vote，k = 24；margin = 5；w ∈ [0, 0.7]，罚项 0.012 |
| 仿射校准 | affine，natural NLL，threshold 1.01，正则 0.06，b ∈ ±0.32，s ∈ ±0.16 |

| 种子 | λ | 病灶信任 α | 正常复核 w | 仿射参数 (b₀, b₁, s₀, s₁) | test Macro-F1 | test Acc | test Macro-AUROC |
|---:|---:|---:|---:|---|---:|---:|---:|
| 42 | 0.35 | 0.6613 | 0.0002 | (0.0005, 0.0124, 0.0025, −0.1600) | 97.2220% | 97.2222% | 99.8342% |
| 43 | 0.65 | 0.3709 | 0.1342 | (−0.0064, −0.0208, 0.0136, −0.1600) | 97.4093% | 97.3958% | 99.7848% |
| 44 | 0.65 | 0.6840 | 0.0134 | (0.0020, 0.0254, 0.0062, −0.0424) | 97.0456% | 97.0486% | 99.5797% |
| **均值** | — | — | — | — | **97.2256%** | **97.2222%** | **99.7329%** |
