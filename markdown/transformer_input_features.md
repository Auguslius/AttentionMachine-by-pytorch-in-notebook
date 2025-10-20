# Transformer 输入特征与维度说明（B/L/D）

本说明文档整理了 Transformer 中常见张量形状的含义，以及在 NLP、图像（ViT）和语音三类场景下“行/列”的具体解释，同时给出 D=4 的标准化（LayerNorm）小例子与 Attention/FFN 的“比较维度”差异，并附上可运行的形状/相似度示例代码。

## 1. 三个维度含义

- B（batch_size）：第几个样本（批），不是特征维。
- L（seq_len / time steps）：序列中的第几个位置（token、patch、语音帧），不是特征维。
- D（d_model / hidden size）：特征维（通道），是“每个位置的向量长度”。

把 `X` 看作二维（把前两维合并成 `N=B×L`）后：

- 行（row，0..N-1）：指“某个样本的某个位置”。
- 列（col，0..D-1）：该位置在第 j 个特征通道上的值（网络学习得到的分布式特征）。

> 注：这些特征维通常不可直接按“某一维=某一具体语义”来解释，它们是分布式表征。

## 2. 三大场景的行/列含义

### 2.1 NLP（文本）

- Token IDs: 形状 `(B, L)`（词/子词索引）。
- Embedding 查表：`(B, L, D)`；加位置编码后仍为 `(B, L, D)`。
- 行：第 `b` 个句子的第 `l` 个 token。
- 列：该 token 在第 `j` 个特征通道上的值（由 embedding 与后续网络变换学习得到）。

### 2.2 图像（Vision Transformer, ViT）

- 输入图像 `H×W×3`，切成 `p×p` patch：`L=(H/p)×(W/p)`。
- 每个 patch 展平并投影到 `D`：得到 `(B, L, D)`；加位置编码后仍 `(B, L, D)`。
- 行：第 `b` 张图片的第 `l` 个 patch（或特殊 [CLS] 标记）。
- 列：该 patch 在第 `j` 个特征通道上的值。

### 2.3 语音（ASR/SSL）

- 波形 → 频谱特征：`(B, T, F)`。
- 线性映射到 `D` 并作为序列：`(B, T, D)`（此时 `T`=序列长度 `L`）。
- 行：第 `b` 段语音的第 `t` 帧。
- 列：该帧在第 `j` 个特征通道上的值。

## 3. D=4 的 LayerNorm 小例子

- 单个位置向量：`x = [1, 2, 3, 4]`
- 均值：`μ = 2.5`
- 方差：`σ² = 1.25`，`σ ≈ 1.1180`
- 标准化：`x̂ ≈ [−1.3416, −0.4472, 0.4472, 1.3416]`
- 仿射：`y = γ ⊙ x̂ + β`（`γ, β ∈ R^4`），输出形状仍为 4。
- 更高维输入如 `X.shape=(B, L, 4)`：对每个 `(b,l)` 的 4 维向量独立做上述归一化，输出仍为 `(B, L, 4)`。

## 4. 注意力 vs FFN 的“比较维度”

- 自注意力（Self-Attention）：
  - 在特征维 `D` 上做 `Q·K^T` 点积，得到序列维上的相似度/权重 `(B, H, L, L)`，用于“位置与位置”的比较与信息汇聚。
- 前馈网络（FFN，Position-wise）：
  - 逐位置沿特征维 `D` 做线性+非线性+线性变换（通道混合、升降维），不在序列维上交互。

## 5. 可运行的小示例（形状与相似度）

以下片段可粘贴到你的 notebook 中的 Python 单元运行：

```python
import torch, math
B, L, D = 2, 3, 4
X = torch.randn(B, L, D)
print('X shape:', X.shape)  # (2, 3, 4)

# LayerNorm（按最后一维归一化）
ln = torch.nn.LayerNorm(D)
Y = ln(X)
print('LayerNorm ->', Y.shape)  # (2, 3, 4)

# token 间余弦相似度（每个样本一张 L×L 矩阵）
Xn = X / (X.norm(dim=-1, keepdim=True) + 1e-9)
sim_tok = torch.matmul(Xn, Xn.transpose(-1, -2))
print('token similarity shape:', sim_tok.shape)  # (2, 3, 3)

# 特征间相关性（跨 batch+序列统计，得到 D×D）
Xf = X.reshape(-1, D)
Xf = (Xf - Xf.mean(dim=0)) / (Xf.std(dim=0) + 1e-9)
corr_feat = torch.matmul(Xf.T, Xf) / Xf.shape[0]
print('feature correlation shape:', corr_feat.shape)  # (4, 4)
```

---
如需把本说明补充到 notebook（Markdown 单元）或再加一段可视化 attention 的示例，请告诉我你想放在哪个位置。
