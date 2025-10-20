# num_hiddens（隐藏维度）详解：Transformer/注意力 与 卷积隐藏层的区别

本文件用于解释 `num_hiddens`（也常称为 `d_model` 或“隐藏维度”）在多头注意力/Transformer 中的含义、如何与卷积网络中的“隐藏层”概念区分、以及实用的调试与选择建议。

## 1. 什么是 num_hiddens
- `num_hiddens` 表示模型中每个位置（sequence token）向量的维度长度，即每个位置能表示的特征维数。常见别名：`d_model`、hidden size。
- 它是一个超参数，由模型设计者决定；也可以选择与输入 embedding 的维度一致（若 embedding 已固定）。

## 2. self.W_q = nn.Linear(query_size, num_hiddens) 做了什么
- 数学形式：对单个向量 x ∈ R^{query_size}，线性变换为 y = W x + b，其中 W ∈ R^{num_hiddens×query_size}，b ∈ R^{num_hiddens}。
- 批量/序列输入：若 queries 的形状为 (batch_size, seq_len, query_size)，调用 `self.W_q(queries)` 后得到的形状为 (batch_size, seq_len, num_hiddens)。
- 参数量：权重参数为 query_size * num_hiddens；若包含偏置，偏置为 num_hiddens 个参数。

## 3. 在多头注意力中的后续处理
- 将 (batch_size, seq_len, num_hiddens) 拆成多个头：head_dim = num_hiddens / num_heads（必须整除）。
- 常见变换流程：
  1. reshape -> (batch_size, seq_len, num_heads, head_dim)
  2. permute -> (batch_size, num_heads, seq_len, head_dim)
  3. reshape -> (batch_size * num_heads, seq_len, head_dim)（并行计算每个头）
- 每个头计算注意力后再拼回，最后是 (batch_size, seq_len, num_hiddens)，再由 `self.W_o` 投影或映射到目标维度。

## 4. num_hiddens 与卷积网络里的“隐藏层”的区别与联系
- 区别：
  - 卷积网络里的“隐藏层”通常指一整层（例如 `Conv2d`）及其输出特征图；而 `num_hiddens` 指“每个位置的特征维度”（一个数值，不是层的编号）。
  - 卷积强调局部感受野和权重共享；注意力强调全局交互与可学习的相似度计算。两者的计算性质不同。
- 联系：
  - Conv2d 的输出通道数 `C` 可看成每个空间位置的特征向量维度，语义上类似于 Transformer 的 `d_model`。如果需要把 Conv 输出接到 Transformer，可把 `C` 设为等于 `num_hiddens`，或使用 1x1 conv / linear 做投影。

## 5. 如何在代码/运行时确认 num_hiddens
- 查看模型构造处传入的超参数（例如 `num_hiddens = 100`）。
- 打印线性层权重形状：
  ```python
  print(attention.W_q.weight.shape)  # (out_features, in_features) -> out_features == num_hiddens
  ```
- 打印中间张量：
  ```python
  print(self.W_q(queries).shape)  # (batch, seq_len, num_hiddens)
  ```
- 检查多头拆分后形状是否正确：
  ```python
  assert num_hiddens % num_heads == 0
  after = transpose_qkv(self.W_q(queries), num_heads)
  print(after.shape)  # (batch*num_heads, seq_len, head_dim)
  ```

## 6. 选择 num_hiddens 的建议
- 常见取值：64, 128, 256, 512, 768 等，根据模型规模与算力决定。
- 必须保证：`num_hiddens % num_heads == 0`。
- 若使用预训练 embedding（比如 word embedding），可以把 `num_hiddens` 设为 embedding_dim，这样减少一次投影。
- num_hiddens 越大，表示能力通常越强，但参数和计算成本也更高，且可能更容易过拟合。

## 7. 调试常见问题
- 报错 reshape/permute：通常由 `num_hiddens` 不能被 `num_heads` 整除导致。
- 维度不匹配：检查 `self.W_o` 的输入维度是否等于拼接后的 `num_hiddens`。
- 可视化形状：在 forward 中临时 print（或用断言）是最快的调试方法。

## 8. 快速参考代码片段（用于在 notebook 中验证）
```python
# 假设 attention 是你的 MultiHeadAttention 实例
print('W_q weight shape:', attention.W_q.weight.shape)
print('W_o weight shape:', attention.W_o.weight.shape)
queries = torch.randn(2, 4, num_hiddens)
q_proj = attention.W_q(queries)
print('q_proj shape:', q_proj.shape)
q_trans = transpose_qkv(q_proj, attention.num_heads)
print('after transpose_qkv:', q_trans.shape)
```

---

如需我把上述校验代码以 notebook cell（JSON）形式插入 `8_MultiHeadAttention.ipynb`，或把更详细的 demo cell 插入并运行以验证形状，请告知我插入的位置（我默认放在文件末尾）。
