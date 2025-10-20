# Attention Machine 
#### 根据《动手学深度学习-PyTorch》的复现和attention is all you need等技术进行汇总，并把代码在jupyternotebook中实现

一个关于注意力机制的学习与实验仓库，涵盖从核回归到多头注意力、位置编码，再到完整的 Transformer 编解码器实现与训练示例。

- 环境：PyTorch + d2l (Dive into Deep Learning)
- 建议：按编号顺序浏览 Notebook；每个 Notebook 顶部有简要说明与关键形状提示。
**图片来自attention is all you need**
![总览图（Transformer 结构示意）](pics/10_transformer_structure.jpg)
_总览：本仓库的多数 Notebook 围绕该结构逐步构建与讲解_
**图片来源于对《动手学深度学习-PyTorch》的复现**
![图片汇总](pics/total.jpg)
_总览：本仓库的多数 Notebook 围绕该结构逐步构建与讲解_

## 📓 Notebooks 导航（共 10 个）

1. [`1_attention_show_heatmaps_demo.ipynb`](1_attention_show_heatmaps_demo.ipynb)
   - 以热力图演示注意力权重的可视化与基本解读，帮助直观理解“关注哪里”。
2. [`3_Nadaraya-Watson-kernel-regression.ipynb`](3_Nadaraya-Watson-kernel-regression.ipynb)
   - Nadaraya–Watson 核回归，从加权平均视角理解注意力（Query 对 Key/Value 的加权）。
3. [`4_parametric-attention-pooling.ipynb`](4_parametric-attention-pooling.ipynb)
   - 参数化注意力池化：将注意力视为可学习的加权聚合，连接传统池化与注意力机制。
4. [`5_NWKernelRegression_new.ipynb`](5_NWKernelRegression_new.ipynb)
   - 核回归的补充实现/实验版本，用于对比不同设置与稳定性改进。
5. [`6_attention scoring function.ipynb`](6_attention%20scoring%20function.ipynb)
   - 常见打分函数（点积、可加性/Bahdanau、缩放点积）对比与数值示例。
6. [`7_Bahdanau_attention.ipynb`](7_Bahdanau_attention.ipynb)
   - Bahdanau（Additive）注意力的编码器-解码器实例，包含训练与可视化接口。
7. [`8_MultiHeadAttention.ipynb`](8_MultiHeadAttention.ipynb)
   - 多头注意力实现与形状跟踪：Q/K/V 线性投影、多头拆分与拼回、mask 处理。
8. [`9_positional_encoding.ipynb`](9_positional_encoding.ipynb)
   - 位置编码（正余弦）原理与可视化，解释频率/维度分配与与 d_model 的关系。
9. [`Transformer.ipynb`](Transformer.ipynb)
   - 组合式 Transformer：PositionWiseFFN、AddNorm、EncoderBlock、DecoderBlock、
     TransformerEncoder/Decoder 与训练脚本（与 d2l.train_seq2seq 对齐）。
10. 训练与实验记录（内嵌在 `Transformer.ipynb` 末尾）
    - 包含超参数、数据加载、训练启动；并提供调试单元检查返回值结构。

提示：编号按主题发展次序组织，如果你是入门者，建议 1 → 9 的顺序依次阅读。

## 📄 Markdown 文档（4 篇）

1. [`markdown/256维向量表示详解.md`](markdown/256%E7%BB%B4%E5%90%91%E9%87%8F%E8%A1%A8%E7%A4%BA%E8%AF%A6%E8%A7%A3.md)
   - 解释“256 维向量表示”的直觉与用途：为何选定维度、与容量/表达力/参数量的关系。
2. [`markdown/嵌入操作与维度转置详解.md`](markdown/%E5%B5%8C%E5%85%A5%E6%93%8D%E4%BD%9C%E4%B8%8E%E7%BB%B4%E5%BA%A6%E8%BD%AC%E7%BD%AE%E8%AF%A6%E8%A7%A3.md)
   - 讲解 Embedding 的张量形状、词表 → 向量映射、常见 (B,L,D) 到 (L,B,D)/(B,D,L) 转置场景。
3. [`markdown/num_hiddens_explained.md`](markdown/num_hiddens_explained.md)
   - 何为 num_hiddens（d_model）：与卷积里的“隐藏通道数”异同，如何影响多头拆分与 FFN 设置。
4. [`markdown/transformer_input_features.md`](markdown/transformer_input_features.md)
   - B/L/D 三个维度的含义；NLP、语音、视觉中的 token/patch/frame 输入特征的具体维度解读。

## 🚀 快速开始

- 打开 `Transformer.ipynb`，依次运行定义模块的单元（Encoder/Decoder 等）后，运行训练单元。
- 如果遇到 d2l 版本差异导致的 API 不匹配，本仓库已提供适配器 `EncoderDecoderFixed`（Notebook 内定义）。

## 🧭 目录结构（节选）

- `pics/`：图示资源（例如 Transformer 结构示意图）。
- `markdown/`：说明文档（见上）。
- 若需扩展/补充，欢迎在相应 Notebook 或 Markdown 末尾添加注释与参考链接。

---

欢迎 issue/PR 贡献：补充更多注意力变体（如 ALiBi、RoPE、Performer 等）与训练脚本！
