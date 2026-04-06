# Visual Latent Reasoning 设计思路

## 1. 问题出发点：为什么MLLM空间理解差？

MLLM（如Qwen、LLaVA）的空间推理能力薄弱，根本原因在于训练信号。它们是用图文对训练的，图像被ViT压成一维token序列输入——**这个过程天然丢失了空间结构**。模型学到的是"看起来像什么"，而不是"在哪里、相对关系如何"。

视频生成模型（如LTX-2.3）则不同。它们要在时间轴上保持物体运动的一致性，这就**强迫**模型内部建立完整的隐式3D理解——不然生成的视频里物体会穿墙、透视错误。这种能力就藏在DiT的中间层特征里。

---

## 2. 核心洞察：为什么用DiT特征作为对齐目标？

3DThinker用VGGT（3D重建模型）作为对齐目标，有个根本局限：**VGGT给出的是静态3D重建**，它把图像显式地重建成点云/深度图，这是一种"被动感知"。

LTX-2.3的DiT特征是完全不同的东西——它是"生成式理解"。DiT在flow matching训练下，必须学会把一张噪声图像**想象成**它对应的空间场景，然后一步步去噪生成出来。**这个"想象"的过程才是我们想要的空间认知能力**。

具体来说，我们取DiT第24层（共48层）的中间特征：

```
浅层 (0-16):   局部纹理、颜色
中层 (16-32):  空间布局、物体关系  ← 我们要的
深层 (32-48):  生成方向、全局语义
```

另一个关键发现：**LTX-2.3和Qwen3.5-9B的hidden_size都是4096**，这是纯粹的架构巧合，但让特征对齐变得极为自然，不需要额外的维度变换投影层。

---

## 3. 核心创新：为什么要抛弃顺序latent token？

3DThinker / Coconut的latent token范式是这样工作的：

```
<latent_start> [l₁] → [l₂] → ... → [l₁₂] <latent_end>
```

每步把上一步的hidden state当作下一步的输入embedding，本质是**自回归地在连续空间里"想"**。这有几个深层问题：

**问题1：空间结构被展平成1D**。物体A在物体B左边这个二维关系，在1D序列里无法保持拓扑结构。

**问题2：单向信息流**。l₅只能看到l₁..₄，无法和l₆..₁₂交流，但空间理解是全局的——整个场景需要同时考虑。

**问题3：梯度路径太长**。对齐损失计算在序列末尾，梯度要反向传播过整条链，训练不稳定。

我们的SIB（Spatial Imagination Block）换了一种思路：**用并行的2D查询网格替代顺序的1D链**。

```python
# 64个可学习查询，排列成8×8的空间网格
spatial_queries = nn.Parameter(torch.randn(64, 4096))

# K轮迭代精炼（不是自回归，是反复迭代同一个集合）
for round in rounds:
    Q = self_attn(Q)           # 查询之间双向交流
    Q = cross_attn(Q, vis)     # 从视觉token汲取信息
    Q = ffn(Q)
```

这就像把"想象空间场景"这个任务变成了：**64个专家同时看场景的不同位置，互相交流，反复精炼**，而不是一个人顺序地讲述自己看到的。

| 特性 | 3DThinker（顺序latent） | 本方案（空间想象块） |
|------|------------------------|---------------------|
| 处理方式 | 顺序自回归 | 并行处理 |
| 信息流 | 单向 \(l_i \to l_{i+1}\) | 双向 self-attention |
| 空间结构 | 无（1D序列） | 保持（2D/3D网格） |
| 精炼机制 | 单次通过 | K轮迭代精炼 |
| 与视觉交互 | 无直接交互 | 每轮cross-attention |
| 梯度路径 | 长链 | 短路径 |
| Token初始化 | 来自前一token | 可学习查询 |

---

## 4. Flow-Guided Refinement：模仿扩散模型的思维方式

这是整个方案里最有意思的部分。

扩散模型去噪的过程：

```
t=1.0: 全是噪声 → 只能感知大致布局
t=0.7: 噪声减少 → 能看到物体轮廓和相对位置
t=0.3: 更清晰   → 精细的空间结构、遮挡关系
t=0.0: 完全干净 → 精确的3D理解
```

我们让SIB的每一轮精炼对应DiT在不同噪声水平下的特征：

```
Round 0 → 对齐 DiT features @ t=1.0 (粗糙全局布局)
Round 1 → 对齐 DiT features @ t=0.7 (物体关系)
Round 2 → 对齐 DiT features @ t=0.3 (精细结构)
Round 3 → 对齐 DiT features @ t=0.0 (精确理解)
```

对齐损失：

\[
\mathcal{L}_{\text{align}} = \sum_{k} \alpha_k \cdot \text{MSE}(Q_k^{\text{aligned}},\ \text{DiT}_{t_k})
\]

其中 \(\alpha_k\) 随训练进度调整，初期重视粗糙对齐，后期重视精确对齐。

**这不只是在学"空间场景长什么样"，而是在学"如何一步步构建空间理解的过程"**。这个学习信号比仅对齐最终状态要丰富得多，也与人类由粗到细的空间认知过程更加一致。

---

## 5. 与序列的集成：空间推理的"触发"

在推理时，模型生成 `<|spatial_think_start|>` 就相当于人说"让我想一下这个场景"——这会触发SIB并行处理，把64个精炼后的空间token注入到序列上下文中，然后继续文本生成：

```
<|im_start|>assistant
让我想象这个3D场景。
<|spatial_think_start|>
[sq₁][sq₂]...[sq₆₄]  ← SIB并行输出，注入序列
<|spatial_think_end|>
红色物体在蓝色物体的左上方。
```

这64个token相当于一个**空间工作记忆**，让后续的文本生成能够"看到"这个精炼的空间表示，从而给出更准确的空间推理答案。

---

## 6. 训练为什么要三个阶段？

| 阶段 | 问题 | 解法 |
|------|------|------|
| Stage 1 | SIB参数随机初始化，需要先学会"对准"DiT的空间表示 | 冻结MLLM，只训练SIB，纯对齐损失 |
| Stage 2 | SIB对准了DiT，但MLLM还不知道怎么用这64个token做推理 | LoRA解冻MLLM，联合训练，CE + 对齐双损失 |
| Stage 3 | SFT容易陷入局部最优，何时触发空间想象、推理链怎么组织还需优化 | GRPO让模型自己探索最优策略，奖励信号包含空间相似度 |

总损失结构：

\[
\mathcal{L}_{\text{Stage2}} = \alpha \cdot \mathcal{L}_{\text{CE}} + \beta \cdot \mathcal{L}_{\text{align}}
\]

\[
\mathcal{L}_{\text{Stage3}} = -\mathbb{E}\left[\hat{A} \cdot \log \pi_\theta\right] + \beta_{\text{KL}} \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})
\]

GRPO奖励由三部分加权组成：

\[
r = w_{\text{fmt}} \cdot r_{\text{format}} + w_{\text{resp}} \cdot r_{\text{response}} + w_{\text{sim}} \cdot r_{\text{spatial\_sim}}
\]

这个逻辑和人类学空间推理类似：先学会"看懂"3D场景（Stage 1），再学会"用语言描述"空间关系（Stage 2），最后通过大量练习"形成直觉"（Stage 3）。

---

## 7. 与3DThinker的对比总结

| 维度 | 3DThinker | 本方案（Visual Latent Reasoning） |
|------|-----------|----------------------------------|
| 3D知识源 | VGGT（1B，静态3D重建） | LTX-2.3 DiT（22B，动态时空理解） |
| Latent范式 | 一维顺序latent token | 空间想象块（并行2D查询） |
| 对齐目标 | VGGT aggregator output | DiT中间层空间特征 |
| 对齐方法 | MLP projector + MSE | 多轮cross-attention + 流引导对齐 |
| 空间推理方式 | 隐式（1D序列） | 显式（保持空间结构） |
| MLLM骨干 | Qwen2.5-VL-3B | Qwen3.5-9B（更强基座） |
| 可扩展性 | 仅支持单帧 | 可扩展到多视角/视频 |
