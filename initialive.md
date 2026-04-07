# Visual Latent Reasoning 设计思路

## 1. 问题出发点：为什么 MLLM 空间理解差？

MLLM（如 Qwen、LLaVA）的空间推理能力薄弱，根本原因在于训练信号。它们是用图文对训练的，图像被 ViT 压成一维 token 序列输入——**这个过程天然丢失了空间结构**。模型学到的是"看起来像什么"，而不是"在哪里、相对关系如何"。

视频生成模型（如 LTX-2.3）则不同。它们要在时间轴上保持物体运动的一致性，这就**强迫**模型内部建立完整的隐式 3D 理解——不然生成的视频里物体会穿墙、透视错误。这种能力就藏在 DiT 的中间层特征里。

---

## 2. 核心洞察：为什么用 DiT 特征作为对齐目标？

3DThinker 用 VGGT（3D 重建模型）作为对齐目标，有个根本局限：**VGGT 给出的是静态 3D 重建**——把图像显式地重建成点云/深度图，是一种"被动感知"。

LTX-2.3 的 DiT 特征是完全不同的东西——它是"生成式理解"。DiT 在 flow matching 训练下，必须学会把一张噪声图像**想象成**它对应的空间场景，然后一步步去噪生成出来。**这个"想象"的过程才是我们想要的空间认知能力**。

具体来说，我们取 DiT 第 24 层（共 48 层）的中间特征：

```
浅层 (0-16):   局部纹理、颜色
中层 (16-32):  空间布局、物体关系  ← 我们要的
深层 (32-48):  生成方向、全局语义
```

另一个关键发现：**LTX-2.3 和 Qwen3.5-9B 的 hidden_size 都是 4096**——纯粹的架构巧合，但让特征对齐变得极为自然，不需要额外的维度变换投影层。

---

## 3. 关键修正：为什么不能直接抽单帧 DiT 特征？

最初的方案是把单张图直接喂给 LTX，取 DiT 中间层。但这样做会**实质性退化**：

- LTX-2.3 的 DiT 作用在 5D 张量 `[B, C, T, H, W]` 上。其区别于图像 DiT 的关键，是时空注意力在训练中被"跨帧一致性"约束所塑造。
- 当 `T=1` 时，时间维注意力要么退化成 self-loop，要么被 padding 填充——**时空注意力只发挥了"空间"那一半**，最大卖点丢掉一大半。
- 单帧输入还把 LTX 推到罕见的 OOD 输入分布上，中间层语义结构不一定保持训练时的样子。

**结论**：必须让 LTX 真正进入"生成模式"，时间维度被实际激活，跨帧一致性约束被实际触发。

### 解决方案：Caption-Conditioned Generative Probing

让学生模型自己看图、写一句中性的 caption，再把 caption + 图输入 LTX-2.3，让它真去生成一段短视频。这个生成过程就是 `initialive.md` 第一版反复说的"想象空间场景"的字面实现。

```
Image
  ├── Qwen3.5-9B base captioner (greedy, neutral)
  │      → "A red cube and a blue sphere on a wooden table,
  │         with a window visible in the background."
  │
  ├── 随机选一种运镜模板
  │      orbit / dolly_in / pan_lr / tilt_du / zoom_out
  │      → "Camera slowly orbits 90° around the main subject. <caption>"
  │
  └── LTX-2.3 distilled I2V (8 步去噪, CFG=1)
        在去噪轨迹上 hook block 24:
          step 0  ≈ t=1.0  → feat_t1.0  [64, 4096]   全局布局/场景骨架
          step 4  ≈ t=0.5  → feat_t0.5  [64, 4096]   物体关系/相对位置
          step 7  ≈ t=0.0  → feat_t0.0  [64, 4096]   精细几何
        (T_lat 维度 mean-pool 掉)
```

几个关键决策：

- **captioner 用学生模型自己**——零额外依赖、闭环。代价是存在"盲点闭环"风险：caption 中没看到的物体，LTX 视频中也不会有，下游模型也学不会。
- **caption 保持中性**，不显式注入空间偏置。空间归纳偏置完全由**运镜模板**承担——orbit/dolly 等强制 LTX 多视角生成，自然暴露 3D 结构。
- **distilled 8 步**保证离线生成成本可控。
- **hook 而非解码到像素**：直接抓 DiT 中间特征，避免"解码→重新编码"的退化路径。

---

## 4. 核心创新：Spatial Imagination Block（SIB）

3DThinker / Coconut 的 latent token 范式：

```
<latent_start> [l₁] → [l₂] → ... → [l₁₂] <latent_end>
```

每步把上一步的 hidden state 当作下一步的输入——本质是**自回归地在连续空间里"想"**。这有几个深层问题：

1. **空间结构被展平成 1D**——"A 在 B 左边"这种二维拓扑无法保持。
2. **单向信息流**——l₅ 看不到 l₆..₁₂，但空间理解是全局的。
3. **梯度路径太长**——损失在序列末尾，反向传播不稳定。

SIB 换了一种思路：**用并行的 2D 查询网格替代顺序的 1D 链**。

```python
# 64 个可学习查询，排列成 8×8 的空间网格
spatial_queries = nn.Parameter(torch.randn(64, 4096))

# 3 轮迭代精炼，每轮对齐一个去噪时间步
for round in range(3):
    Q = self_attn(Q)           # 查询之间双向交流
    Q = cross_attn(Q, vis)     # 从视觉 token 汲取信息
    Q = ffn(Q)
```

64 个专家同时看场景的不同位置，互相交流，反复精炼，而不是一个人顺序地讲述自己看到的。

| 特性 | 3DThinker（顺序 latent） | 本方案（SIB） |
|------|------------------------|-------------|
| 处理方式 | 顺序自回归 | 并行处理 |
| 信息流 | 单向 \(l_i \to l_{i+1}\) | 双向 self-attention |
| 空间结构 | 无（1D 序列） | 保持（2D 网格） |
| 精炼机制 | 单次通过 | 3 轮迭代精炼 |
| 与视觉交互 | 无直接交互 | 每轮 cross-attention |
| 梯度路径 | 长链 | 短路径 |

---

## 5. Flow-Guided Refinement：让 SIB 模仿扩散模型的思维过程

SIB 的 3 轮精炼**不是随便迭代 3 次**——每一轮都对应 LTX 去噪轨迹上的一个时间步：

```
Round 0  ←align→  feat_t1.0   粗糙全局布局
Round 1  ←align→  feat_t0.5   物体关系
Round 2  ←align→  feat_t0.0   精确几何
```

对齐损失：

\[
\mathcal{L}_{\text{align}} = \sum_{k=0}^{2} \alpha_k \cdot \text{MSE}\!\left(Q_k^{\text{aligned}},\ \text{DiT}_{t_k}\right)
\]

`α_k` 随训练进度调整，初期重视粗糙对齐，后期重视精确对齐。

**这不只是在学"空间场景长什么样"，而是在学"如何一步步构建空间理解的过程"**。这个学习信号比仅对齐最终状态要丰富得多，也与人类由粗到细的空间认知过程一致。

由于 Stage 0 已经离线把三个时间步的 DiT 特征 cache 好，Stage 1/2 训练时只需读 npz；不需要在线跑 LTX。

---

## 6. 注入机制：抛弃序列内 pad，换成 Flamingo 式 cross-attn reader

最初版用 `<|spatial_think_pad|>` 占位 token + 在序列里替换 embedding 的方式注入 SIB 输出。问题是：

- **MSE 对齐不保证因果必要性**——SIB 学会复刻 DiT 数值后，MLLM 完全可以**忽略**这 64 个 inject token，CE loss 只靠原视觉 token 就能拟合，最终训出的 SIB 是装饰品。
- **序列内位置的拓扑信息被拍扁**——8×8 网格被压成 64 个连续 token，LLM 不知道每个 token 对应哪块区域。
- **inject 路径单一**——只有那一段位置上能读，answer token 没法回头查。

新方案：**Flamingo 式 gated cross-attention reader**。

```python
class FlamingoSpatialReader(nn.Module):
    """在 MLLM 的中间层插入：hidden_state ←gated cross-attn← SIB output"""
    def forward(self, mllm_hidden, sib_kv):
        h = mllm_hidden
        attn_out, _ = self.cross_attn(self.norm_q(h), sib_kv, sib_kv)
        h = h + self.gate_attn.tanh() * attn_out      # tanh-gated, init=0
        h = h + self.gate_ff.tanh() * self.ffn(self.norm_ff(h))
        return h
```

插入位置：Qwen3.5-9B 的第 8 / 16 / 24 层之后。每个 reader 把 MLLM 当前层的 hidden state 作为 query，把 SIB 输出 [64, 4096] 作为 KV。

带来的好处：

- **任意 token、任意层都能查 SIB**——answer token 在生成时也能回头看。
- **gate 初始化为 0**，训练初期 reader 不影响原模型；学进去的内容是纯增量。
- **bug B4（pad 位置错位）自动消失**——序列里不再有 pad 占位。
- **可监控可消融**——把 gate 强制设为 0，立刻得到"无 SIB"的对照。

特殊 token `<|spatial_think_start|>` 仍保留作为"何时启动空间推理"的语言标记，但不再用 pad token 占位。

---

## 7. 三阶段训练

| 阶段 | 问题 | 解法 |
|------|------|------|
| Stage 1 | SIB 参数随机初始化，需要先学会"对准" DiT 的空间表示 | 冻结 MLLM，只训练 SIB，纯 flow-guided 对齐损失 |
| Stage 2 | SIB 对准了 DiT，但 MLLM 还不知道怎么用它做推理 | LoRA 解冻 MLLM、reader 加入训练，CE + 对齐双损失，α/β 退火 |
| Stage 3 | SFT 容易陷入局部最优 | GRPO 让模型自己探索；KL 用 token-level k3 估计；ref 通过 LoRA disable 共享同一份权重（不 deepcopy 9B） |

总损失结构：

\[
\mathcal{L}_{\text{Stage2}} = \alpha \cdot \mathcal{L}_{\text{CE}} + \beta \cdot \mathcal{L}_{\text{align}}
\]

\[
\mathcal{L}_{\text{Stage3}} = -\mathbb{E}\!\left[\hat{A} \cdot \log \pi_\theta\right] + \beta_{\text{KL}} \cdot \mathrm{KL}_{\text{k3}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)
\]

GRPO 奖励：

\[
r = w_{\text{fmt}} \cdot r_{\text{format}} + w_{\text{resp}} \cdot r_{\text{response}}
\]

注意：原计划里的 `spatial_sim_reward`（鼓励 SIB 靠近 DiT）已经从 reward 中移除——它和探索目标冲突，且本应在 Stage 2 align loss 里完成，不该进 Stage 3 reward。

为验证 SIB 真的被 MLLM 使用，Stage 2 训练时还会监控 `Δ_CE = CE_no_inject − CE_with_inject`。若 `Δ_CE > 0`，说明屏蔽 SIB 后损失变差——SIB 真的在贡献。

---

## 8. 与 3DThinker 的对比

| 维度 | 3DThinker | 本方案 |
|------|-----------|--------|
| 3D 知识源 | VGGT（1B，静态 3D 重建） | LTX-2.3 DiT（22B，动态时空理解） |
| 知识激发方式 | 单帧前向 | Caption-conditioned I2V，强制时空注意力激活 |
| Latent 范式 | 1D 顺序 latent token | 2D 并行 SIB 查询网格 |
| 对齐目标 | VGGT aggregator output | DiT 去噪轨迹上 3 个时间步的 hook 特征 |
| 对齐方法 | MLP projector + MSE | Flow-guided：SIB 第 k 轮 ↔ DiT@t_k |
| 注入机制 | latent token 拼到序列里 | Flamingo gated cross-attn reader（多层插入）|
| MLLM 骨干 | Qwen2.5-VL-3B | Qwen3.5-9B（更强基座）|
| 可扩展性 | 单帧 | I2V → 多视角 → 多视频 |
