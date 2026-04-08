# DiT Feature Probing 实验报告（COMFORT 数据集）

## 1. 实验动机

之前对 Qwen2.5-VL-7B 的 probing 工作（详见 [probing_vlm.md](../tracker/probing_vlm.md)）发现了一个关键结论：**VLM 只做 2D image-plane 推理**。具体表现为：在 0° 视角训练的 "to the left" probe，到 180° 视角准确率直接**从 100% 翻转到 0%**。这意味着 VLM 编码的是 egocentric 2D 表观关系，而不是 allocentric 3D 空间结构。

latent_spatial 项目的核心假设是：**视频扩散模型（DiT）因为视频生成的训练，编码了更丰富的 3D 空间信息**，可以通过 Spatial Imagination Block（SIB）蒸馏到 VLM 中。但在构建完整的蒸馏 pipeline 之前，我们需要先验证这个假设。

**核心问题**：DiT 中间层特征是否编码了视角不变的 3D 空间信息？

## 2. 实验设计

### 2.1 数据集：COMFORT

COMFORT 是一个合成空间推理 benchmark，提供可控的相机视角：
- **100 个场景**（3 种场景类型：ball, car_facing_left, car_facing_right）
- **4 种空间关系**：totheleft, totheright, infrontof, behind
- **每场景 37 个相机角度**：-180° 到 +180°，每 10° 一个
- 每场景有多种 variation（default, color, size, cam_position, distractor）

### 2.2 模型：Wan2.2-TI2V-5B

| 属性 | 值 |
|------|-----|
| 架构 | Diffusion Transformer（DiT），text+image → video |
| 参数量 | 5.0B |
| Transformer blocks | 30 层 WanAttentionBlock |
| Hidden dim | 3072 |
| Attention heads | 24 |
| Patch size | (1, 2, 2) |
| Checkpoint | `/shared/nas2/jingwen/models/Wan2.2-TI2V-5B` |

注意：因为 Wan2.2 的 checkpoint 格式和 diffusers 不兼容（diffusers 0.37.1 的 WanTransformer3DModel 是给 Wan2.1 设计的），我们用 Wan2.2 官方 repo 的原生代码加载模型。

### 2.3 特征提取 Pipeline

对每张 COMFORT 图片，模拟 I2V（image-to-video）推理过程：

1. **图像预处理**：resize + center-crop 到模型期望的分辨率
2. **VAE encode**：将输入图像编码到 latent space → `z`（作为第一帧 latent）
3. **Noise 初始化**：为其余视频帧生成随机噪声
4. **Mask 混合**：`latent = (1 - mask) * z + mask * noise`（第一帧 = 图像 latent，其余 = 噪声）
5. **Text encoding**：T5-XXL 编码 prompt "A static camera observes the scene."
6. **Denoising loop**：8 步 UniPC scheduler，**只跑 conditional forward**（不做 CFG，因为我们只需要表示质量，不需要生成质量）
7. **Hook 捕获**：在目标 DiT block 注册 forward hook，捕获中间层 hidden states

**提取配置**：
```json
{
  "num_blocks": 30,
  "layer_indices": [7, 14, 21],
  "target_step_indices": [0, 4, 7],
  "num_steps": 8,
  "frame_num": 5,
  "prompt": "A static camera observes the scene."
}
```

- **Layer 选择**：25%（layer 7）、50%（layer 14）、75%（layer 21）深度
- **Step 选择**：denoising 开头（step 0）、中间（step 4）、结尾（step 7）
- **Pooling**：对所有有效 token 做 mean pooling → 每个 (layer, step) 得到一个 dim=3072 的向量
- **总计**：每张图 9 个特征向量（3 layers × 3 steps）

### 2.4 Probing 方法

沿用之前 VLM probing 的方法论：

1. **Binary classification**，对每个空间轴分别做：
   - **Lateral 轴**："to the left"（正类） vs "to the right"（负类）
   - **Depth 轴**："in front of"（正类） vs "behind"（负类）

2. **在 0° 训练，在所有角度测试**：
   - 用 0° 视角的特征训练 linear probe（StandardScaler + LogisticRegression, C=0.1）
   - 在所有 37 个角度（-180° 到 +180°）上评估
   - **如果模型有真正的 3D 理解**：准确率在 180° 仍然高
   - **如果模型只是 2D**：准确率在 180° 翻转到 0%（和 VLM 一样）

3. **Cross-validation**：在 0° 和全角度分别做 5-fold CV

4. **Stability 分析**：计算 0° 特征和所有其他角度特征的 cosine similarity（不需要 label）

### 2.5 实验规模

- **20 个场景**（每种 relation 5 个）× **37 帧** = **740 张图**
- 提取耗时 **~3 小时**（1× NVIDIA A100-SXM4-80GB）
- 峰值显存 **~25GB**（DiT ~10GB + VAE ~3GB + activations）

## 3. 实验结果

### 3.1 Probing 准确率 vs 相机角度

**所有 layer/step 组合都呈现清晰的 V 形曲线 — 和 VLM 完全一致。**

代表性结果（layer14_step0, lateral 轴）：

| 角度 | 准确率 | 角度 | 准确率 |
|-----:|:------:|-----:|:------:|
| -180° | 0% | 0° | **100%** |
| -150° | 10% | 30° | 90% |
| -120° | 60% | 60° | 40% |
| -90° | 90% | 90° | 20% |
| -60° | 90% | 120° | 20% |
| -30° | 100% | 150° | 0% |
| 0° | **100%** | 180° | **0%** |

**关键观察**：

- **0° 准确率**：所有特征都达到 90-100%（probe 在训练角度能分开两类）
- **180° 准确率**：**所有特征都是 0%**（完全翻转，和 VLM 一模一样）
- **过渡**：从 100% → 50%（chance）→ 0% 平滑下降
- **全角度 CV 准确率**：10-17%（远低于 chance），证实 probe 方向随角度反转
- **没有任何 layer/step 组合能逃脱这个模式** — 无论浅层 vs 深层，denoising 早期 vs 晚期

Depth 轴表现出同样的模式，只是高准确率的范围稍宽（±50° 而不是 ±30°），可能是因为 depth 对小角度旋转不那么敏感。

### 3.2 特征 Stability（Cosine Similarity）

| 特征 | 0° cos sim | 90° cos sim | 180° cos sim |
|------|:----------:|:-----------:|:------------:|
| layer7_step0 | 1.000 | 0.9997 | 0.9996 |
| layer14_step0 | 1.000 | 0.9992 | 0.9993 |
| layer21_step0 | 1.000 | 0.9995 | 0.9995 |
| layer7_step7 | 1.000 | 0.9977 | 0.9968 |
| layer14_step7 | 1.000 | 0.9972 | 0.9961 |
| layer21_step7 | 1.000 | 0.9957 | 0.9937 |

**关键观察**：

- **极高的相似度**（>0.993），所有角度、所有特征都是如此
- Mean-pooled 的 DiT 特征几乎不随视角变化 — 高度冗余
- **Denoising 晚期**（step7）比早期（step0）变化略大，说明模型在 denoising 过程中逐步编码更多 view-specific 信息
- **深层**（layer21）比浅层（layer7）变化略大
- 这些微小差异（~0.003-0.007）在高维空间（dim=3072）中正好是 linear probe 能捕捉到的 — 而这些差异是 **2D appearance-based** 的，不是 3D structural 的

### 3.3 与 VLM Probing 对比

| 属性 | Qwen2.5-VL-7B (VLM) | Wan2.2-TI2V-5B (DiT) |
|------|:--------------------:|:---------------------:|
| 0° probe 准确率 | 100% | 100% |
| 180° probe 准确率 | 0% | 0% |
| 准确率曲线形状 | V 形 | V 形 |
| 编码 3D 结构？ | 否 | **否** |
| 编码了什么 | 2D image-plane 关系 | 2D image-plane 关系 |

## 4. 分析与解读

### 4.1 为什么 DiT 特征也是 2D 的

I2V DiT 模型的训练目标是：给定一张图，生成时序一致的视频。这需要学习：
- **2D 运动模式**（光流、视差）
- **时序一致性**（物体不会瞬移）
- **外观一致性**（纹理保持稳定）

但**不需要**学习：
- **Allocentric 3D 空间关系**（哪个物体在世界坐标系中"真正"在左边）
- **视角无关的场景结构**

模型学到的是"给定当前帧，下一帧长什么样" — 这本质上是一个 **2D → 2D 的映射**，即使 latent space 很丰富也是如此。

### 4.2 对 latent_spatial 项目的影响

1. **核心假设不成立**：SIB 蒸馏方案假设 DiT 特征包含 VLM 缺少的 3D 空间信息。我们的 probing 证明 DiT 特征有**同样的 2D 局限**。

2. **DiT → VLM 蒸馏不会带来 3D 能力**：因为两个模型编码的是同类型的 2D 空间信息，蒸馏不会改善空间推理。

3. **需要考虑的替代方向**：
   - **3D-explicit 模型作为 teacher**：用有显式 3D 结构的模型（如 VGGT、DUSt3R）作为蒸馏源，而不是 DiT
   - **Multi-view 训练**：用多视角图像对训练，让模型必须跨视角预测空间关系
   - **World model with explicit 3D**：类似 SpatialVLM 的方式，将空间关系 ground 到 3D 坐标
   - **数据增强**：用旋转视角 + 一致 label 来增强 VLM 训练数据

## 5. 可复现性

### 5.1 代码

- **提取 + 分析脚本**：[`experiments/dit_probing.py`](dit_probing.py)
- **Wan2.2 repo**（原生模型加载）：`/shared/nas2/jingwen/models/Wan2.2`
- **Conda env**：`spatial`（PyTorch 2.10, diffusers 0.37.1, scikit-learn, plotly）

### 5.2 运行命令

```bash
# 特征提取（~3小时，需要 ~25GB GPU 显存）
CUDA_VISIBLE_DEVICES=0 conda run -n spatial python experiments/dit_probing.py extract \
    --checkpoint-dir /shared/nas2/jingwen/models/Wan2.2-TI2V-5B \
    --wan-repo /shared/nas2/jingwen/models/Wan2.2 \
    --output-dir outputs/dit_probing \
    --num-steps 8 --frame-num 5 --max-scenes 20

# Linear probing 分析
conda run -n spatial python experiments/dit_probing.py analyze \
    --output-dir outputs/dit_probing

# 特征 stability 分析
conda run -n spatial python experiments/dit_probing.py stability \
    --output-dir outputs/dit_probing
```

### 5.3 输出文件

| 文件 | 说明 |
|------|------|
| `outputs/dit_probing/extraction_config.json` | 提取超参数 |
| `outputs/dit_probing/features_*.npz` | 20 个场景特征文件（每个 ~3.8MB） |
| `outputs/dit_probing/probe_results.json` | 所有 (feature, axis) 组合的逐角度准确率 |
| `outputs/dit_probing/stability_results.json` | cosine similarity 数据 |
| `outputs/dit_probing/dit_probing_accuracy_vs_angle.html` | 交互式准确率 plot |
| `outputs/dit_probing/dit_feature_stability.html` | 交互式 stability plot |

### 5.4 可视化

交互式 plot 可以在浏览器中查看：`http://blender14:8777/outputs/dit_probing/`

（需要在 `/shared/nas2/jingwen/latent_spatial` 下运行 `python -m http.server 8777`）

## 6. 技术细节

### 6.1 Wan2.2 加载 Workaround

Wan2.2-TI2V-5B 的 checkpoint 是 Wan 原生格式，不是 diffusers hub 格式。diffusers 0.37.1 的 `WanTransformer3DModel` 给 Wan2.1 设计的，和 Wan2.2 有架构差异（patch_embedding bias shape 不匹配等）。我们用官方 repo 的 `WanModel.from_pretrained()` 加载，并通过 lazy import 绕过 `wan/__init__.py`（它会 eagerly import speech2video 等我们不需要的模块及其依赖 librosa/decord）：

```python
import types
wan_pkg = types.ModuleType('wan')
wan_pkg.__path__ = [os.path.join(wan_repo, 'wan')]
sys.modules['wan'] = wan_pkg  # 绕过 __init__.py
```

### 6.2 SDPA Fallback

flash_attn 未安装（ABI 不兼容），代码 patch 了 `flash_attention → attention`（fallback 到 `torch.nn.functional.scaled_dot_product_attention`）。需要同时 patch `wan.modules.attention` 和 `wan.modules.model` 两个模块（后者有自己的 `from .attention import flash_attention` binding）。

### 6.3 不做 CFG

特征提取时跳过 classifier-free guidance（不跑 unconditional forward pass），节省一半计算。因为我们只关心表示质量，不关心生成质量，所以这是合理的。
