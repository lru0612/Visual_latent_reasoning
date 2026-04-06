# Visual Latent Reasoning via Video Diffusion Bridge

Bridging spatial understanding from video diffusion models (LTX-2.3) to multimodal language models (Qwen3.5-9B) through a novel **Spatial Imagination Block** (SIB) that replaces traditional sequential latent tokens with parallel 2D spatial query grids.

## Architecture

```
Input Image
    ├── Qwen3.5-9B Vision Encoder → Visual Tokens (N_vis × 4096)
    └── LTX-2.3 VAE+DiT (frozen, offline) → DiT Spatial Features (N_dit × 4096)

Spatial Imagination Block:
    Learnable Queries (64 × 4096, 8×8 grid)
    → K rounds: Self-Attention + Cross-Attention(Q, Visual Tokens) + FFN
    → Aligned output ←→ DiT Features (alignment loss)
    → Injected into MLLM sequence for spatial reasoning
```

**Key Design Choices:**
- Both models share `hidden_size=4096` — natural feature space alignment
- Parallel query processing (vs sequential latent tokens) preserves spatial structure
- Gated residual connections with learnable scaling for training stability
- Optional flow-guided iterative refinement matching diffusion denoising trajectory

## Setup

```bash
conda activate opsdc  # or your environment with torch + transformers ≥ 5.5.0
source scripts/setup_env.sh
```

## Quick Start

```bash
# 1. Generate sample data (for testing)
python scripts/create_sample_data.py

# 2. Extract features (uses stubs if LTX-2.3 not fully loaded)
bash scripts/extract_features.sh

# 3. Stage 1: Spatial alignment pre-training
bash scripts/train_stage1.sh

# 4. Stage 2: Joint SFT
bash scripts/train_stage2.sh

# 5. Stage 3: GRPO optimization
bash scripts/train_stage3.sh

# 6. Evaluate
bash scripts/eval.sh
```

## Project Structure

```
Visual_latent_reasoning/
├── configs/                       # Training configs (YAML)
│   ├── stage1_config.yaml
│   ├── stage2_config.yaml
│   └── stage3_config.yaml
├── src/
│   ├── models/
│   │   ├── spatial_imagination_block.py   # Core SIB module
│   │   └── vlr_model.py                  # VLR = Qwen3.5-9B + SIB
│   ├── data/
│   │   └── dataset.py                    # Stage1/Stage2 datasets
│   ├── training/
│   │   ├── trainer_stage1.py             # Alignment pre-training
│   │   ├── trainer_stage2.py             # Joint SFT
│   │   └── trainer_stage3.py             # GRPO RL
│   └── utils/
│       └── feature_extraction.py         # LTX-2.3 feature extractor
├── eval/
│   └── evaluate.py                       # Benchmark evaluation
├── scripts/                              # Shell entry points
├── tests/                                # Integration tests
└── data/                                 # Images, features, QA data
```

## Training Pipeline

| Stage | Trainable | Frozen | Loss | Data |
|-------|-----------|--------|------|------|
| 0 | — | LTX-2.3 | — | Images → DiT features (offline) |
| 1 | SIB (~50-600M) | MLLM | MSE(SIB, DiT features) | Images + features |
| 2 | SIB + MLLM LoRA | — | α·CE + β·Align | Spatial QA + features |
| 3 | SIB + MLLM LoRA | ref model | GRPO rewards | Spatial QA + features |

## Models

- **MLLM**: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) — 9B multimodal VLM, hidden=4096, 32 layers
- **Video DiT**: [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) — 22B audio-video DiT, hidden=4096, 48 layers

## Tests

```bash
# Unit tests (no GPU needed)
python tests/test_pipeline.py

# Integration tests (needs model weights)
python tests/test_model_integration.py
```
