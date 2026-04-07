# Visual Latent Reasoning via Video Diffusion Bridge

Bridging spatial understanding from a video diffusion model (LTX-2.3) into a
multimodal language model (Qwen3.5-9B) by **forcing the video model to
imagine the input scene** and distilling its denoising-trajectory features
into a parallel 2D query grid (the **Spatial Imagination Block**, SIB),
which is then injected into the MLLM via a **Flamingo-style gated
cross-attention reader**.

## Why this design

A single image fed to a video DiT activates only the spatial half of its
attention, leaving its strongest prior — temporal/multi-view consistency —
unused. So we never use single-frame DiT features. Instead, Stage 0 makes
the student model itself caption the image and feeds (caption + image) to
LTX-2.3 in image-to-video mode. The video DiT then runs a real denoising
trajectory under both spatial and temporal attention; we hook the layer-24
hidden state at three points along that trajectory and use them as flow-
guided alignment targets for the SIB.

The SIB output is **not** spliced into the token sequence as pad
placeholders — that path leaves the LLM free to ignore it. Instead a
Flamingo-style gated cross-attention reader is inserted at several
mid-depth layers of the MLLM, giving every text token the ability to
actively query the 64-token spatial workspace.

## Architecture

```
Stage 0 (offline, one-shot per image):
   Image
     ├── Qwen3.5-9B base captioner ──→ neutral caption
     │                                 + sampled motion template
     │                                 (orbit / dolly / pan / tilt / zoom-out)
     │
     └── LTX-2.3 distilled I2V (8-step)
            denoising trajectory:
              step 0  ≈ t=1.0  ──hook block 24──→ feat_t1.0  [64, 4096]
              step 4  ≈ t=0.5  ──hook block 24──→ feat_t0.5  [64, 4096]
              step 7  ≈ t=0.0  ──hook block 24──→ feat_t0.0  [64, 4096]
            (T_lat is mean-pooled away)

Training / inference:
   Image
     └── Qwen3.5-9B Vision Encoder ──→ visual tokens (N_vis × 4096)
                                          │
                                          ↓
                  SpatialImaginationBlock (64 queries, 3 rounds, flow-guided)
                                          │
                                       Round 0  ←align→ feat_t1.0  (coarse layout)
                                       Round 1  ←align→ feat_t0.5  (object relations)
                                       Round 2  ←align→ feat_t0.0  (precise geometry)
                                          │
                                       spatial_kv  [64, 4096]
                                          │
                                          ↓
   MLLM forward with Flamingo readers @ layers {8, 16, 24}:
       hidden_state  ←gated cross-attn←  spatial_kv
                                          │
                                       output logits
```

**Key design choices**

- Both LTX-2.3 DiT and Qwen3.5-9B share `hidden_size=4096` — alignment with
  no projection layers.
- Stage 0 uses LTX-2.3 distilled (8 inference steps, CFG=1) for tractable
  offline cost.
- Caption is neutral and greedy; spatial inductive bias comes from the
  motion templates, not the caption.
- SIB rounds and hooked timesteps are 1:1 — `n_rounds = 3`, `flow_guided=True`.
- Inject path is gated cross-attention (Flamingo), not in-sequence pad
  tokens. Every text token can query the 64-token spatial workspace.

## Setup

```bash
# (1) Training-side env (Qwen, SIB, MLLM training)
conda activate opsdc
source scripts/setup_env.sh

# (2) Stage 0 LTX env (separate uv venv, since LTX-2.3 is not yet in diffusers)
bash scripts/setup_ltx_env.sh
# → clones Lightricks/LTX-2, runs `uv sync`, verifies weights,
#   writes scripts/.ltx_env
```

## Quick Start

```bash
# 0. Generate sample data (a few images for smoke testing)
python scripts/create_sample_data.py

# 1. Stage 0: caption + LTX-2.3 trajectory hook
bash scripts/generate_teacher_videos.sh
#   → data/captions/<id>.json
#   → data/features/<id>.npz   (feat_t1.0 / feat_t0.5 / feat_t0.0)

# 2. Stage 1: SIB alignment pre-training (frozen MLLM)
bash scripts/train_stage1.sh

# 3. Stage 2: Joint SFT (SIB + LoRA on MLLM, CE + Align)
bash scripts/train_stage2.sh

# 4. Stage 3: GRPO RL fine-tuning
bash scripts/train_stage3.sh

# 5. Evaluate
bash scripts/eval.sh
```

For an end-to-end smoke test on a single image:

```bash
bash scripts/generate_teacher_videos.sh --smoke_test data/images/sample_0000.png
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
│   │   ├── spatial_imagination_block.py   # SIB module (3-round flow-guided)
│   │   ├── flamingo_reader.py             # gated cross-attn reader (Phase 3)
│   │   └── vlr_model.py                   # VLR = Qwen3.5-9B + SIB + readers
│   ├── data/
│   │   └── dataset.py                     # Stage1/Stage2 datasets
│   ├── training/
│   │   ├── trainer_stage1.py              # alignment pre-training
│   │   ├── trainer_stage2.py              # joint SFT (CE + align)
│   │   └── trainer_stage3.py              # GRPO RL
│   └── utils/
│       └── feature_extraction.py          # Stage 0: captioner + LTX hooks
├── eval/
│   └── evaluate.py                        # benchmark evaluation
├── scripts/
│   ├── setup_env.sh                       # training-side env
│   ├── setup_ltx_env.sh                   # LTX uv venv bootstrap
│   ├── generate_teacher_videos.sh         # Stage 0 driver
│   ├── train_stage{1,2,3}.sh
│   └── eval.sh
├── tests/                                 # integration tests
└── data/
    ├── images/                            # input images
    ├── captions/                          # Stage 0 caption JSONs
    └── features/                          # Stage 0 DiT feature .npz
```

## Training Pipeline

| Stage | Trainable | Frozen | Loss | Data |
|-------|-----------|--------|------|------|
| 0 | — | LTX-2.3 + Qwen3.5-9B (captioner) | — | Image → caption + 3-step DiT features (offline) |
| 1 | SIB | MLLM | Σₖ αₖ · MSE(SIB roundₖ, feat_tₖ) | Images + cached features |
| 2 | SIB + Flamingo readers + MLLM LoRA | base MLLM | α·CE + β·Align (annealed) | Spatial QA + features |
| 3 | SIB + readers + LoRA | ref policy (LoRA disabled) | GRPO advantage + token-level KL (k3) | Spatial QA + features |

## Models

- **MLLM**: Qwen/Qwen3.5-9B — 9B multimodal VLM, hidden=4096, 32 layers
- **Video DiT**: Lightricks/LTX-2.3 — 22B image+video DiT, hidden=4096, 48 layers
  (we use the **distilled** 8-step variant for Stage 0)

## Tests

```bash
# Unit tests (no GPU needed)
python tests/test_pipeline.py

# Integration tests (needs model weights)
python tests/test_model_integration.py
```
