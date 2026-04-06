"""
Smoke test for Stage 1 training pipeline.

Creates synthetic data and runs a few training steps to verify
the full pipeline works end-to-end.
"""

import os
import sys

sys.path = [p for p in sys.path if '.local/lib' not in p]

import tempfile
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MLLM_PATH = "/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B"


def create_synthetic_data(tmpdir: str, n_samples: int = 8):
    """Create synthetic images and features for testing."""
    img_dir = os.path.join(tmpdir, "images")
    feat_dir = os.path.join(tmpdir, "features")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)

    for i in range(n_samples):
        img = Image.fromarray(
            np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        )
        img.save(os.path.join(img_dir, f"sample_{i}.png"))

        np.savez(
            os.path.join(feat_dir, f"sample_{i}.npz"),
            **{"dit_features_t0.0_l24": np.random.randn(64, 4096).astype(np.float32)},
        )

    manifest = [
        {
            "image": os.path.join(img_dir, f"sample_{i}.png"),
            "features": os.path.join(feat_dir, f"sample_{i}.npz"),
        }
        for i in range(n_samples)
    ]
    import json
    with open(os.path.join(feat_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)

    return img_dir, feat_dir


def test_stage1_training():
    """Run a few training steps of Stage 1."""
    print("=== Test: Stage 1 Training Smoke Test ===")

    from src.models.vlr_model import VLRModel, VLRConfig
    from src.data.dataset import Stage1Dataset
    from src.training.trainer_stage1 import train_stage1

    tmpdir = "/home/luhongyu/Visual_latent_reasoning/tests/tmp_stage1"
    os.makedirs(tmpdir, exist_ok=True)
    try:
        img_dir, feat_dir = create_synthetic_data(tmpdir, n_samples=8)
        output_dir = os.path.join(tmpdir, "output")

        config = VLRConfig(
            mllm_path=MLLM_PATH,
            sib_n_queries=16,
            sib_n_rounds=2,
            sib_n_heads=8,
            sib_hidden_dim=4096,
            freeze_mllm=True,
            lora_rank=0,
        )

        print("  Loading model...")
        model = VLRModel(config)

        print("  Creating dataset...")
        dataset = Stage1Dataset(
            image_dir=img_dir,
            feature_dir=feat_dir,
            processor=model.processor,
            n_queries=16,
        )
        print(f"  Dataset size: {len(dataset)}")

        print("  Running training (2 steps)...")
        model = train_stage1(
            model=model,
            train_dataset=dataset,
            output_dir=output_dir,
            num_epochs=1,
            batch_size=2,
            lr=1e-3,
            warmup_steps=1,
            gradient_accumulation_steps=1,
            save_steps=1,
            log_steps=1,
            device="cpu",
        )

        assert os.path.exists(os.path.join(output_dir, "checkpoint-1", "sib.pt")), \
            "Checkpoint not saved"
        assert os.path.exists(os.path.join(output_dir, "final", "sib.pt")), \
            "Final model not saved"

        ckpt = torch.load(
            os.path.join(output_dir, "final", "sib.pt"),
            map_location="cpu",
            weights_only=True,
        )
        print(f"  Checkpoint keys: {len(ckpt)}")

        print("  PASSED\n")
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    if not os.path.exists(MLLM_PATH):
        print(f"Model not found at {MLLM_PATH}, skipping.")
        sys.exit(0)

    test_stage1_training()
    print("Stage 1 training smoke test complete.")
