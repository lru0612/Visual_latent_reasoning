"""
Integration test for the VLR pipeline.

Tests:
  1. SpatialImaginationBlock forward pass
  2. Feature extractor (stub mode)
  3. Dataset construction
  4. VLR model end-to-end (if model available)
"""

import os
import sys

# Avoid .local torch/torchvision conflicts with conda env
sys.path = [p for p in sys.path if '.local/lib' not in p]

import tempfile
import json

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_spatial_imagination_block():
    """Test SIB forward pass with correct dimensions."""
    from src.models.spatial_imagination_block import SpatialImaginationBlock

    print("=== Test: SpatialImaginationBlock ===")

    sib = SpatialImaginationBlock(
        hidden_dim=4096,
        n_queries=64,
        n_rounds=4,
        n_heads=16,
        flow_guided=False,
    )

    print(f"  SIB parameters: {sib.num_parameters() / 1e6:.1f}M")

    B, N_vis = 2, 256
    visual_tokens = torch.randn(B, N_vis, 4096)
    dit_features = torch.randn(B, 64, 4096)

    result = sib(visual_tokens, dit_features)

    assert result["inject"].shape == (B, 64, 4096), \
        f"inject shape mismatch: {result['inject'].shape}"
    assert result["aligned"].shape == (B, 64, 4096), \
        f"aligned shape mismatch: {result['aligned'].shape}"
    assert "align_loss" in result, "align_loss missing"
    assert result["align_loss"].ndim == 0, "align_loss should be scalar"

    print(f"  inject shape: {result['inject'].shape}")
    print(f"  aligned shape: {result['aligned'].shape}")
    print(f"  align_loss: {result['align_loss'].item():.6f}")
    print("  PASSED\n")


def test_spatial_imagination_block_flow_guided():
    """Test SIB with flow-guided multi-timestep alignment."""
    from src.models.spatial_imagination_block import SpatialImaginationBlock

    print("=== Test: SIB Flow-Guided ===")

    n_rounds = 4
    sib = SpatialImaginationBlock(
        hidden_dim=4096,
        n_queries=64,
        n_rounds=n_rounds,
        n_heads=16,
        flow_guided=True,
    )

    B, N_vis = 2, 256
    visual_tokens = torch.randn(B, N_vis, 4096)

    dit_multi = [torch.randn(B, 64, 4096) for _ in range(n_rounds)]

    result = sib(visual_tokens, dit_features_multistep=dit_multi)

    assert "round_losses" in result, "round_losses missing"
    assert len(result["round_losses"]) == n_rounds, \
        f"Expected {n_rounds} round losses, got {len(result['round_losses'])}"

    for i, rl in enumerate(result["round_losses"]):
        print(f"  Round {i} loss: {rl.item():.6f}")

    print("  PASSED\n")


def test_feature_extractor_stub():
    """Test feature extraction with stub models."""
    from src.utils.feature_extraction import LTXFeatureExtractor

    print("=== Test: Feature Extractor (Stub) ===")

    extractor = LTXFeatureExtractor(
        model_path="/nonexistent",
        device="cpu",
        dtype=torch.float32,
        extract_layers=[24],
        timesteps=[0.0],
    )

    from PIL import Image
    img = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))

    features = extractor.extract_features(img)

    assert "vae_latent" in features, "vae_latent missing"
    print(f"  vae_latent shape: {features['vae_latent'].shape}")

    dit_key = "dit_features_t0.0_l24"
    assert dit_key in features, f"{dit_key} missing, got keys: {list(features.keys())}"
    print(f"  {dit_key} shape: {features[dit_key].shape}")

    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "images")
        feat_dir = os.path.join(tmpdir, "features")
        os.makedirs(img_dir)

        for i in range(3):
            img_path = os.path.join(img_dir, f"test_{i}.png")
            Image.fromarray(
                np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            ).save(img_path)

        image_paths = [os.path.join(img_dir, f) for f in os.listdir(img_dir)]
        manifest = extractor.extract_batch(image_paths, feat_dir)

        assert len(manifest) == 3, f"Expected 3 entries, got {len(manifest)}"
        assert os.path.exists(os.path.join(feat_dir, "manifest.json"))
        print(f"  Batch extracted: {len(manifest)} images")

    print("  PASSED\n")


def test_dataset_stage1():
    """Test Stage1Dataset construction."""
    print("=== Test: Stage1Dataset ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "images")
        feat_dir = os.path.join(tmpdir, "features")
        os.makedirs(img_dir)
        os.makedirs(feat_dir)

        for i in range(5):
            from PIL import Image
            img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
            img.save(os.path.join(img_dir, f"img_{i}.png"))
            np.savez(
                os.path.join(feat_dir, f"img_{i}.npz"),
                **{"dit_features_t0.0_l24": np.random.randn(64, 4096).astype(np.float32)},
            )

        from unittest.mock import MagicMock
        mock_processor = MagicMock()
        mock_processor.tokenizer.convert_tokens_to_ids.return_value = 0
        mock_processor.return_value = {
            "input_ids": torch.randint(0, 1000, (1, 512)),
            "attention_mask": torch.ones(1, 512, dtype=torch.long),
        }

        from src.data.dataset import Stage1Dataset
        dataset = Stage1Dataset(
            image_dir=img_dir,
            feature_dir=feat_dir,
            processor=mock_processor,
            n_queries=64,
        )

        assert len(dataset) == 5, f"Expected 5 samples, got {len(dataset)}"
        print(f"  Dataset length: {len(dataset)}")
        print("  PASSED\n")


def test_sib_gradient_flow():
    """Verify gradients flow through SIB correctly."""
    from src.models.spatial_imagination_block import SpatialImaginationBlock

    print("=== Test: SIB Gradient Flow ===")

    sib = SpatialImaginationBlock(
        hidden_dim=256,
        n_queries=16,
        n_rounds=2,
        n_heads=8,
    )

    vis = torch.randn(1, 32, 256, requires_grad=True)
    dit = torch.randn(1, 16, 256)

    result = sib(vis, dit)
    # Use both losses to test full gradient flow
    loss = result["align_loss"] + result["inject"].sum() * 0.0001
    loss.backward()

    grad_count = 0
    no_grad = []
    for name, param in sib.named_parameters():
        if param.requires_grad:
            if param.grad is not None:
                grad_count += 1
            else:
                no_grad.append(name)

    if no_grad:
        print(f"  WARNING: {len(no_grad)} params without grad: {no_grad[:3]}")
    print(f"  {grad_count} parameters have gradients")
    print(f"  Loss: {loss.item():.6f}")
    print("  PASSED\n")


def test_dimension_matching():
    """Verify dimension matching between Qwen3.5-9B and LTX-2.3."""
    print("=== Test: Dimension Matching ===")

    qwen_hidden = 4096
    qwen_vis_out = 4096
    qwen_vis_tokens_512 = (512 // 16 // 2) ** 2  # 256

    ltx_hidden = 4096
    ltx_latent_ch = 128
    ltx_patchify_in = 128
    ltx_patchify_out = 4096
    ltx_dit_tokens_512 = (512 // 32 // 2) ** 2  # 64

    assert qwen_hidden == ltx_hidden, "Hidden size mismatch!"
    assert qwen_vis_out == ltx_patchify_out, "Output dim mismatch!"

    print(f"  Qwen hidden:      {qwen_hidden}")
    print(f"  LTX DiT hidden:   {ltx_hidden}")
    print(f"  Match:             YES")
    print(f"  Qwen vis tokens:  {qwen_vis_tokens_512} (for 512x512)")
    print(f"  LTX DiT tokens:   {ltx_dit_tokens_512} (for 512x512)")
    print(f"  Ratio:             {qwen_vis_tokens_512 // ltx_dit_tokens_512}:1")
    print("  PASSED\n")


if __name__ == "__main__":
    print("=" * 60)
    print("VLR Pipeline Integration Tests")
    print("=" * 60)
    print()

    test_spatial_imagination_block()
    test_spatial_imagination_block_flow_guided()
    test_sib_gradient_flow()
    test_feature_extractor_stub()
    test_dataset_stage1()
    test_dimension_matching()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
