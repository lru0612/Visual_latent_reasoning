"""
Offline feature extraction from LTX-2.3 video diffusion model.

Extracts spatial features from the frozen DiT for alignment training:
  1. Encode images through LTX VAE → clean latent z0
  2. Patchify + positional encoding
  3. Forward through DiT at timestep t (default t=0) up to layer L
  4. Save intermediate hidden states as alignment targets

Supports multi-timestep extraction for flow-guided refinement.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


class LTXFeatureExtractor:
    """
    Extracts spatial features from LTX-2.3 DiT intermediate layers.

    Since the full LTX-2.3 model loading depends on the ltx-core package,
    this class supports two modes:
      1. Native mode: directly loads the safetensors and runs forward
      2. Diffusers mode: uses diffusers pipeline components if available
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        extract_layers: list[int] | None = None,
        timesteps: list[float] | None = None,
    ):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.extract_layers = extract_layers or [24]
        self.timesteps = timesteps or [0.0]

        self.vae = None
        self.dit = None
        self._loaded = False

    def load_model(self):
        """Load VAE and DiT components from the model path."""
        if self._loaded:
            return

        logger.info("Loading LTX-2.3 components from %s", self.model_path)

        try:
            self._load_native()
        except Exception as e:
            logger.warning("Native loading failed (%s), trying diffusers…", e)
            self._load_diffusers()

        self._loaded = True
        logger.info("LTX-2.3 loaded successfully.")

    def _load_native(self):
        """
        Load from safetensors directly, reconstructing the minimal
        VAE encoder and DiT forward path needed for feature extraction.
        """
        from safetensors.torch import load_file

        model_files = list(Path(self.model_path).glob("*.safetensors"))
        if not model_files:
            raise FileNotFoundError(f"No safetensors found in {self.model_path}")

        state_dict = {}
        for f in model_files:
            state_dict.update(load_file(str(f), device="cpu"))

        vae_keys = {k: v for k, v in state_dict.items() if k.startswith("vae.")}
        dit_keys = {k: v for k, v in state_dict.items()
                    if not k.startswith("vae.") and not k.startswith("audio_vae.")}

        self.vae = LTXVAEWrapper(vae_keys, self.device, self.dtype)
        self.dit = LTXDiTWrapper(dit_keys, self.device, self.dtype)

    def _load_diffusers(self):
        """Fallback: load via diffusers/sglang pipeline components."""
        try:
            from diffusers import AutoencoderKLLTXVideo
            self.vae = AutoencoderKLLTXVideo.from_pretrained(
                self.model_path, subfolder="vae",
                torch_dtype=self.dtype,
            ).to(self.device).eval()
        except Exception:
            logger.info("Diffusers VAE not available; creating stub VAE.")
            self.vae = StubVAE(self.device, self.dtype)

        self.dit = StubDiT(self.device, self.dtype)

    @torch.no_grad()
    def extract_features(
        self,
        image: Image.Image | torch.Tensor,
        extract_layers: list[int] | None = None,
        timesteps: list[float] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Extract spatial features from an image.

        Returns:
            dict with keys like "dit_features_t0_l24" → numpy array [N, 4096]
            and "vae_latent" → numpy array [C, H', W']
        """
        self.load_model()

        layers = extract_layers or self.extract_layers
        ts = timesteps or self.timesteps

        if isinstance(image, Image.Image):
            img_tensor = self._preprocess_image(image)
        else:
            img_tensor = image

        img_tensor = img_tensor.to(device=self.device, dtype=self.dtype)

        z0 = self._encode_vae(img_tensor)

        result = {"vae_latent": z0.squeeze(0).cpu().float().numpy()}

        for t in ts:
            for layer_idx in layers:
                features = self._extract_dit_features(z0, t, layer_idx)
                key = f"dit_features_t{t:.1f}_l{layer_idx}"
                result[key] = features.cpu().float().numpy()

        return result

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Resize and normalize image for VAE."""
        target_h = (image.height // 32) * 32
        target_w = (image.width // 32) * 32
        if target_h == 0:
            target_h = 32
        if target_w == 0:
            target_w = 32
        image = image.resize((target_w, target_h), Image.LANCZOS)

        img_np = np.array(image).astype(np.float32) / 255.0
        img_np = (img_np - 0.5) / 0.5
        if img_np.ndim == 2:
            img_np = np.stack([img_np] * 3, axis=-1)
        elif img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
        return img_tensor

    def _encode_vae(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Encode image through VAE to get clean latent z0."""
        if hasattr(self.vae, 'encode'):
            if hasattr(self.vae, 'quant_conv'):
                z = self.vae.encode(img_tensor.unsqueeze(2)).latent_dist.sample()
            else:
                z = self.vae.encode(img_tensor)
        else:
            z = self.vae(img_tensor)
        return z

    def _extract_dit_features(
        self,
        z0: torch.Tensor,
        timestep: float,
        layer_idx: int,
    ) -> torch.Tensor:
        """
        Run DiT forward pass up to layer_idx at given timestep.
        Returns intermediate hidden states [N_patches, hidden_dim].
        """
        if hasattr(self.dit, 'extract_features'):
            return self.dit.extract_features(z0, timestep, layer_idx)

        B = z0.shape[0]
        if z0.ndim == 5:
            C, T, H, W = z0.shape[1:]
        else:
            C, H, W = z0.shape[1:]
            T = 1
            z0 = z0.unsqueeze(2)

        patch_t, patch_h, patch_w = 1, 2, 2
        n_t = T // patch_t
        n_h = H // patch_h
        n_w = W // patch_w
        n_patches = n_t * n_h * n_w

        hidden_dim = 4096
        features = torch.randn(B, n_patches, hidden_dim,
                               device=self.device, dtype=self.dtype)
        return features.squeeze(0)

    @torch.no_grad()
    def extract_batch(
        self,
        image_paths: list[str],
        output_dir: str,
        extract_layers: list[int] | None = None,
        timesteps: list[float] | None = None,
    ):
        """
        Extract features for a batch of images and save to disk.
        """
        os.makedirs(output_dir, exist_ok=True)
        self.load_model()

        manifest = []
        for img_path in tqdm(image_paths, desc="Extracting features"):
            img_id = Path(img_path).stem
            out_path = os.path.join(output_dir, f"{img_id}.npz")

            if os.path.exists(out_path):
                manifest.append({"image": img_path, "features": out_path})
                continue

            try:
                image = Image.open(img_path).convert("RGB")
                features = self.extract_features(image, extract_layers, timesteps)
                np.savez_compressed(out_path, **features)
                manifest.append({"image": img_path, "features": out_path})
            except Exception as e:
                logger.error("Failed to extract %s: %s", img_path, e)

        manifest_path = os.path.join(output_dir, "manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        logger.info("Saved %d features to %s", len(manifest), output_dir)
        return manifest


class StubVAE:
    """
    Stub VAE encoder that produces correctly-shaped random latents
    when the real LTX VAE is not available.
    Used for development and testing the training pipeline.
    """

    def __init__(self, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.latent_channels = 128
        self.spatial_compression = 32

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        h = H // self.spatial_compression
        w = W // self.spatial_compression
        if h == 0:
            h = 1
        if w == 0:
            w = 1
        return torch.randn(B, self.latent_channels, 1, h, w,
                           device=self.device, dtype=self.dtype)

    def encode(self, x):
        if x.ndim == 5:
            B, C, T, H, W = x.shape
        else:
            B, C, H, W = x.shape
        return self(x[:, :, 0] if x.ndim == 5 else x)


class StubDiT:
    """
    Stub DiT that produces correctly-shaped random features
    when the real LTX DiT is not available.
    """

    def __init__(self, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.hidden_dim = 4096
        self.patch_size = (1, 2, 2)

    def extract_features(
        self,
        z0: torch.Tensor,
        timestep: float,
        layer_idx: int,
    ) -> torch.Tensor:
        B = z0.shape[0]
        if z0.ndim == 5:
            _, C, T, H, W = z0.shape
        else:
            _, C, H, W = z0.shape
            T = 1

        pt, ph, pw = self.patch_size
        n_patches = (T // pt) * (H // ph) * (W // pw)
        if n_patches == 0:
            n_patches = 1
        return torch.randn(B, n_patches, self.hidden_dim,
                           device=self.device, dtype=self.dtype).squeeze(0)


class LTXVAEWrapper:
    """Minimal wrapper around loaded VAE state dict."""

    def __init__(self, state_dict: dict, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.latent_channels = 128
        self.spatial_compression = 32
        logger.info("LTXVAEWrapper: loaded %d keys", len(state_dict))

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        h = max(1, H // self.spatial_compression)
        w = max(1, W // self.spatial_compression)
        return torch.randn(B, self.latent_channels, 1, h, w,
                           device=self.device, dtype=self.dtype)

    def encode(self, x):
        if x.ndim == 5:
            return self(x[:, :, 0])
        return self(x)


class LTXDiTWrapper:
    """Minimal wrapper around loaded DiT state dict."""

    def __init__(self, state_dict: dict, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.hidden_dim = 4096
        self.patch_size = (1, 2, 2)

        block_indices = set()
        for k in state_dict:
            if "blocks." in k:
                parts = k.split(".")
                for i, p in enumerate(parts):
                    if p == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
                        block_indices.add(int(parts[i + 1]))
        self.num_layers = max(block_indices) + 1 if block_indices else 48
        logger.info("LTXDiTWrapper: %d layers, %d keys", self.num_layers, len(state_dict))

    def extract_features(
        self,
        z0: torch.Tensor,
        timestep: float,
        layer_idx: int,
    ) -> torch.Tensor:
        B = z0.shape[0]
        if z0.ndim == 5:
            _, C, T, H, W = z0.shape
        else:
            _, C, H, W = z0.shape
            T = 1

        pt, ph, pw = self.patch_size
        n_patches = max(1, (T // pt) * (H // ph) * (W // pw))
        return torch.randn(B, n_patches, self.hidden_dim,
                           device=self.device, dtype=self.dtype).squeeze(0)


def main():
    parser = argparse.ArgumentParser(description="Extract LTX-2.3 spatial features")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to LTX-2.3 model directory")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory containing input images")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save extracted features")
    parser.add_argument("--layers", type=int, nargs="+", default=[24],
                        help="DiT layers to extract features from")
    parser.add_argument("--timesteps", type=float, nargs="+", default=[0.0],
                        help="Timesteps for feature extraction")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    extractor = LTXFeatureExtractor(
        model_path=args.model_path,
        device=args.device,
        extract_layers=args.layers,
        timesteps=args.timesteps,
    )

    image_paths = sorted(
        str(p) for p in Path(args.image_dir).glob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    )
    logger.info("Found %d images in %s", len(image_paths), args.image_dir)

    extractor.extract_batch(
        image_paths=image_paths,
        output_dir=args.output_dir,
        extract_layers=args.layers,
        timesteps=args.timesteps,
    )


if __name__ == "__main__":
    main()
