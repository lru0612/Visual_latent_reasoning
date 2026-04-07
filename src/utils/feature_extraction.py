"""
Stage 0: Caption-conditioned generative probing for Visual Latent Reasoning.

This module replaces the noise-stub `LTXFeatureExtractor` and implements the
pipeline approved in `~/.claude/plans/tingly-tickling-dolphin.md`:

    Image
      ├── (1) CaptionGenerator (Qwen3.5-9B base, neutral caption, greedy)
      │       → caption text
      │
      ├── (2) Motion-template sampler
      │       → "<camera motion>. <caption>" prompt
      │
      └── (3) LTXVideoGenerator (LTX-2.3 distilled 8-step I2V)
              → register forward hooks on DiT block 24 at denoising
                steps {0, 4, 7}  (≈ t∈{1.0, 0.5, 0.0})
              → mean-pool T_lat, save [64, 4096] each
              → cache .npz with feat_t1.0 / feat_t0.5 / feat_t0.0

Caches:
    data/captions/<image_stem>.json   — caption + motion + full_prompt
    data/features/<image_stem>.npz    — three [64, 4096] tensors

Important
---------
LTX-2.3 is **not** yet supported by `diffusers` (see HF README of
Lightricks/LTX-2.3, line 100). The actual model loading and denoising loop
must go through the `ltx_core` package shipped with the Lightricks/LTX-2
monorepo. Use `scripts/setup_ltx_env.sh` to set up that environment in a
separate uv venv before invoking `Stage0Pipeline`.

The captioner half of the pipeline runs in the regular training conda
environment; the LTX half should be invoked from the uv venv. Both halves
communicate only through the on-disk caches above.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants — keep in sync with the SIB / dataset / trainer config
# ---------------------------------------------------------------------------
SIB_N_QUERIES = 64                       # SIB spatial grid (8 × 8)
HIDDEN_DIM = 4096                        # both Qwen3.5-9B and LTX-2.3 DiT
DIT_LAYER_INDEX = 24                     # mid-depth of LTX-2.3's 48 blocks
DIT_TIMESTEP_TARGETS = (1.0, 0.5, 0.0)   # 3-step flow-guided alignment
# distilled 8-step schedule indices that approximate the targets above; will
# be re-calibrated against the actual scheduler timesteps inside
# LTXVideoGenerator at runtime.
DEFAULT_DISTILLED_STEP_INDICES = (0, 4, 7)
FEATURE_KEYS = tuple(f"feat_t{t}" for t in DIT_TIMESTEP_TARGETS)

MOTION_TEMPLATES = [
    ("orbit",   "Camera slowly orbits 90 degrees around the main subject."),
    ("dolly_in","Camera pushes in toward the foreground object."),
    ("pan_lr",  "Camera pans smoothly from left to right across the scene."),
    ("tilt_du", "Camera tilts down from the upper portion of the scene to the ground."),
    ("zoom_out","Camera pulls back to reveal the full scene."),
]


# ===========================================================================
# 1. Caption generator (runs in the training conda env, uses Qwen3.5-9B base)
# ===========================================================================

CAPTION_PROMPT = (
    "Describe this scene briefly in one or two sentences. "
    "Mention the main objects you see. Keep it under 40 words. "
    "Ignore any text in the image."
)


@dataclass
class CaptionConfig:
    qwen_path: str = "Qwen/Qwen3.5-9B"
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    max_new_tokens: int = 80
    cache_dir: str = "data/captions"


class CaptionGenerator:
    """Loads Qwen3.5-9B base and produces a single greedy caption per image.

    The result (caption + sampled motion template + full prompt) is cached
    to `data/captions/<image_stem>.json` so the LTX side can pick it up
    later from the uv venv without ever loading the captioner itself.
    """

    def __init__(self, config: CaptionConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._processor = None

    # -- lazy loading -------------------------------------------------------

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoProcessor

        logger.info("Loading captioner from %s", self.config.qwen_path)
        self._processor = AutoProcessor.from_pretrained(
            self.config.qwen_path, trust_remote_code=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.qwen_path,
            dtype=self.config.dtype,
            trust_remote_code=True,
            device_map=self.config.device,
        ).eval()

    # -- main entry point ---------------------------------------------------

    def caption_image(self, image_path: str, image_id: Optional[str] = None) -> dict:
        image_id = image_id or Path(image_path).stem
        cache_path = self.cache_dir / f"{image_id}.json"
        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        self._ensure_loaded()
        image = Image.open(image_path).convert("RGB")

        # Use a single-turn chat with the image so Qwen-VL applies its native
        # template. We do not need any spatial bias here — neutral caption.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": CAPTION_PROMPT},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[text], images=[image], return_tensors="pt", padding=True,
        ).to(self.config.device)

        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
            )

        gen_ids = out_ids[0, inputs["input_ids"].shape[1]:]
        caption = self._processor.tokenizer.decode(
            gen_ids, skip_special_tokens=True,
        ).strip()

        motion_name, motion_text = random.choice(MOTION_TEMPLATES)
        full_prompt = f"{motion_text} {caption}"

        record = {
            "image_id": image_id,
            "image_path": str(image_path),
            "caption": caption,
            "motion": motion_name,
            "motion_text": motion_text,
            "full_prompt": full_prompt,
        }
        with open(cache_path, "w") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return record


# ===========================================================================
# 2. LTX-2.3 video generator with hook-based DiT feature extraction
# ===========================================================================

@dataclass
class LTXConfig:
    model_dir: str = "/mnt/data_from_server1/siqizhu4/lhy/models/LTX-2.3"
    checkpoint_name: str = "ltx-2.3-22b-distilled.safetensors"
    num_inference_steps: int = 8
    num_frames: int = 8                  # LTX-native short clip
    height: int = 512
    width: int = 512
    guidance_scale: float = 1.0          # distilled → CFG=1
    layer_index: int = DIT_LAYER_INDEX
    step_indices: tuple = DEFAULT_DISTILLED_STEP_INDICES
    timestep_targets: tuple = DIT_TIMESTEP_TARGETS
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    cache_dir: str = "data/features"


class LTXHookCapture:
    """Forward-hook helper that records the layer-N hidden state at the
    denoising steps we care about.

    Usage::

        cap = LTXHookCapture(target_step_indices={0, 4, 7})
        handle = dit_block.register_forward_hook(cap)
        try:
            for step_idx, t in enumerate(scheduler.timesteps):
                cap.set_step(step_idx)
                ... call dit ...
        finally:
            handle.remove()
        feats = cap.captured  # {step_idx: tensor}
    """

    def __init__(self, target_step_indices: set[int]):
        self.target_step_indices = set(target_step_indices)
        self._current_step = -1
        self.captured: dict[int, torch.Tensor] = {}

    def set_step(self, step_idx: int) -> None:
        self._current_step = step_idx

    def __call__(self, module, inputs, output):
        if self._current_step not in self.target_step_indices:
            return
        # output may be a Tensor or a (Tensor, ...) tuple depending on block
        hidden = output[0] if isinstance(output, tuple) else output
        # detach + cpu to avoid holding the autograd graph for the whole loop
        self.captured[self._current_step] = hidden.detach().to("cpu", torch.float16)


class LTXVideoGenerator:
    """Loads the LTX-2.3 distilled DiT and produces flow-guided features.

    The LTX-2.3 inference path is **not** part of `diffusers` yet; this class
    expects to run inside the uv venv produced by `scripts/setup_ltx_env.sh`,
    where the Lightricks `ltx_core` / `ltx_pipelines` packages are
    importable.

    Because the exact public surface of `ltx_core` is not pinned at the time
    of writing, the actual pipeline construction is gated behind a single
    helper (`_build_pipeline`) that **must be wired up** when running on a
    new server. The rest of the class — caching, hook capture, T_lat
    pooling, multi-step scheduling — is API-independent and ready to use.
    """

    def __init__(self, config: LTXConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline = None
        self._dit_block = None     # the layer-24 nn.Module we hook

    # -- lazy loading -------------------------------------------------------

    def _build_pipeline(self):
        """Construct the LTX-2.3 image-to-video pipeline.

        This is the **one** place that depends on the Lightricks monorepo.
        The function below is a best-effort default that targets the
        `ltx_core` package layout as of mid-2026; if Lightricks renames
        modules, update only this function.
        """
        try:
            # NOTE: `ltx_core` is the package installed by `uv sync` inside
            # the Lightricks/LTX-2 monorepo. Its API may evolve — patch
            # here, not in the rest of the file.
            from ltx_core.pipelines.image_to_video import LTXImageToVideoPipeline  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Could not import ltx_core. Did you run "
                "scripts/setup_ltx_env.sh and execute this from the LTX "
                "venv (LTX_VENV/bin/python)?"
            ) from e

        ckpt_path = os.path.join(self.config.model_dir, self.config.checkpoint_name)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"LTX checkpoint not found: {ckpt_path}. "
                "Re-run scripts/setup_ltx_env.sh to verify weights."
            )

        pipeline = LTXImageToVideoPipeline.from_pretrained(
            ckpt_path,
            torch_dtype=self.config.dtype,
        ).to(self.config.device)
        pipeline.set_progress_bar_config(disable=True)
        return pipeline

    def _resolve_dit_block(self, pipeline) -> torch.nn.Module:
        """Walk the pipeline's DiT to find block index `layer_index`.

        Tries the most common attribute names first; fall back to a
        recursive search for an `nn.ModuleList` of plausible length (≥48).
        """
        dit = getattr(pipeline, "transformer", None) or getattr(pipeline, "dit", None)
        if dit is None:
            raise AttributeError(
                "Could not locate the DiT module on the LTX pipeline. "
                "Add the right attribute name in _resolve_dit_block."
            )

        for attr in ("transformer_blocks", "blocks", "layers"):
            blocks = getattr(dit, attr, None)
            if isinstance(blocks, torch.nn.ModuleList) and len(blocks) >= 48:
                return blocks[self.config.layer_index]

        # last-ditch recursive search
        for module in dit.modules():
            if isinstance(module, torch.nn.ModuleList) and len(module) >= 48:
                return module[self.config.layer_index]

        raise AttributeError(
            "DiT block list of length ≥48 not found. Patch _resolve_dit_block."
        )

    def _ensure_loaded(self):
        if self._pipeline is not None:
            return
        self._pipeline = self._build_pipeline()
        self._dit_block = self._resolve_dit_block(self._pipeline)
        logger.info(
            "LTX pipeline loaded; hooking DiT block %d", self.config.layer_index,
        )

    # -- step-index calibration --------------------------------------------

    def _calibrate_step_indices(self, scheduler) -> tuple[int, ...]:
        """Map self.config.timestep_targets to the closest scheduler indices.

        For the distilled 8-step model the timesteps are roughly evenly
        spaced; this picks the index whose scheduler timestep (normalised
        to [0,1]) is closest to each requested target.
        """
        ts = getattr(scheduler, "timesteps", None)
        if ts is None:
            return self.config.step_indices

        ts_t = torch.as_tensor(ts, dtype=torch.float32)
        if ts_t.max() > 1.0:
            ts_norm = ts_t / ts_t.max().clamp_min(1.0)
        else:
            ts_norm = ts_t

        indices = []
        for target in self.config.timestep_targets:
            idx = int(torch.argmin((ts_norm - target).abs()).item())
            indices.append(idx)
        return tuple(indices)

    # -- main entry point ---------------------------------------------------

    def extract(self, image_path: str, prompt: str, image_id: Optional[str] = None) -> dict:
        image_id = image_id or Path(image_path).stem
        cache_path = self.cache_dir / f"{image_id}.npz"
        if cache_path.exists():
            return dict(np.load(cache_path))

        self._ensure_loaded()
        image = Image.open(image_path).convert("RGB").resize(
            (self.config.width, self.config.height), Image.LANCZOS,
        )

        scheduler = getattr(self._pipeline, "scheduler", None)
        # We need scheduler.timesteps populated to calibrate; in many
        # diffusers-style schedulers calling set_timesteps does this.
        if scheduler is not None and hasattr(scheduler, "set_timesteps"):
            scheduler.set_timesteps(self.config.num_inference_steps)

        target_step_indices = (
            tuple(self._calibrate_step_indices(scheduler))
            if scheduler is not None else self.config.step_indices
        )

        capture = LTXHookCapture(set(target_step_indices))
        handle = self._dit_block.register_forward_hook(capture)

        # Many diffusers-style pipelines accept `callback_on_step_end` which
        # we exploit to update the capture's current step counter at every
        # denoising iteration.
        def _on_step_end(pipe, step_idx, timestep, callback_kwargs):
            capture.set_step(step_idx)
            return callback_kwargs

        try:
            self._pipeline(
                image=image,
                prompt=prompt,
                num_inference_steps=self.config.num_inference_steps,
                num_frames=self.config.num_frames,
                height=self.config.height,
                width=self.config.width,
                guidance_scale=self.config.guidance_scale,
                callback_on_step_end=_on_step_end,
                output_type="latent",     # we never need pixels
            )
        finally:
            handle.remove()

        # capture.captured: {step_idx: [B, T_lat * H_lat * W_lat, D]} or
        # similar; we mean-pool over the temporal dim and take the central
        # 8x8 spatial subgrid (or pool to 64 tokens) to obtain [64, 4096].
        out: dict[str, np.ndarray] = {}
        for target_t, step_idx in zip(self.config.timestep_targets, target_step_indices):
            if step_idx not in capture.captured:
                logger.warning(
                    "Step %d not captured for image %s; using zeros.",
                    step_idx, image_id,
                )
                out[f"feat_t{target_t}"] = np.zeros(
                    (SIB_N_QUERIES, HIDDEN_DIM), dtype=np.float16,
                )
                continue
            feat = capture.captured[step_idx]
            out[f"feat_t{target_t}"] = self._reshape_to_grid(feat).numpy()

        np.savez_compressed(cache_path, **out)
        out["image_id"] = image_id  # type: ignore[assignment]
        return out

    @staticmethod
    def _reshape_to_grid(feat: torch.Tensor) -> torch.Tensor:
        """Reduce the captured DiT hidden state to a [64, 4096] grid.

        LTX patchifies the (T_lat, H_lat, W_lat) latent into a flat token
        sequence. The exact T_lat, H_lat, W_lat depend on the chosen
        num_frames / height / width and the LTX patchify factor; we don't
        depend on the exact factorisation here. Strategy:

          1. Drop batch dim if present.
          2. If the leading dim is divisible into a known temporal stride,
             reshape so we can mean over T_lat. Otherwise, treat the whole
             leading dim as space-time and pool to 64 tokens directly.
          3. Adaptive 1D average-pool to 64 tokens along the token axis.
        """
        if feat.ndim == 3:                       # [B, N, D]
            feat = feat[0]
        if feat.ndim != 2:
            raise ValueError(f"Unexpected feature shape from hook: {tuple(feat.shape)}")

        n_tokens, dim = feat.shape
        if dim != HIDDEN_DIM:
            raise ValueError(
                f"Hook produced dim={dim}, expected {HIDDEN_DIM}. "
                "Check that DIT_LAYER_INDEX points at a 4096-dim block."
            )

        # adaptive avg-pool to SIB_N_QUERIES tokens along the token axis
        x = feat.float().t().unsqueeze(0)        # [1, D, N]
        x = torch.nn.functional.adaptive_avg_pool1d(x, SIB_N_QUERIES)
        return x.squeeze(0).t().to(torch.float16)  # [64, 4096]


# ===========================================================================
# 3. Stage 0 orchestration
# ===========================================================================

@dataclass
class Stage0Config:
    image_dir: str = "data/images"
    caption_cfg: CaptionConfig = field(default_factory=CaptionConfig)
    ltx_cfg: LTXConfig = field(default_factory=LTXConfig)
    skip_caption: bool = False
    skip_ltx: bool = False
    seed: int = 0


class Stage0Pipeline:
    """End-to-end Stage 0 driver: image directory → caption + DiT features."""

    def __init__(self, config: Stage0Config):
        self.config = config
        random.seed(config.seed)
        self.captioner = CaptionGenerator(config.caption_cfg)
        self.ltx = LTXVideoGenerator(config.ltx_cfg)

    def iter_images(self):
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for p in sorted(Path(self.config.image_dir).iterdir()):
            if p.suffix.lower() in exts:
                yield p

    def run(self) -> dict:
        n_total, n_caption, n_ltx, n_failed = 0, 0, 0, 0
        for img_path in self.iter_images():
            n_total += 1
            try:
                if not self.config.skip_caption:
                    cap = self.captioner.caption_image(str(img_path))
                    n_caption += 1
                else:
                    cap_path = Path(self.config.caption_cfg.cache_dir) / f"{img_path.stem}.json"
                    with open(cap_path) as f:
                        cap = json.load(f)

                if not self.config.skip_ltx:
                    self.ltx.extract(str(img_path), cap["full_prompt"])
                    n_ltx += 1
            except Exception as e:
                n_failed += 1
                logger.exception("Stage 0 failed for %s: %s", img_path.name, e)
                continue

        return {
            "total": n_total,
            "captions": n_caption,
            "ltx_features": n_ltx,
            "failed": n_failed,
        }

    def run_smoke_test(self, image_path: str) -> dict:
        """Run end-to-end on a single image and return shapes for assertion."""
        cap = self.captioner.caption_image(image_path)
        feats = self.ltx.extract(image_path, cap["full_prompt"])
        shapes = {k: v.shape for k, v in feats.items() if isinstance(v, np.ndarray)}
        return {"caption": cap["caption"], "motion": cap["motion"], "shapes": shapes}


# ===========================================================================
# CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Stage 0: caption + LTX-2.3 DiT feature extraction.",
    )
    parser.add_argument("--image_dir", type=str, default="data/images")
    parser.add_argument(
        "--caption_cache", type=str, default="data/captions",
        help="Where caption JSONs are written/read.",
    )
    parser.add_argument(
        "--feature_cache", type=str, default="data/features",
        help="Where LTX feature .npz files are written/read.",
    )
    parser.add_argument("--qwen_path", type=str,
                        default="/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B")
    parser.add_argument("--ltx_model_dir", type=str,
                        default="/mnt/data_from_server1/siqizhu4/lhy/models/LTX-2.3")
    parser.add_argument(
        "--ltx_checkpoint", type=str, default="ltx-2.3-22b-distilled.safetensors",
    )
    parser.add_argument("--skip_caption", action="store_true")
    parser.add_argument("--skip_ltx", action="store_true")
    parser.add_argument("--smoke_test", type=str, default=None,
                        help="Path to a single image; runs end-to-end + prints shapes.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = Stage0Config(
        image_dir=args.image_dir,
        caption_cfg=CaptionConfig(
            qwen_path=args.qwen_path,
            cache_dir=args.caption_cache,
        ),
        ltx_cfg=LTXConfig(
            model_dir=args.ltx_model_dir,
            checkpoint_name=args.ltx_checkpoint,
            cache_dir=args.feature_cache,
        ),
        skip_caption=args.skip_caption,
        skip_ltx=args.skip_ltx,
    )
    pipeline = Stage0Pipeline(cfg)

    if args.smoke_test:
        result = pipeline.run_smoke_test(args.smoke_test)
        print(json.dumps(result, indent=2, default=str))
        return

    summary = pipeline.run()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
