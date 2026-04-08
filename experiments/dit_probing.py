"""
DiT Feature Probing on COMFORT Dataset

Tests whether video DiT intermediate features encode allocentric 3D spatial
information that VLMs lack. Uses Wan2.2-TI2V-5B in I2V mode.

Key hypothesis:
  - VLM accuracy flips 0%<->100% with 180-degree camera rotation (2D only)
  - If DiT features encode 3D spatial structure, a linear probe trained on
    front-view (0 deg) features should generalize to rear-view (180 deg)

Usage:
    # Step 1: Extract DiT features from COMFORT scenes
    python experiments/dit_probing.py extract \
        --checkpoint-dir /shared/nas2/jingwen/models/Wan2.2-TI2V-5B \
        --wan-repo /shared/nas2/jingwen/models/Wan2.2 \
        --comfort-root /shared/nas2/jingwen/data/COMFORT \
        --output-dir outputs/dit_probing \
        --max-scenes 5

    # Step 2: Probe analysis + visualization
    python experiments/dit_probing.py analyze --output-dir outputs/dit_probing

    # Step 3: Feature stability analysis (cosine sim across angles)
    python experiments/dit_probing.py stability --output-dir outputs/dit_probing
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COMFORT data loading
# ---------------------------------------------------------------------------

SCENE_DIRS = [
    "comfort_ball",
    "comfort_car_ref_facing_left",
    "comfort_car_ref_facing_right",
]

RELATIONS = ["behind", "infrontof", "totheleft", "totheright"]

RELATION_PAIRS = {
    "lateral": ("totheleft", "totheright"),
    "depth":   ("infrontof", "behind"),
}


def load_comfort_scenes(comfort_root: str) -> list[dict]:
    """Walk COMFORT directory and return list of scene metadata dicts."""
    scenes = []
    for scene_dir in SCENE_DIRS:
        scene_type_path = os.path.join(comfort_root, scene_dir)
        if not os.path.isdir(scene_type_path):
            continue
        for relation in RELATIONS:
            rel_path = os.path.join(scene_type_path, relation)
            if not os.path.isdir(rel_path):
                continue
            for variation in sorted(os.listdir(rel_path)):
                var_path = os.path.join(rel_path, variation)
                config_path = os.path.join(var_path, "config.json")
                if not os.path.isfile(config_path):
                    continue
                with open(config_path) as f:
                    config = json.load(f)
                scenes.append({
                    "scene_type": scene_dir,
                    "relation": relation,
                    "variation": variation,
                    "img_dir": var_path,
                    "config": config,
                    "mapping": config["mapping"],
                })
    return scenes


# ---------------------------------------------------------------------------
# Hook capture
# ---------------------------------------------------------------------------

class DiTHookCapture:
    """Forward-hook helper that records hidden states from WanAttentionBlock."""

    def __init__(self, target_steps: set[int]):
        self.target_steps = target_steps
        self._current_step = -1
        self._enabled = True
        self._handles: list = []
        self.captured: dict[tuple[int, int], torch.Tensor] = {}

    def set_step(self, step_idx: int):
        self._current_step = step_idx

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def register(self, blocks: torch.nn.ModuleList, layer_indices: list[int]):
        for layer_idx in layer_indices:
            if layer_idx >= len(blocks):
                logger.warning("Layer %d >= block count %d, skipping.", layer_idx, len(blocks))
                continue

            def make_hook(li):
                def hook_fn(module, inputs, output):
                    if not self._enabled:
                        return
                    if self._current_step not in self.target_steps:
                        return
                    # WanAttentionBlock.forward returns a single tensor [B, seq_len, dim]
                    hidden = output
                    self.captured[(li, self._current_step)] = (
                        hidden.detach().cpu().to(torch.float32)
                    )
                return hook_fn

            handle = blocks[layer_idx].register_forward_hook(make_hook(layer_idx))
            self._handles.append(handle)
        return self._handles

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def clear(self):
        self.captured.clear()


# ---------------------------------------------------------------------------
# Wan2.2 feature extraction
# ---------------------------------------------------------------------------

def compute_layer_indices(num_blocks: int, fractions: list[float] | None = None) -> list[int]:
    if fractions is None:
        fractions = [0.25, 0.50, 0.75]
    return sorted(set(int(f * (num_blocks - 1)) for f in fractions))


def pool_features(feat: torch.Tensor, seq_len: int = 0) -> torch.Tensor:
    """Reduce [B, N_tokens, D] to [D] via mean pooling.

    If seq_len > 0, only pool over the first seq_len tokens (valid tokens,
    excluding padding).
    """
    if feat.ndim == 3:
        feat = feat[0]  # drop batch dim
    if seq_len > 0:
        feat = feat[:seq_len]
    return feat.float().mean(dim=0)


def _lazy_import_wan(wan_repo: str):
    """Import Wan2.2 modules without triggering wan/__init__.py.

    The top-level wan/__init__.py eagerly imports speech2video (needs librosa,
    decord) and other pipelines we don't need. We bypass it by registering a
    bare wan package in sys.modules first.
    """
    import types as _types

    if 'wan' not in sys.modules or not hasattr(sys.modules['wan'], '__path__'):
        wan_pkg = _types.ModuleType('wan')
        wan_pkg.__path__ = [os.path.join(wan_repo, 'wan')]
        wan_pkg.__package__ = 'wan'
        wan_pkg.__file__ = os.path.join(wan_repo, 'wan', '__init__.py')
        sys.modules['wan'] = wan_pkg

    if wan_repo not in sys.path:
        sys.path.insert(0, wan_repo)

    # Patch flash_attention -> SDPA fallback if flash_attn not installed
    import wan.modules.attention as wan_attn
    if not wan_attn.FLASH_ATTN_2_AVAILABLE and not wan_attn.FLASH_ATTN_3_AVAILABLE:
        logger.info("flash_attn not found, using SDPA fallback")
        wan_attn.flash_attention = wan_attn.attention
        # Also patch the reference in model.py (from .attention import flash_attention
        # creates a separate binding that needs updating)
        import wan.modules.model as wan_model
        wan_model.flash_attention = wan_attn.attention


def setup_wan(checkpoint_dir: str, wan_repo: str, device_id: int = 0):
    """Load Wan2.2-TI2V-5B using native code.

    Returns (pipeline, model_blocks, num_blocks).
    """
    _lazy_import_wan(wan_repo)

    from wan.configs.wan_ti2v_5B import ti2v_5B as config
    from wan.textimage2video import WanTI2V

    pipeline = WanTI2V(
        config=config,
        checkpoint_dir=checkpoint_dir,
        device_id=device_id,
        rank=0,
        t5_cpu=True,      # keep T5 on CPU, move to GPU only when encoding
        init_on_cpu=True,  # load DiT on CPU first
    )

    blocks = pipeline.model.blocks
    num_blocks = len(blocks)
    logger.info("Wan2.2-TI2V-5B loaded: %d blocks, dim=%d", num_blocks, pipeline.model.dim)
    return pipeline, blocks, num_blocks


def extract_features_single_image(
    pipeline,
    blocks: torch.nn.ModuleList,
    layer_indices: list[int],
    image: Image.Image,
    prompt: str,
    num_steps: int = 8,
    target_step_indices: set[int] | None = None,
    frame_num: int = 9,
) -> dict[str, np.ndarray]:
    """Extract DiT features from one image via Wan2.2 I2V pipeline with hooks.

    Runs a shortened denoising loop (num_steps steps) and captures hidden states
    at specified layers and timesteps.

    Only runs the conditional forward pass (no CFG) for efficiency, since we
    only need the representation quality, not the generated video.

    Returns dict mapping "layer{L}_step{S}" -> numpy array of shape [hidden_dim].
    """
    import torchvision.transforms.functional as TF
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from wan.utils.utils import best_output_size, masks_like

    device = pipeline.device
    config = pipeline.config

    if target_step_indices is None:
        # Default: first step, middle step, last step
        target_step_indices = {0, num_steps // 2, num_steps - 1}

    # --- Prepare image (same as WanTI2V.i2v) ---
    ih, iw = image.height, image.width
    dh = config.patch_size[1] * config.vae_stride[1]
    dw = config.patch_size[2] * config.vae_stride[2]
    max_area = 704 * 1280
    ow, oh = best_output_size(iw, ih, dw, dh, max_area)

    scale = max(ow / iw, oh / ih)
    img_resized = image.resize((round(iw * scale), round(ih * scale)), Image.LANCZOS)
    x1 = (img_resized.width - ow) // 2
    y1 = (img_resized.height - oh) // 2
    img_cropped = img_resized.crop((x1, y1, x1 + ow, y1 + oh))

    img_tensor = TF.to_tensor(img_cropped).sub_(0.5).div_(0.5).to(device).unsqueeze(1)

    F_frames = frame_num
    seq_len = ((F_frames - 1) // config.vae_stride[0] + 1) * (
        oh // config.vae_stride[1]) * (ow // config.vae_stride[2]) // (
            config.patch_size[1] * config.patch_size[2])

    # --- Encode text (on CPU, then move) ---
    context = pipeline.text_encoder([prompt], torch.device('cpu'))
    context = [t.to(device) for t in context]

    # --- VAE encode image ---
    z = pipeline.vae.encode([img_tensor])

    # --- Create noise ---
    seed_g = torch.Generator(device=device)
    seed_g.manual_seed(42)
    noise = torch.randn(
        pipeline.vae.model.z_dim,
        (F_frames - 1) // config.vae_stride[0] + 1,
        oh // config.vae_stride[1],
        ow // config.vae_stride[2],
        dtype=torch.float32,
        generator=seed_g,
        device=device,
    )

    # --- Set up hooks ---
    capture = DiTHookCapture(target_step_indices)
    capture.register(blocks, layer_indices)

    try:
        with (
            torch.amp.autocast('cuda', dtype=config.param_dtype),
            torch.no_grad(),
        ):
            # Set up scheduler
            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=config.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            scheduler.set_timesteps(num_steps, device=device, shift=config.sample_shift)
            timesteps = scheduler.timesteps

            # Prepare latent: first frame = image, rest = noise
            latent = noise
            mask1, mask2 = masks_like([noise], zero=True)
            latent = (1.0 - mask2[0]) * z[0] + mask2[0] * latent

            arg_c = {'context': [context[0]], 'seq_len': seq_len}

            # Move model to GPU if not already there
            if next(pipeline.model.parameters()).device != device:
                pipeline.model.to(device)
                torch.cuda.empty_cache()

            # Denoising loop (conditional only, no CFG)
            for step_idx, t in enumerate(timesteps):
                capture.set_step(step_idx)

                latent_input = [latent.to(device)]
                timestep = torch.stack([t]).to(device)

                # Build per-token timesteps (same as WanTI2V.i2v)
                temp_ts = (mask2[0][0][:, ::2, ::2] * timestep).flatten()
                temp_ts = torch.cat([
                    temp_ts,
                    temp_ts.new_ones(seq_len - temp_ts.size(0)) * timestep,
                ])
                timestep_expanded = temp_ts.unsqueeze(0)

                noise_pred = pipeline.model(
                    latent_input, t=timestep_expanded, **arg_c
                )[0]

                # Scheduler step
                temp_x0 = scheduler.step(
                    noise_pred.unsqueeze(0),
                    t,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=seed_g,
                )[0]
                latent = temp_x0.squeeze(0)
                latent = (1.0 - mask2[0]) * z[0] + mask2[0] * latent

            # Keep model on GPU for next image (no offloading)

    finally:
        capture.remove_hooks()

    # Pool and return
    features = {}
    for (layer_idx, step_idx), feat_tensor in capture.captured.items():
        key = f"layer{layer_idx}_step{step_idx}"
        features[key] = pool_features(feat_tensor, seq_len=seq_len).numpy()

    capture.clear()
    return features


# ---------------------------------------------------------------------------
# Step 1: Extract features for all COMFORT frames
# ---------------------------------------------------------------------------

def run_extract(
    checkpoint_dir: str,
    wan_repo: str,
    comfort_root: str,
    output_dir: str,
    prompt: str = "A static camera observes the scene.",
    num_steps: int = 8,
    layer_fractions: list[float] | None = None,
    frame_num: int = 9,
    max_scenes: int | None = None,
    device_id: int = 0,
):
    os.makedirs(output_dir, exist_ok=True)

    scenes = load_comfort_scenes(comfort_root)
    print(f"Found {len(scenes)} COMFORT scenes.")
    if max_scenes:
        scenes = scenes[:max_scenes]
        print(f"Limiting to {max_scenes} scenes.")

    print(f"Loading Wan2.2-TI2V-5B from {checkpoint_dir} ...")
    pipeline, blocks, num_blocks = setup_wan(checkpoint_dir, wan_repo, device_id)
    print("Pipeline loaded.")

    layer_indices = compute_layer_indices(num_blocks, layer_fractions)
    print(f"DiT has {num_blocks} blocks. Hooking layers: {layer_indices}")

    # Target steps: first, middle, last
    target_step_indices = {0, num_steps // 2, num_steps - 1}
    print(f"Denoising steps: {num_steps}, hooking at steps: {sorted(target_step_indices)}")

    config = {
        "checkpoint_dir": checkpoint_dir,
        "num_blocks": num_blocks,
        "layer_indices": layer_indices,
        "target_step_indices": sorted(target_step_indices),
        "num_steps": num_steps,
        "frame_num": frame_num,
        "prompt": prompt,
    }
    with open(os.path.join(output_dir, "extraction_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    for scene in tqdm(scenes, desc="Scenes"):
        scene_id = f"{scene['scene_type']}__{scene['relation']}__{scene['variation']}"
        save_path = os.path.join(output_dir, f"features_{scene_id}.npz")

        if os.path.exists(save_path):
            continue

        mapping = scene["mapping"]
        scene_features = {}
        angles = {}

        for fname, angle in sorted(mapping.items(), key=lambda x: x[1]):
            img_path = os.path.join(scene["img_dir"], fname)
            if not os.path.isfile(img_path):
                continue

            try:
                image = Image.open(img_path).convert("RGB")
                feats = extract_features_single_image(
                    pipeline=pipeline,
                    blocks=blocks,
                    layer_indices=layer_indices,
                    image=image,
                    prompt=prompt,
                    num_steps=num_steps,
                    target_step_indices=target_step_indices,
                    frame_num=frame_num,
                )
                for key, arr in feats.items():
                    scene_features[f"{fname}__{key}"] = arr
                angles[fname] = angle

            except Exception as e:
                logger.warning("Failed on %s/%s: %s", scene_id, fname, e)
                import traceback
                traceback.print_exc()
                continue

        if scene_features:
            np.savez_compressed(
                save_path,
                **scene_features,
                _angles=json.dumps(angles),
                _relation=scene["relation"],
                _scene_type=scene["scene_type"],
                _variation=scene["variation"],
            )

    print(f"\nFeatures saved to {output_dir}/")


# ---------------------------------------------------------------------------
# Step 2: Probe analysis
# ---------------------------------------------------------------------------

def load_features(output_dir: str) -> list[dict]:
    results = []
    feature_files = sorted(Path(output_dir).glob("features_*.npz"))
    print(f"Loading {len(feature_files)} feature files ...")

    for fpath in feature_files:
        data = dict(np.load(fpath, allow_pickle=True))

        relation = str(data.pop("_relation"))
        scene_type = str(data.pop("_scene_type"))
        variation = str(data.pop("_variation"))
        angles = json.loads(str(data.pop("_angles")))

        features_by_frame: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        for compound_key, arr in data.items():
            parts = compound_key.split("__", 1)
            if len(parts) == 2:
                frame_name, feat_key = parts
                features_by_frame[frame_name][feat_key] = arr

        results.append({
            "relation": relation,
            "scene_type": scene_type,
            "variation": variation,
            "angles": angles,
            "features": dict(features_by_frame),
        })

    return results


def run_analyze(output_dir: str, cv_folds: int = 5):
    """Linear probing: train on 0-degree features, evaluate per-angle."""
    scenes = load_features(output_dir)
    if not scenes:
        print("No feature files found. Run `extract` first.")
        return

    sample_scene = scenes[0]
    sample_frame = list(sample_scene["features"].values())[0]
    feature_keys = sorted(sample_frame.keys())
    hidden_dim = sample_frame[feature_keys[0]].shape[0]
    print(f"Feature keys: {feature_keys}")
    print(f"Hidden dim: {hidden_dim}")

    all_angles = set()
    for s in scenes:
        all_angles.update(int(float(a)) for a in s["angles"].values())
    all_angles = sorted(all_angles)
    print(f"Angles: {min(all_angles)} to {max(all_angles)}, {len(all_angles)} unique")

    results = {}

    for feat_key in feature_keys:
        print(f"\n{'='*60}")
        print(f"Feature: {feat_key}")
        print(f"{'='*60}")

        for axis_name, (rel_pos, rel_neg) in RELATION_PAIRS.items():
            print(f"\n--- Axis: {axis_name} ({rel_pos} vs {rel_neg}) ---")

            pos_by_angle = defaultdict(list)
            neg_by_angle = defaultdict(list)

            for s in scenes:
                if s["relation"] not in (rel_pos, rel_neg):
                    continue
                is_positive = (s["relation"] == rel_pos)

                for fname, angle_val in s["angles"].items():
                    angle = int(float(angle_val))
                    if fname not in s["features"] or feat_key not in s["features"][fname]:
                        continue
                    vec = s["features"][fname][feat_key]
                    if is_positive:
                        pos_by_angle[angle].append(vec)
                    else:
                        neg_by_angle[angle].append(vec)

            n_pos_0 = len(pos_by_angle.get(0, []))
            n_neg_0 = len(neg_by_angle.get(0, []))
            print(f"  Samples at 0 deg: {n_pos_0} positive, {n_neg_0} negative")

            if n_pos_0 < 3 or n_neg_0 < 3:
                print("  [skip] Not enough samples at 0 degrees.")
                continue

            # Train on 0-degree, evaluate per-angle
            X_train = np.concatenate([
                np.stack(pos_by_angle[0]),
                np.stack(neg_by_angle[0]),
            ])
            y_train = np.array([1] * n_pos_0 + [0] * n_neg_0)

            pipe = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=1000, random_state=42),
            )
            cv_acc_0 = cross_val_score(
                pipe, X_train, y_train,
                cv=min(cv_folds, min(n_pos_0, n_neg_0)),
                scoring="accuracy",
            ).mean()
            print(f"  CV accuracy at 0 deg: {cv_acc_0:.3f}")

            pipe.fit(X_train, y_train)

            acc_by_angle = {}
            for angle in all_angles:
                pos = pos_by_angle.get(angle, [])
                neg = neg_by_angle.get(angle, [])
                if not pos or not neg:
                    continue
                X_test = np.concatenate([np.stack(pos), np.stack(neg)])
                y_test = np.array([1] * len(pos) + [0] * len(neg))
                pred = pipe.predict(X_test)
                acc = (pred == y_test).mean()
                acc_by_angle[angle] = float(acc)

            # All-angle CV
            all_X = np.concatenate([
                np.stack([v for vecs in pos_by_angle.values() for v in vecs]),
                np.stack([v for vecs in neg_by_angle.values() for v in vecs]),
            ])
            n_all_pos = sum(len(v) for v in pos_by_angle.values())
            n_all_neg = sum(len(v) for v in neg_by_angle.values())
            y_all = np.array([1] * n_all_pos + [0] * n_all_neg)
            pipe_all = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=1000, random_state=42),
            )
            cv_acc_all = cross_val_score(
                pipe_all, all_X, y_all,
                cv=min(cv_folds, min(n_all_pos, n_all_neg)),
                scoring="accuracy",
            ).mean()
            print(f"  CV accuracy (all angles): {cv_acc_all:.3f}")

            print(f"\n  {'Angle':>6} | {'Acc':>6} | {'N':>4}")
            print(f"  {'-'*6}-+-{'-'*6}-+-{'-'*4}")
            for angle in sorted(acc_by_angle.keys()):
                n = len(pos_by_angle.get(angle, [])) + len(neg_by_angle.get(angle, []))
                print(f"  {angle:>6} | {acc_by_angle[angle]:>5.1%} | {n:>4}")

            result_key = f"{feat_key}__{axis_name}"
            results[result_key] = {
                "feature_key": feat_key,
                "axis": axis_name,
                "rel_pos": rel_pos,
                "rel_neg": rel_neg,
                "cv_acc_0deg": float(cv_acc_0),
                "cv_acc_all": float(cv_acc_all),
                "acc_by_angle": acc_by_angle,
                "n_pos_0deg": n_pos_0,
                "n_neg_0deg": n_neg_0,
            }

    json_path = os.path.join(output_dir, "probe_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {json_path}")

    _plot_accuracy_vs_angle(results, output_dir)


def _plot_accuracy_vs_angle(results: dict, output_dir: str):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    by_axis = defaultdict(list)
    for key, data in results.items():
        by_axis[data["axis"]].append(data)

    n_axes = len(by_axis)
    if n_axes == 0:
        return

    fig = make_subplots(
        rows=1, cols=n_axes,
        subplot_titles=[
            f"{axis} ({RELATION_PAIRS[axis][0]} vs {RELATION_PAIRS[axis][1]})"
            for axis in by_axis.keys()
        ],
        shared_yaxes=True,
    )

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for col_idx, (axis, entries) in enumerate(by_axis.items(), 1):
        for i, entry in enumerate(entries):
            angles = sorted(entry["acc_by_angle"].keys(), key=lambda x: int(x))
            accs = [entry["acc_by_angle"][a] * 100 for a in angles]
            angles_int = [int(a) for a in angles]

            fig.add_trace(
                go.Scatter(
                    x=angles_int, y=accs,
                    mode="lines+markers",
                    name=entry["feature_key"],
                    line=dict(color=colors[i % len(colors)], width=2),
                    marker=dict(size=4),
                    legendgroup=entry["feature_key"],
                    showlegend=(col_idx == 1),
                ),
                row=1, col=col_idx,
            )

        fig.add_hline(y=50, line_dash="dash", line_color="gray", row=1, col=col_idx)

    fig.update_layout(
        title="DiT Feature Probing: Accuracy vs Camera Angle (COMFORT)<br>"
              "<sub>Train probe on 0-degree features, evaluate at all angles. "
              "Flat curve = 3D understanding, V-shape = 2D only.</sub>",
        yaxis=dict(title="Probe Accuracy (%)", range=[0, 105]),
        xaxis=dict(title="Camera Angle (degrees)"),
        template="plotly_white",
        width=500 * n_axes,
        height=500,
    )
    for col_idx in range(1, n_axes + 1):
        fig.update_xaxes(tickmode="linear", tick0=-180, dtick=30, row=1, col=col_idx)

    html_path = os.path.join(output_dir, "dit_probing_accuracy_vs_angle.html")
    fig.write_html(html_path)
    print(f"\nPlot saved to {html_path}")


# ---------------------------------------------------------------------------
# Step 3: Feature stability analysis
# ---------------------------------------------------------------------------

def run_stability(output_dir: str):
    """Cosine similarity between 0-degree feature and all other angles."""
    scenes = load_features(output_dir)
    if not scenes:
        print("No feature files found. Run `extract` first.")
        return

    sample_frame = list(scenes[0]["features"].values())[0]
    feature_keys = sorted(sample_frame.keys())

    results = {}

    for feat_key in feature_keys:
        print(f"\nStability: {feat_key}")

        sim_by_offset = defaultdict(list)

        for s in scenes:
            ref_frame = None
            for fname, angle in s["angles"].items():
                if int(float(angle)) == 0:
                    ref_frame = fname
                    break

            if ref_frame is None or ref_frame not in s["features"]:
                continue
            if feat_key not in s["features"][ref_frame]:
                continue

            ref_vec = s["features"][ref_frame][feat_key]
            ref_norm = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

            for fname, angle in s["angles"].items():
                if fname not in s["features"] or feat_key not in s["features"][fname]:
                    continue
                vec = s["features"][fname][feat_key]
                vec_norm = vec / (np.linalg.norm(vec) + 1e-8)
                sim_by_offset[int(float(angle))].append(float(np.dot(ref_norm, vec_norm)))

        offsets = sorted(sim_by_offset.keys())
        mean_sims = {o: float(np.mean(sim_by_offset[o])) for o in offsets}
        std_sims = {o: float(np.std(sim_by_offset[o])) for o in offsets}

        print(f"  {'Angle':>6} | {'Cos sim':>8} | {'Std':>6}")
        print(f"  {'-'*6}-+-{'-'*8}-+-{'-'*6}")
        for o in offsets:
            print(f"  {o:>6} | {mean_sims[o]:>7.4f} | {std_sims[o]:>.4f}")

        results[feat_key] = {
            "mean_similarity": mean_sims,
            "std_similarity": std_sims,
        }

    json_path = os.path.join(output_dir, "stability_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    _plot_stability(results, output_dir)


def _plot_stability(results: dict, output_dir: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for i, (feat_key, data) in enumerate(results.items()):
        offsets = sorted(data["mean_similarity"].keys(), key=lambda x: int(x))
        sims = [data["mean_similarity"][o] for o in offsets]

        fig.add_trace(go.Scatter(
            x=[int(o) for o in offsets], y=sims,
            mode="lines+markers",
            name=feat_key,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=4),
        ))

    fig.update_layout(
        title="DiT Feature Stability: Cosine Similarity vs Camera Angle<br>"
              "<sub>Reference = 0-degree feature. High sim at 180 deg = view-invariant.</sub>",
        xaxis=dict(title="Camera Angle (degrees)", tickmode="linear", tick0=-180, dtick=30),
        yaxis=dict(title="Cosine Similarity", range=[0, 1.05]),
        template="plotly_white",
        width=900, height=500,
    )

    html_path = os.path.join(output_dir, "dit_feature_stability.html")
    fig.write_html(html_path)
    print(f"\nStability plot saved to {html_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DiT Feature Probing on COMFORT")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract DiT features from COMFORT images")
    p_ext.add_argument("--checkpoint-dir", required=True)
    p_ext.add_argument("--wan-repo", required=True, help="Path to cloned Wan2.2 repo")
    p_ext.add_argument("--comfort-root", default="/shared/nas2/jingwen/data/COMFORT")
    p_ext.add_argument("--output-dir", default="outputs/dit_probing")
    p_ext.add_argument("--prompt", default="A static camera observes the scene.")
    p_ext.add_argument("--num-steps", type=int, default=8)
    p_ext.add_argument("--frame-num", type=int, default=9, help="Number of video frames (4n+1)")
    p_ext.add_argument("--max-scenes", type=int, default=None)
    p_ext.add_argument("--device-id", type=int, default=0)

    p_ana = sub.add_parser("analyze", help="Run linear probing analysis")
    p_ana.add_argument("--output-dir", default="outputs/dit_probing")
    p_ana.add_argument("--cv-folds", type=int, default=5)

    p_stab = sub.add_parser("stability", help="Feature stability analysis")
    p_stab.add_argument("--output-dir", default="outputs/dit_probing")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "extract":
        run_extract(
            checkpoint_dir=args.checkpoint_dir,
            wan_repo=args.wan_repo,
            comfort_root=args.comfort_root,
            output_dir=args.output_dir,
            prompt=args.prompt,
            num_steps=args.num_steps,
            frame_num=args.frame_num,
            max_scenes=args.max_scenes,
            device_id=args.device_id,
        )
    elif args.cmd == "analyze":
        run_analyze(args.output_dir, args.cv_folds)
    elif args.cmd == "stability":
        run_stability(args.output_dir)


if __name__ == "__main__":
    main()
