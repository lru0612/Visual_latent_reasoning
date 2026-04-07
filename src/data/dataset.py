"""
Datasets for Visual Latent Reasoning training.

Stage1Dataset — alignment-only (images + DiT features, no text labels)
Stage2Dataset — SFT with spatial QA (images + DiT features + text)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class Stage1Dataset(Dataset):
    """
    Dataset for Stage 1 alignment pre-training.

    Each sample: image + pre-computed DiT features.
    No text labels — only the alignment loss is used.
    """

    def __init__(
        self,
        image_dir: str,
        feature_dir: str,
        processor,
        n_queries: int = 64,
        max_image_size: int = 512,
        feature_key: str = "dit_features_t0.0_l24",
    ):
        self.processor = processor
        self.n_queries = n_queries
        self.max_image_size = max_image_size
        self.feature_key = feature_key

        manifest_path = os.path.join(feature_dir, "manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path) as f:
                manifest = json.load(f)
            self.samples = [
                {"image": m["image"], "features": m["features"]}
                for m in manifest
                if os.path.exists(m["features"])
            ]
        else:
            feature_files = sorted(Path(feature_dir).glob("*.npz"))
            self.samples = []
            for ff in feature_files:
                img_name = ff.stem
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    img_path = os.path.join(image_dir, img_name + ext)
                    if os.path.exists(img_path):
                        self.samples.append(
                            {"image": img_path, "features": str(ff)}
                        )
                        break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        image = Image.open(sample["image"]).convert("RGB")
        # B7 fix: PIL.Image.size returns (width, height), and resize expects
        # (width, height) as well.
        w, h = image.size
        if max(w, h) > self.max_image_size:
            scale = self.max_image_size / max(w, h)
            image = image.resize(
                (int(w * scale), int(h * scale)), Image.LANCZOS
            )

        spatial_pad = "<|spatial_think_pad|>"
        dummy_text = (
            "<|im_start|>user\n<|image_pad|> Describe the spatial layout."
            "<|im_end|>\n<|im_start|>assistant\n"
            "<|spatial_think_start|>"
            + spatial_pad * self.n_queries
            + "<|spatial_think_end|>"
            + "<|im_end|>"
        )

        inputs = self.processor(
            text=dummy_text,
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=1024,
            truncation=True,
        )

        for k, v in inputs.items():
            if isinstance(v, torch.Tensor) and v.ndim > 1:
                inputs[k] = v.squeeze(0)

        data = np.load(sample["features"])
        if self.feature_key in data:
            dit_features = torch.from_numpy(data[self.feature_key]).float()
        else:
            available = [k for k in data.files if k.startswith("dit_features")]
            if available:
                dit_features = torch.from_numpy(data[available[0]]).float()
            else:
                dit_features = torch.randn(self.n_queries, 4096)

        if dit_features.ndim == 2:
            dit_features = dit_features.unsqueeze(0)

        inputs["dit_features"] = dit_features.squeeze(0)
        return inputs


class Stage2Dataset(Dataset):
    """
    Dataset for Stage 2 SFT with spatial reasoning QA.

    Each sample: image + spatial QA text + pre-computed DiT features.
    """

    def __init__(
        self,
        data_path: str,
        image_dir: str,
        feature_dir: str,
        processor,
        n_queries: int = 64,
        max_length: int = 2048,
        feature_key: str = "dit_features_t0.0_l24",
    ):
        self.processor = processor
        self.n_queries = n_queries
        self.max_length = max_length
        self.feature_dir = feature_dir
        self.image_dir = image_dir
        self.feature_key = feature_key

        with open(data_path) as f:
            if data_path.endswith(".jsonl"):
                self.data = [json.loads(line) for line in f if line.strip()]
            else:
                self.data = json.load(f)

    def __len__(self) -> int:
        return len(self.data)

    def _build_conversation(self, item: dict) -> tuple[str, str]:
        """Build (prompt, response) where response is the last assistant turn.

        The split lets us compute label masks deterministically by tokenizing
        the prompt prefix and only training on the response tokens.
        """
        spatial_block = (
            "<|spatial_think_start|>"
            + "<|spatial_think_pad|>" * self.n_queries
            + "<|spatial_think_end|>"
        )

        if "conversations" in item:
            prompt = ""
            response = ""
            turns = item["conversations"]
            last_assistant_idx = max(
                (i for i, t in enumerate(turns)
                 if t.get("role", t.get("from", "")) in ("assistant", "gpt")),
                default=len(turns) - 1,
            )
            for i, turn in enumerate(turns):
                role = turn.get("role", turn.get("from", "user"))
                content = turn.get("content", turn.get("value", ""))
                if role in ("user", "human"):
                    prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role in ("assistant", "gpt"):
                    if "<|spatial_think_start|>" not in content:
                        content = spatial_block + "\n" + content
                    if i == last_assistant_idx:
                        prompt += "<|im_start|>assistant\n"
                        response = f"{content}<|im_end|>"
                    else:
                        prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        else:
            question = item.get("question", item.get("prompt", ""))
            answer = item.get("answer", item.get("response", ""))
            prompt = (
                f"<|im_start|>user\n<|image_pad|> {question}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            response = f"{spatial_block}\n{answer}<|im_end|>"
        return prompt, response

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]

        img_field = item.get("image", item.get("image_path", ""))
        if not os.path.isabs(img_field):
            img_path = os.path.join(self.image_dir, img_field)
        else:
            img_path = img_field
        image = Image.open(img_path).convert("RGB")

        prompt_text, response_text = self._build_conversation(item)
        full_text = prompt_text + response_text

        inputs = self.processor(
            text=full_text,
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
        )

        for k, v in inputs.items():
            if isinstance(v, torch.Tensor) and v.ndim > 1:
                inputs[k] = v.squeeze(0)

        # B8 fix: deterministic label mask. Tokenize the prompt prefix on its
        # own to find where the response starts; only the response tokens are
        # trained on. Padding is also masked out.
        prompt_ids = self.processor.tokenizer(
            prompt_text, add_special_tokens=False, return_tensors="pt",
        )["input_ids"][0]
        prompt_len = int(prompt_ids.shape[0])

        labels = inputs["input_ids"].clone()
        labels[:prompt_len] = -100
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[inputs["input_ids"] == pad_token_id] = -100
        inputs["labels"] = labels

        img_stem = Path(img_path).stem
        feat_path = os.path.join(self.feature_dir, f"{img_stem}.npz")
        if os.path.exists(feat_path):
            data = np.load(feat_path)
            if self.feature_key in data:
                dit_features = torch.from_numpy(data[self.feature_key]).float()
            else:
                available = [k for k in data.files if k.startswith("dit_features")]
                dit_features = torch.from_numpy(
                    data[available[0]] if available else np.random.randn(self.n_queries, 4096)
                ).float()
        else:
            dit_features = torch.randn(self.n_queries, 4096)

        if dit_features.ndim == 2:
            dit_features = dit_features.unsqueeze(0)
        inputs["dit_features"] = dit_features.squeeze(0)

        return inputs


def collate_fn(batch: list[dict]) -> dict:
    """Custom collate function that handles variable-length tensors."""
    result = {}
    keys = batch[0].keys()

    for key in keys:
        values = [item[key] for item in batch]
        if isinstance(values[0], torch.Tensor):
            if all(v.shape == values[0].shape for v in values):
                result[key] = torch.stack(values)
            else:
                max_len = max(v.shape[0] for v in values)
                padded = []
                for v in values:
                    if v.shape[0] < max_len:
                        pad_size = [0] * (2 * v.ndim)
                        pad_size[-1] = max_len - v.shape[0]
                        v = torch.nn.functional.pad(v, list(reversed(pad_size)))
                    padded.append(v)
                result[key] = torch.stack(padded)
        else:
            result[key] = values

    return result
