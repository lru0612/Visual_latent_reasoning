"""
Generate synthetic sample data for testing the VLR pipeline.

Creates:
  - Sample images in data/images/
  - Pre-computed stub DiT features in data/features/
  - Sample spatial QA data in data/spatial_qa.jsonl
"""

import json
import os
import sys

sys.path = [p for p in sys.path if '.local/lib' not in p]

import numpy as np
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")


def create_sample_images(n: int = 20):
    """Create random sample images."""
    img_dir = os.path.join(DATA_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)

    for i in range(n):
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(img).save(os.path.join(img_dir, f"sample_{i:04d}.png"))

    print(f"Created {n} sample images in {img_dir}")


def create_sample_features(n: int = 20, n_queries: int = 64):
    """Create random DiT features (stub)."""
    feat_dir = os.path.join(DATA_DIR, "features")
    os.makedirs(feat_dir, exist_ok=True)

    manifest = []
    for i in range(n):
        feat_path = os.path.join(feat_dir, f"sample_{i:04d}.npz")
        np.savez_compressed(
            feat_path,
            **{
                "dit_features_t0.0_l24": np.random.randn(n_queries, 4096).astype(np.float16),
                "vae_latent": np.random.randn(128, 1, 8, 8).astype(np.float16),
            }
        )
        manifest.append({
            "image": os.path.join(DATA_DIR, "images", f"sample_{i:04d}.png"),
            "features": feat_path,
        })

    with open(os.path.join(feat_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Created {n} feature files in {feat_dir}")


def create_sample_qa(n: int = 20):
    """Create sample spatial QA data."""
    qa_path = os.path.join(DATA_DIR, "spatial_qa.jsonl")

    directions = ["left", "right", "above", "below", "in front of", "behind"]
    objects = ["red cube", "blue sphere", "green cylinder", "yellow cone", "white box"]

    with open(qa_path, "w") as f:
        for i in range(n):
            obj1 = objects[i % len(objects)]
            obj2 = objects[(i + 1) % len(objects)]
            direction = directions[i % len(directions)]

            item = {
                "image": f"sample_{i:04d}.png",
                "question": f"What is the spatial relationship between the {obj1} and the {obj2}?",
                "answer": f"The {obj1} is {direction} the {obj2}.",
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Created {n} QA samples in {qa_path}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    create_sample_images(n)
    create_sample_features(n)
    create_sample_qa(n)
    print(f"\nSample data ready in {DATA_DIR}")
