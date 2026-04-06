"""
Evaluation script for Visual Latent Reasoning model.

Supports benchmarks:
  - MindCube     (multi-view spatial reasoning)
  - VSI-Bench    (visual spatial intelligence)
  - Ego3D-Bench  (egocentric 3D)
  - CV-Bench     (computer vision)
  - SPBench      (spatial relationships)
  - SPAR-Bench   (spatial arrangement)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


def load_model(args):
    """Load VLR model with trained SIB and optional LoRA."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from src.models.vlr_model import VLRModel, VLRConfig

    config = VLRConfig(
        mllm_path=args.mllm_path,
        sib_n_queries=args.n_queries,
        sib_n_rounds=args.n_rounds,
        freeze_mllm=True,
        lora_rank=0,
    )
    model = VLRModel(config)

    if args.sib_checkpoint:
        from safetensors.torch import load_file as safetensors_load
        sib_state = safetensors_load(args.sib_checkpoint, device="cpu")
        model.sib.load_state_dict(sib_state)
        logger.info("Loaded SIB from %s", args.sib_checkpoint)

    if args.lora_checkpoint:
        from peft import PeftModel
        model.mllm = PeftModel.from_pretrained(
            model.mllm, args.lora_checkpoint,
        )
        logger.info("Loaded LoRA from %s", args.lora_checkpoint)

    model = model.to(args.device).eval()
    return model


def run_inference(model, image_path: str, question: str, device: str = "cuda") -> str:
    """Run single inference with spatial imagination."""
    image = Image.open(image_path).convert("RGB")

    text = (
        f"<|im_start|>system\nYou are a helpful assistant with strong spatial "
        f"reasoning abilities. Use spatial imagination to understand 3D "
        f"relationships.<|im_end|>\n"
        f"<|im_start|>user\n<|image_pad|>\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    inputs = model.processor(
        text=text,
        images=image,
        return_tensors="pt",
    )

    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(device)

    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            max_new_tokens=512,
        )

    response = model.processor.tokenizer.decode(
        generated[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return response.strip()


def evaluate_dataset(
    model,
    data_path: str,
    image_dir: str,
    output_path: str,
    device: str = "cuda",
    max_samples: int = -1,
) -> dict:
    """Evaluate on a benchmark dataset."""
    with open(data_path) as f:
        if data_path.endswith(".jsonl"):
            data = [json.loads(l) for l in f if l.strip()]
        else:
            data = json.load(f)

    if max_samples > 0:
        data = data[:max_samples]

    results = []
    correct = 0
    total = 0

    for item in tqdm(data, desc="Evaluating"):
        img_field = item.get("image", item.get("image_path", ""))
        if not os.path.isabs(img_field):
            img_path = os.path.join(image_dir, img_field)
        else:
            img_path = img_field

        question = item.get("question", item.get("prompt", ""))
        gt_answer = item.get("answer", item.get("ground_truth", ""))

        if not os.path.exists(img_path):
            logger.warning("Image not found: %s", img_path)
            continue

        try:
            pred = run_inference(model, img_path, question, device)
        except Exception as e:
            logger.error("Inference failed for %s: %s", img_path, e)
            pred = ""

        is_correct = _check_answer(pred, gt_answer)
        if is_correct:
            correct += 1
        total += 1

        results.append({
            "image": img_field,
            "question": question,
            "ground_truth": gt_answer,
            "prediction": pred,
            "correct": is_correct,
        })

    accuracy = correct / total if total > 0 else 0.0
    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2, ensure_ascii=False)

    logger.info("Results: %d/%d correct (%.2f%%)", correct, total, accuracy * 100)
    return metrics


def _check_answer(prediction: str, ground_truth: str) -> bool:
    """Check if prediction matches ground truth via flexible matching."""
    pred = prediction.lower().strip()
    gt = ground_truth.lower().strip()

    if gt in pred:
        return True

    pred_clean = re.sub(r'[^a-z0-9\s]', '', pred)
    gt_clean = re.sub(r'[^a-z0-9\s]', '', gt)

    if gt_clean in pred_clean:
        return True

    gt_words = set(gt_clean.split())
    pred_words = set(pred_clean.split())
    if gt_words and gt_words.issubset(pred_words):
        return True

    direction_map = {
        "left": "left", "right": "right",
        "above": "above", "below": "below",
        "front": "front", "behind": "behind",
        "top": "above", "bottom": "below",
        "up": "above", "down": "below",
    }
    gt_dir = None
    pred_dir = None
    for word, canonical in direction_map.items():
        if word in gt_clean:
            gt_dir = canonical
        if word in pred_clean:
            pred_dir = canonical
    if gt_dir and pred_dir and gt_dir == pred_dir:
        return True

    return False


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLR model")
    parser.add_argument("--mllm_path", type=str, required=True)
    parser.add_argument("--sib_checkpoint", type=str, required=True)
    parser.add_argument("--lora_checkpoint", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="eval_results.json")
    parser.add_argument("--n_queries", type=int, default=64)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    model = load_model(args)
    metrics = evaluate_dataset(
        model=model,
        data_path=args.data_path,
        image_dir=args.image_dir,
        output_path=args.output_path,
        device=args.device,
        max_samples=args.max_samples,
    )
    print(f"\nFinal Accuracy: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")


if __name__ == "__main__":
    main()
