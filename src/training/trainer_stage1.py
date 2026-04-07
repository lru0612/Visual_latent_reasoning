"""
Stage 1: Spatial Alignment Pre-training.

Trains only the SpatialImaginationBlock (SIB) with a frozen MLLM.
Loss = MSE between SIB aligned output and pre-computed DiT features.
No language-modelling loss in this stage.
"""

from __future__ import annotations

import argparse
import logging
import os

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def train_stage1(
    model,
    train_dataset,
    output_dir: str,
    num_epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-4,
    warmup_steps: int = 100,
    gradient_accumulation_steps: int = 4,
    save_steps: int = 500,
    log_steps: int = 10,
    max_grad_norm: float = 1.0,
    device: str = "cuda",
    use_wandb: bool = False,
):
    """
    Train the SpatialImaginationBlock for alignment.

    Only the SIB parameters are optimized; the MLLM is frozen.
    """
    from ..data.dataset import collate_fn

    if use_wandb:
        import wandb
        wandb.init(project="vlr-stage1", name="spatial-alignment")

    os.makedirs(output_dir, exist_ok=True)
    model = model.to(device)
    model.mllm.eval()
    model.sib.train()

    sib_params = list(model.sib.parameters())
    optimizer = torch.optim.AdamW(sib_params, lr=lr, weight_decay=0.01)

    dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    total_steps = len(dataloader) * num_epochs // gradient_accumulation_steps

    def get_lr(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)

    global_step = 0
    best_loss = float("inf")

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            pixel_values = batch.get("pixel_values")
            if pixel_values is not None:
                pixel_values = pixel_values.to(device)

            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)

            dit_features = batch["dit_features"].to(device)

            # B5 fix: run the full MLLM forward (including the vision tower)
            # so visual tokens come from the same post-fusion distribution the
            # MLLM actually consumes at inference time. Embedding-only lookup
            # bypasses the ViT entirely and trains SIB on text embeddings.
            with torch.no_grad():
                if pixel_values is not None:
                    mllm_out = model.mllm(
                        input_ids=input_ids,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    inputs_embeds = mllm_out.hidden_states[0]
                else:
                    embed_layer = model.mllm.get_input_embeddings()
                    inputs_embeds = embed_layer(input_ids)

            visual_tokens = model._extract_visual_tokens(input_ids, inputs_embeds)

            if visual_tokens is None:
                continue

            sib_result = model.sib(
                visual_tokens=visual_tokens.to(model.sib.spatial_queries.dtype),
                dit_features=dit_features.to(model.sib.spatial_queries.dtype),
            )

            loss = sib_result["align_loss"]
            loss = loss / gradient_accumulation_steps
            loss.backward()

            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(sib_params, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % log_steps == 0:
                    log_msg = (
                        f"Step {global_step}/{total_steps} | "
                        f"Loss: {loss.item() * gradient_accumulation_steps:.6f} | "
                        f"LR: {scheduler.get_last_lr()[0]:.2e}"
                    )
                    logger.info(log_msg)

                    if use_wandb:
                        wandb.log({
                            "train/align_loss": loss.item() * gradient_accumulation_steps,
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/step": global_step,
                        })

                if global_step % save_steps == 0:
                    ckpt_path = os.path.join(output_dir, f"checkpoint-{global_step}")
                    os.makedirs(ckpt_path, exist_ok=True)
                    safetensors_save(
                        model.sib.state_dict(),
                        os.path.join(ckpt_path, "sib.safetensors"),
                    )
                    logger.info("Saved checkpoint to %s", ckpt_path)

            epoch_loss += loss.item() * gradient_accumulation_steps

        avg_loss = epoch_loss / len(dataloader)
        logger.info("Epoch %d | Avg Loss: %.6f", epoch + 1, avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(output_dir, "best")
            os.makedirs(best_path, exist_ok=True)
            safetensors_save(model.sib.state_dict(), os.path.join(best_path, "sib.safetensors"))
            logger.info("New best model saved (loss=%.6f)", best_loss)

    final_path = os.path.join(output_dir, "final")
    os.makedirs(final_path, exist_ok=True)
    safetensors_save(model.sib.state_dict(), os.path.join(final_path, "sib.safetensors"))

    if use_wandb:
        wandb.finish()

    return model


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Spatial Alignment Pre-training")
    parser.add_argument("--mllm_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output/stage1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n_queries", type=int, default=64)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from ..models.vlr_model import VLRModel, VLRConfig
    from ..data.dataset import Stage1Dataset

    config = VLRConfig(
        mllm_path=args.mllm_path,
        sib_n_queries=args.n_queries,
        sib_n_rounds=args.n_rounds,
        freeze_mllm=True,
        lora_rank=0,
    )
    model = VLRModel(config)

    dataset = Stage1Dataset(
        image_dir=args.image_dir,
        feature_dir=args.feature_dir,
        processor=model.processor,
        n_queries=args.n_queries,
    )

    train_stage1(
        model=model,
        train_dataset=dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_wandb=args.wandb,
    )


if __name__ == "__main__":
    main()
