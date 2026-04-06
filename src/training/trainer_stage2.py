"""
Stage 2: Joint Fine-tuning (SFT + Alignment Loss).

Trains SpatialImaginationBlock + Qwen3.5-9B LoRA jointly.
Loss = alpha * L_ce + beta * L_align
"""

from __future__ import annotations

import argparse
import logging
import os

import torch
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def train_stage2(
    model,
    train_dataset,
    output_dir: str,
    num_epochs: int = 3,
    batch_size: int = 2,
    lr: float = 2e-5,
    sib_lr: float = 1e-4,
    alpha_ce: float = 1.0,
    beta_align: float = 0.1,
    warmup_steps: int = 100,
    gradient_accumulation_steps: int = 8,
    save_steps: int = 500,
    log_steps: int = 10,
    max_grad_norm: float = 1.0,
    device: str = "cuda",
    use_wandb: bool = False,
):
    """
    Joint fine-tuning: SIB + MLLM LoRA.
    """
    from ..data.dataset import collate_fn

    if use_wandb:
        import wandb
        wandb.init(project="vlr-stage2", name="joint-sft")

    os.makedirs(output_dir, exist_ok=True)
    model = model.to(device)
    model.train()

    param_groups = [
        {
            "params": [p for p in model.sib.parameters() if p.requires_grad],
            "lr": sib_lr,
            "name": "sib",
        },
        {
            "params": [p for n, p in model.mllm.named_parameters() if p.requires_grad],
            "lr": lr,
            "name": "mllm_lora",
        },
    ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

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
        epoch_ce = 0.0
        epoch_align = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}")):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            dit_features = batch.pop("dit_features", None)
            dit_features_multistep = batch.pop("dit_features_multistep", None)

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                labels=batch.get("labels"),
                pixel_values=batch.get("pixel_values"),
                image_grid_thw=batch.get("image_grid_thw"),
                dit_features=dit_features,
                dit_features_multistep=dit_features_multistep,
            )

            ce_loss = outputs.get("loss", torch.tensor(0.0, device=device))
            align_loss = outputs.get("align_loss", torch.tensor(0.0, device=device))

            total_loss = alpha_ce * ce_loss + beta_align * align_loss

            if model.config.sib_flow_guided and "round_losses" in outputs:
                for rl in outputs["round_losses"]:
                    total_loss = total_loss + 0.05 * rl

            total_loss = total_loss / gradient_accumulation_steps
            total_loss.backward()

            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in param_groups for p in g["params"]],
                    max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % log_steps == 0:
                    logger.info(
                        "Step %d/%d | CE: %.4f | Align: %.6f | Total: %.4f | LR: %.2e",
                        global_step, total_steps,
                        ce_loss.item(), align_loss.item(),
                        total_loss.item() * gradient_accumulation_steps,
                        scheduler.get_last_lr()[0],
                    )

                    if use_wandb:
                        import wandb
                        wandb.log({
                            "train/ce_loss": ce_loss.item(),
                            "train/align_loss": align_loss.item(),
                            "train/total_loss": total_loss.item() * gradient_accumulation_steps,
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/step": global_step,
                        })

                if global_step % save_steps == 0:
                    _save_checkpoint(model, output_dir, global_step)

            epoch_ce += ce_loss.item()
            epoch_align += align_loss.item()

        avg_ce = epoch_ce / len(dataloader)
        avg_align = epoch_align / len(dataloader)
        avg_total = alpha_ce * avg_ce + beta_align * avg_align
        logger.info(
            "Epoch %d | CE: %.4f | Align: %.6f | Total: %.4f",
            epoch + 1, avg_ce, avg_align, avg_total,
        )

        if avg_total < best_loss:
            best_loss = avg_total
            _save_checkpoint(model, output_dir, "best")

    _save_checkpoint(model, output_dir, "final")

    if use_wandb:
        import wandb
        wandb.finish()

    return model


def _save_checkpoint(model, output_dir: str, step):
    ckpt_path = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_path, exist_ok=True)

    safetensors_save(model.sib.state_dict(), os.path.join(ckpt_path, "sib.safetensors"))

    if model.config.lora_rank > 0 and hasattr(model.mllm, 'save_pretrained'):
        model.mllm.save_pretrained(os.path.join(ckpt_path, "mllm_lora"))
    else:
        trainable_state = {
            k: v for k, v in model.mllm.state_dict().items()
            if any(n in k for n in ("lora", "adapter"))
        }
        if trainable_state:
            safetensors_save(trainable_state, os.path.join(ckpt_path, "mllm_trainable.safetensors"))

    model.processor.save_pretrained(os.path.join(ckpt_path, "processor"))
    logger.info("Checkpoint saved: %s", ckpt_path)


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Joint SFT")
    parser.add_argument("--mllm_path", type=str, required=True)
    parser.add_argument("--sib_checkpoint", type=str, default=None,
                        help="Path to pre-trained SIB from Stage 1")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output/stage2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--sib_lr", type=float, default=1e-4)
    parser.add_argument("--alpha_ce", type=float, default=1.0)
    parser.add_argument("--beta_align", type=float, default=0.1)
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--n_queries", type=int, default=64)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from ..models.vlr_model import VLRModel, VLRConfig
    from ..data.dataset import Stage2Dataset

    config = VLRConfig(
        mllm_path=args.mllm_path,
        sib_n_queries=args.n_queries,
        sib_n_rounds=args.n_rounds,
        freeze_mllm=False,
        lora_rank=args.lora_rank,
    )
    model = VLRModel(config)

    if args.sib_checkpoint:
        from safetensors.torch import load_file as safetensors_load
        sib_state = safetensors_load(args.sib_checkpoint, device="cpu")
        model.sib.load_state_dict(sib_state)
        logger.info("Loaded SIB checkpoint from %s", args.sib_checkpoint)

    dataset = Stage2Dataset(
        data_path=args.data_path,
        image_dir=args.image_dir,
        feature_dir=args.feature_dir,
        processor=model.processor,
        n_queries=args.n_queries,
    )

    train_stage2(
        model=model,
        train_dataset=dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        sib_lr=args.sib_lr,
        alpha_ce=args.alpha_ce,
        beta_align=args.beta_align,
        use_wandb=args.wandb,
    )


if __name__ == "__main__":
    main()
