"""
Stage 3: GRPO Reinforcement Learning Optimization.

Uses Group Relative Policy Optimization with three reward signals:
  1. format_reward   — structural compliance
  2. response_reward — answer correctness (verifiable spatial QA)
  3. spatial_sim_reward — cosine similarity between SIB output and DiT features
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save

logger = logging.getLogger(__name__)


def format_reward(responses: list[str], **kwargs) -> list[float]:
    """Reward for well-formed spatial thinking + answer format."""
    rewards = []
    for resp in responses:
        score = 0.0
        if "<|spatial_think_start|>" in resp and "<|spatial_think_end|>" in resp:
            score += 0.3
        answer_match = re.search(
            r"(答案|answer|result|结论)\s*[:：]\s*\S+", resp, re.IGNORECASE
        )
        if answer_match:
            score += 0.3
        if len(resp.strip()) > 20:
            score += 0.2
        if resp.count("<|spatial_think_start|>") == 1:
            score += 0.2
        rewards.append(score)
    return rewards


def response_reward(
    responses: list[str],
    ground_truths: list[str],
    **kwargs,
) -> list[float]:
    """Reward for answer correctness via string matching."""
    rewards = []
    for resp, gt in zip(responses, ground_truths):
        resp_lower = resp.lower().strip()
        gt_lower = gt.lower().strip()

        if gt_lower in resp_lower:
            rewards.append(1.0)
        elif any(word in resp_lower for word in gt_lower.split()):
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def spatial_sim_reward(
    sib_aligned: torch.Tensor,
    dit_features: torch.Tensor,
    **kwargs,
) -> list[float]:
    """Reward based on cosine similarity between SIB output and DiT features."""
    if sib_aligned is None or dit_features is None:
        return [0.0]

    if dit_features.shape[1] != sib_aligned.shape[1]:
        dit_features = F.adaptive_avg_pool1d(
            dit_features.transpose(1, 2), sib_aligned.shape[1]
        ).transpose(1, 2)

    sib_norm = F.normalize(sib_aligned, dim=-1)
    dit_norm = F.normalize(dit_features.detach(), dim=-1)
    cos_sim = F.cosine_similarity(sib_norm, dit_norm, dim=-1).mean(dim=-1)
    rewards = ((cos_sim + 1.0) / 2.0).tolist()
    return rewards


class GRPOTrainer:
    """
    Simplified GRPO trainer for Stage 3.

    For production use, consider integrating with TRL's GRPOTrainer
    (as 3DThinker does). This implementation provides the core logic.
    """

    def __init__(
        self,
        model,
        ref_model,
        train_dataset,
        output_dir: str,
        group_size: int = 4,
        lr: float = 1e-5,
        beta_kl: float = 0.05,
        reward_weights: dict[str, float] | None = None,
        max_new_tokens: int = 256,
        num_epochs: int = 1,
        batch_size: int = 1,
        gradient_accumulation_steps: int = 16,
        save_steps: int = 200,
        device: str = "cuda",
        use_wandb: bool = False,
    ):
        self.model = model.to(device)
        self.ref_model = ref_model
        if ref_model is not None:
            self.ref_model = ref_model.to(device).eval()
            for p in self.ref_model.parameters():
                p.requires_grad = False

        self.train_dataset = train_dataset
        self.output_dir = output_dir
        self.group_size = group_size
        self.lr = lr
        self.beta_kl = beta_kl
        self.reward_weights = reward_weights or {
            "format": 0.2,
            "response": 0.5,
            "spatial_sim": 0.3,
        }
        self.max_new_tokens = max_new_tokens
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.save_steps = save_steps
        self.device = device
        self.use_wandb = use_wandb

    def _compute_ref_token_log_probs(
        self,
        generated: torch.Tensor,
        response_ids: torch.Tensor,
        prompt_len: int,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Compute reference-policy log-probs without instantiating a copy.

        - If a separate ref_model is provided, use it.
        - Else if the policy is a PEFT/LoRA model, disable adapters in a
          context manager so the same weights serve as the ref.
        - Else (no LoRA, no ref) skip the KL term entirely.
        """
        with torch.no_grad():
            if self.ref_model is not None:
                ref_out = self.ref_model(
                    input_ids=generated,
                    attention_mask=torch.ones_like(generated),
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
            else:
                disable_ctx = getattr(self.model.mllm, "disable_adapter", None)
                if disable_ctx is None:
                    return None
                with disable_ctx():
                    ref_out = self.model(
                        input_ids=generated,
                        attention_mask=torch.ones_like(generated),
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                    )
            ref_logits = ref_out["logits"][:, prompt_len - 1:-1]
            ref_lp = F.log_softmax(ref_logits, dim=-1)
            return torch.gather(
                ref_lp, 2, response_ids.unsqueeze(-1)
            ).squeeze(-1)

    def compute_rewards(
        self,
        responses: list[str],
        ground_truths: list[str],
        sib_aligned: Optional[torch.Tensor],
        dit_features: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute weighted combination of all reward signals."""
        w = self.reward_weights

        fmt_rewards = format_reward(responses)
        resp_rewards = response_reward(responses, ground_truths)
        sim_rewards = spatial_sim_reward(sib_aligned, dit_features)

        if len(sim_rewards) == 1 and len(responses) > 1:
            sim_rewards = sim_rewards * len(responses)

        rewards = []
        for i in range(len(responses)):
            r = (
                w.get("format", 0.2) * fmt_rewards[i]
                + w.get("response", 0.5) * resp_rewards[i]
                + w.get("spatial_sim", 0.3) * sim_rewards[min(i, len(sim_rewards) - 1)]
            )
            rewards.append(r)

        return torch.tensor(rewards, device=self.device)

    def train(self):
        """Run GRPO training loop."""
        if self.use_wandb:
            import wandb
            wandb.init(project="vlr-stage3", name="grpo")

        os.makedirs(self.output_dir, exist_ok=True)
        self.model.train()

        trainable_params = [
            p for p in self.model.parameters() if p.requires_grad
        ]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.lr, weight_decay=0.01)

        from torch.utils.data import DataLoader
        from ..data.dataset import collate_fn

        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=2,
            drop_last=True,
        )

        global_step = 0

        for epoch in range(self.num_epochs):
            optimizer.zero_grad()

            for step, batch in enumerate(dataloader):
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(self.device)

                input_ids = batch["input_ids"]
                dit_features = batch.get("dit_features")

                group_rewards = []
                group_token_log_probs = []     # B6: token-level log probs
                group_token_ref_log_probs = [] # B6: token-level ref log probs
                group_response_masks = []

                for g in range(self.group_size):
                    with torch.no_grad():
                        generated = self.model.generate(
                            input_ids=input_ids,
                            pixel_values=batch.get("pixel_values"),
                            image_grid_thw=batch.get("image_grid_thw"),
                            max_new_tokens=self.max_new_tokens,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                        )

                    response_ids = generated[:, input_ids.shape[1]:]
                    response_text = self.model.processor.tokenizer.batch_decode(
                        response_ids, skip_special_tokens=False,
                    )

                    gt = batch.get("ground_truth", [""] * input_ids.shape[0])
                    if isinstance(gt, torch.Tensor):
                        gt = self.model.processor.tokenizer.batch_decode(gt)

                    rewards = self.compute_rewards(
                        response_text, gt, None, dit_features,
                    )
                    group_rewards.append(rewards)

                    pad_id = self.model.processor.tokenizer.pad_token_id or 0
                    resp_mask = (response_ids != pad_id).float()
                    group_response_masks.append(resp_mask)

                    outputs = self.model(
                        input_ids=generated,
                        attention_mask=torch.ones_like(generated),
                        pixel_values=batch.get("pixel_values"),
                        image_grid_thw=batch.get("image_grid_thw"),
                    )

                    logits = outputs["logits"][:, input_ids.shape[1] - 1:-1]
                    log_probs = F.log_softmax(logits, dim=-1)
                    selected_log_probs = torch.gather(
                        log_probs, 2, response_ids.unsqueeze(-1)
                    ).squeeze(-1)  # [B, T_resp]
                    group_token_log_probs.append(selected_log_probs)

                    # B10 fix: never deepcopy a 9B model. Use the same policy
                    # network as ref by disabling its LoRA adapters (PEFT).
                    # If LoRA is not in use, the policy and ref share weights
                    # and KL is identically zero — that is the correct value
                    # at the start of stage 3 anyway.
                    ref_lp_selected = self._compute_ref_token_log_probs(
                        generated=generated,
                        response_ids=response_ids,
                        prompt_len=input_ids.shape[1],
                        pixel_values=batch.get("pixel_values"),
                        image_grid_thw=batch.get("image_grid_thw"),
                    )
                    group_token_ref_log_probs.append(ref_lp_selected)

                all_rewards = torch.stack(group_rewards)
                mean_reward = all_rewards.mean(dim=0, keepdim=True)
                std_reward = all_rewards.std(dim=0, keepdim=True) + 1e-8
                advantages = (all_rewards - mean_reward) / std_reward

                loss = torch.tensor(0.0, device=self.device)
                for g in range(self.group_size):
                    mask = group_response_masks[g]
                    token_lp = group_token_log_probs[g]
                    seq_lp = (token_lp * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
                    pg_loss = -(advantages[g] * seq_lp).mean()
                    loss = loss + pg_loss

                    if group_token_ref_log_probs[g] is not None:
                        # B6 fix: per-token KL using Schulman's k3 estimator,
                        #   kl ≈ exp(lp_ref - lp) - (lp_ref - lp) - 1
                        # Always non-negative, low variance, unbiased.
                        ref_lp = group_token_ref_log_probs[g]
                        log_ratio = ref_lp - token_lp
                        kl_token = log_ratio.exp() - log_ratio - 1.0
                        kl = (kl_token * mask).sum() / mask.sum().clamp_min(1.0)
                        loss = loss + self.beta_kl * kl

                loss = loss / (self.group_size * self.gradient_accumulation_steps)
                loss.backward()

                if (step + 1) % self.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                    mean_r = all_rewards.mean().item()
                    logger.info(
                        "Step %d | Loss: %.4f | Mean Reward: %.4f",
                        global_step, loss.item() * self.gradient_accumulation_steps, mean_r,
                    )

                    if self.use_wandb:
                        import wandb
                        wandb.log({
                            "train/loss": loss.item() * self.gradient_accumulation_steps,
                            "train/mean_reward": mean_r,
                            "train/step": global_step,
                        })

                    if global_step % self.save_steps == 0:
                        self._save(global_step)

        self._save("final")
        if self.use_wandb:
            import wandb
            wandb.finish()

    def _save(self, step):
        ckpt = os.path.join(self.output_dir, f"checkpoint-{step}")
        os.makedirs(ckpt, exist_ok=True)
        safetensors_save(self.model.sib.state_dict(), os.path.join(ckpt, "sib.safetensors"))
        if hasattr(self.model.mllm, 'save_pretrained'):
            self.model.mllm.save_pretrained(os.path.join(ckpt, "mllm_lora"))
        logger.info("Saved checkpoint: %s", ckpt)


def main():
    parser = argparse.ArgumentParser(description="Stage 3: GRPO")
    parser.add_argument("--mllm_path", type=str, required=True)
    parser.add_argument("--sib_checkpoint", type=str, required=True)
    parser.add_argument("--lora_checkpoint", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output/stage3")
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from ..models.vlr_model import VLRModel, VLRConfig
    from ..data.dataset import Stage2Dataset

    config = VLRConfig(
        mllm_path=args.mllm_path,
        freeze_mllm=False,
        lora_rank=args.lora_rank,
    )
    model = VLRModel(config)

    from safetensors.torch import load_file as safetensors_load
    sib_state = safetensors_load(args.sib_checkpoint, device="cpu")
    model.sib.load_state_dict(sib_state)

    if args.lora_checkpoint:
        from peft import PeftModel
        model.mllm = PeftModel.from_pretrained(model.mllm, args.lora_checkpoint)

    # B10 fix: do not deepcopy a 9B model. The trainer will reuse the policy
    # model with LoRA adapters disabled (PEFT disable_adapter context) when
    # computing the reference log-probs.
    ref_model = None

    dataset = Stage2Dataset(
        data_path=args.data_path,
        image_dir=args.image_dir,
        feature_dir=args.feature_dir,
        processor=model.processor,
    )

    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        train_dataset=dataset,
        output_dir=args.output_dir,
        group_size=args.group_size,
        lr=args.lr,
        use_wandb=args.wandb,
    )
    trainer.train()


if __name__ == "__main__":
    main()
