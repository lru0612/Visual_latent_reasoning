"""
VLRModel — Visual Latent Reasoning Model.

Wraps Qwen3.5-9B with a SpatialImaginationBlock to bridge spatial
understanding from a video diffusion model (LTX-2.3).

The model adds two special tokens:
  <|spatial_think_start|>  — triggers spatial imagination
  <|spatial_think_end|>    — marks end of spatial tokens

During training the SIB output is aligned with pre-computed DiT features.
During inference the SIB is triggered when the model emits the start token;
the resulting spatial context is injected before text generation continues.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor

from .spatial_imagination_block import SpatialImaginationBlock

logger = logging.getLogger(__name__)

SPATIAL_THINK_START = "<|spatial_think_start|>"
SPATIAL_THINK_END = "<|spatial_think_end|>"
SPATIAL_THINK_PAD = "<|spatial_think_pad|>"


@dataclass
class VLRConfig:
    mllm_path: str = "Qwen/Qwen3.5-9B"
    sib_hidden_dim: int = 4096
    sib_n_queries: int = 64
    sib_n_rounds: int = 4
    sib_n_heads: int = 16
    sib_ff_mult: int = 4
    sib_dropout: float = 0.0
    sib_flow_guided: bool = False
    freeze_mllm: bool = True
    lora_rank: int = 0
    lora_alpha: int = 16
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )


class VLRModel(nn.Module):
    """
    Visual Latent Reasoning model = Qwen3.5-9B + SpatialImaginationBlock.
    """

    def __init__(self, config: VLRConfig):
        super().__init__()
        self.config = config

        logger.info("Loading MLLM from %s …", config.mllm_path)
        self.processor = AutoProcessor.from_pretrained(
            config.mllm_path, trust_remote_code=True,
        )
        self.mllm = AutoModelForCausalLM.from_pretrained(
            config.mllm_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        self._register_special_tokens()

        self.sib = SpatialImaginationBlock(
            hidden_dim=config.sib_hidden_dim,
            n_queries=config.sib_n_queries,
            n_rounds=config.sib_n_rounds,
            n_heads=config.sib_n_heads,
            ff_mult=config.sib_ff_mult,
            dropout=config.sib_dropout,
            flow_guided=config.sib_flow_guided,
        )

        if config.freeze_mllm:
            self._freeze_mllm()

        if config.lora_rank > 0:
            self._apply_lora()

        logger.info(
            "VLRModel ready — SIB params: %s, MLLM trainable: %s",
            f"{self.sib.num_parameters() / 1e6:.1f}M",
            f"{sum(p.numel() for p in self.mllm.parameters() if p.requires_grad) / 1e6:.1f}M",
        )

    def _register_special_tokens(self):
        tokenizer = self.processor.tokenizer
        new_tokens = [SPATIAL_THINK_START, SPATIAL_THINK_END, SPATIAL_THINK_PAD]
        old_size = len(tokenizer)
        num_added = tokenizer.add_tokens(new_tokens, special_tokens=True)
        if num_added > 0:
            self.mllm.resize_token_embeddings(len(tokenizer))
            # B11: initialize new token rows from the mean of existing embeddings
            # so they start in-distribution rather than at default random values.
            embed = self.mllm.get_input_embeddings()
            with torch.no_grad():
                mean_vec = embed.weight[:old_size].mean(dim=0)
                for i in range(old_size, old_size + num_added):
                    embed.weight[i].copy_(mean_vec)
                out_embed = self.mllm.get_output_embeddings()
                if out_embed is not None and out_embed.weight is not embed.weight:
                    out_mean = out_embed.weight[:old_size].mean(dim=0)
                    for i in range(old_size, old_size + num_added):
                        out_embed.weight[i].copy_(out_mean)
        self.spatial_start_id = tokenizer.convert_tokens_to_ids(SPATIAL_THINK_START)
        self.spatial_end_id = tokenizer.convert_tokens_to_ids(SPATIAL_THINK_END)
        self.spatial_pad_id = tokenizer.convert_tokens_to_ids(SPATIAL_THINK_PAD)

    def _freeze_mllm(self):
        for param in self.mllm.parameters():
            param.requires_grad = False
        logger.info("MLLM parameters frozen.")

    def _apply_lora(self):
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            raise ImportError("peft is required for LoRA. Install with: pip install peft")

        for param in self.mllm.parameters():
            param.requires_grad = False

        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.lora_target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.mllm = get_peft_model(self.mllm, lora_config)
        self.mllm.print_trainable_parameters()

    def _extract_visual_tokens(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract visual tokens from the embedded sequence by finding
        image_pad token positions.
        """
        image_pad_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        mask = input_ids == image_pad_id
        if mask.sum() == 0:
            return None
        B = input_ids.shape[0]
        vis_embeds_list = []
        for b in range(B):
            vis_idx = mask[b].nonzero(as_tuple=True)[0]
            if len(vis_idx) == 0:
                vis_embeds_list.append(
                    torch.zeros(1, self.config.sib_hidden_dim, device=input_ids.device)
                )
            else:
                vis_embeds_list.append(inputs_embeds[b, vis_idx])
        max_len = max(v.shape[0] for v in vis_embeds_list)
        padded = torch.zeros(B, max_len, self.config.sib_hidden_dim,
                             device=input_ids.device, dtype=inputs_embeds.dtype)
        for b, v in enumerate(vis_embeds_list):
            padded[b, :v.shape[0]] = v
        return padded

    def _inject_spatial_tokens(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        spatial_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Replace <|spatial_think_pad|> positions in the embedding sequence
        with the SIB output tokens.
        """
        mask = input_ids == self.spatial_pad_id
        spatial_flat = spatial_tokens.reshape(-1, spatial_tokens.shape[-1])
        inputs_embeds = inputs_embeds.clone()
        mask_expanded = mask.unsqueeze(-1).expand_as(inputs_embeds)
        n_positions = mask.sum().item()
        if n_positions > 0:
            inputs_embeds[mask_expanded] = spatial_flat[:n_positions].reshape(-1).to(
                inputs_embeds.dtype
            )
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        dit_features: Optional[torch.Tensor] = None,
        dit_features_multistep: Optional[list[torch.Tensor]] = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass combining MLLM + SIB.

        During training:
          1. Embed all tokens (including special spatial tokens).
          2. Extract visual tokens from the embedded sequence.
          3. Run SIB to produce spatial features + alignment loss.
          4. Inject spatial features at <|spatial_think_pad|> positions.
          5. Run MLLM forward for language-modelling loss.

        Returns dict with "loss", "logits", "align_loss", etc.
        """
        # B2 fix: use a single MLLM forward when pixel_values is present, and
        # take hidden_states[0] (which for Qwen-VL is the post-vision-fusion
        # embedding — vision tower outputs are scattered into image_pad
        # positions before the first transformer layer).
        # NOTE: a second forward is still required below to inject SIB tokens.
        # That double forward will be eliminated in Phase 3 by the Flamingo
        # cross-attention reader, which removes the inject-at-embeds path.
        if pixel_values is not None:
            mllm_out_embed = self.mllm(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True,
                return_dict=True,
                **{k: v for k, v in kwargs.items()
                   if k in ("video_grid_thw", "second_per_grid_ts")},
            )
            inputs_embeds = mllm_out_embed.hidden_states[0]
        else:
            embed_layer = self.mllm.get_input_embeddings()
            inputs_embeds = embed_layer(input_ids)

        visual_tokens = self._extract_visual_tokens(input_ids, inputs_embeds)

        sib_result = {}
        if visual_tokens is not None:
            sib_result = self.sib(
                visual_tokens=visual_tokens.to(self.sib.spatial_queries.dtype),
                dit_features=dit_features,
                dit_features_multistep=dit_features_multistep,
            )
            inputs_embeds = self._inject_spatial_tokens(
                input_ids, inputs_embeds, sib_result["inject"],
            )

        mllm_kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "labels": labels,
            "output_hidden_states": True,
            "return_dict": True,
        }

        outputs = self.mllm(
            input_ids=None,
            **mllm_kwargs,
        )

        result = {
            "loss": outputs.loss,
            "logits": outputs.logits,
        }

        if "align_loss" in sib_result:
            result["align_loss"] = sib_result["align_loss"]
        if "round_losses" in sib_result:
            result["round_losses"] = sib_result["round_losses"]

        return result

    def prepare_inputs_for_training(
        self,
        text: str,
        image=None,
        dit_feature_path: Optional[str] = None,
    ) -> dict:
        """
        Utility to prepare a single training sample.
        Inserts spatial think tokens into the assistant response.
        """
        import numpy as np

        text_with_spatial = text.replace(
            SPATIAL_THINK_START,
            SPATIAL_THINK_START
            + (SPATIAL_THINK_PAD * self.config.sib_n_queries)
            + SPATIAL_THINK_END,
        )

        inputs = self.processor(
            text=text_with_spatial,
            images=image,
            return_tensors="pt",
            padding=True,
        )

        if dit_feature_path is not None:
            data = np.load(dit_feature_path)
            inputs["dit_features"] = torch.from_numpy(data["dit_features"]).unsqueeze(0)

        return inputs

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> torch.Tensor:
        """B3 fix: sampling support for GRPO rollouts.

        logits: [B, vocab]. Returns [B, 1] token ids.
        """
        if not do_sample:
            return logits.argmax(dim=-1, keepdim=True)
        if temperature is not None and temperature > 0 and temperature != 1.0:
            logits = logits / temperature
        if top_k and top_k > 0:
            kth_vals = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
            logits = torch.where(logits < kth_vals, torch.full_like(logits, float("-inf")), logits)
        if top_p and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = sorted_probs.cumsum(dim=-1)
            mask = cum_probs - sorted_probs > top_p
            sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(
                -1, sorted_idx, sorted_logits
            )
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        **generate_kwargs,
    ) -> torch.Tensor:
        """
        Generate with spatial imagination support.

        The generation loop detects <|spatial_think_start|> and triggers SIB,
        then injects spatial tokens and continues generation.
        """
        device = input_ids.device

        embed_layer = self.mllm.get_input_embeddings()
        if hasattr(self.mllm, 'model') and hasattr(self.mllm.model, 'embed_tokens'):
            embed_layer = self.mllm.model.embed_tokens

        inputs_embeds = embed_layer(input_ids)

        if pixel_values is not None:
            mllm_out = self.mllm(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True,
                return_dict=True,
            )
            inputs_embeds = mllm_out.hidden_states[0]

        visual_tokens = self._extract_visual_tokens(input_ids, inputs_embeds)

        generated = input_ids.clone()
        past_key_values = None
        spatial_done = False

        for step in range(max_new_tokens):
            if step == 0:
                out = self.mllm(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=True,
                )
            else:
                out = self.mllm(
                    input_ids=next_token_ids,
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=True,
                )

            past_key_values = out.past_key_values
            next_logits = out.logits[:, -1, :]
            next_token_ids = self._sample_next_token(
                next_logits, do_sample, temperature, top_p, top_k,
            )

            if next_token_ids.item() == self.spatial_start_id and not spatial_done:
                generated = torch.cat([generated, next_token_ids], dim=-1)

                if visual_tokens is not None:
                    sib_out = self.sib(visual_tokens.to(self.sib.spatial_queries.dtype))
                    spatial_embeds = sib_out["inject"]

                    for sq in range(spatial_embeds.shape[1]):
                        pad_id = torch.tensor(
                            [[self.spatial_pad_id]], device=device
                        )
                        generated = torch.cat([generated, pad_id], dim=-1)

                        sq_embed = spatial_embeds[:, sq:sq+1, :]
                        sq_out = self.mllm(
                            inputs_embeds=sq_embed.to(out.logits.dtype),
                            past_key_values=past_key_values,
                            output_hidden_states=True,
                            return_dict=True,
                            use_cache=True,
                        )
                        past_key_values = sq_out.past_key_values

                end_id = torch.tensor([[self.spatial_end_id]], device=device)
                generated = torch.cat([generated, end_id], dim=-1)
                end_out = self.mllm(
                    input_ids=end_id,
                    past_key_values=past_key_values,
                    return_dict=True,
                    use_cache=True,
                )
                past_key_values = end_out.past_key_values
                spatial_done = True

                next_logits = end_out.logits[:, -1, :]
                next_token_ids = self._sample_next_token(
                    next_logits, do_sample, temperature, top_p, top_k,
                )

            generated = torch.cat([generated, next_token_ids], dim=-1)

            eos_id = self.processor.tokenizer.eos_token_id
            if isinstance(eos_id, int) and next_token_ids.item() == eos_id:
                break
            im_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if next_token_ids.item() == im_end_id:
                break

        return generated
