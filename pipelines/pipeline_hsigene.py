"""Custom diffusers pipeline for HSIGene hyperspectral image generation."""

import torch
import numpy as np
from typing import List, Optional, Union
from dataclasses import dataclass

from diffusers import DiffusionPipeline, DDIMScheduler
from diffusers.utils import BaseOutput


@dataclass
class HSIGeneOutput(BaseOutput):
    """Output class for HSIGene pipeline.

    Attributes:
        images: Generated images as numpy array (B, H, W, C) in [0, 1],
                or ``None`` when ``output_type="latent"``.
        latents: Latent tensor when ``output_type="latent"``, else ``None``.
    """

    images: Optional[np.ndarray] = None
    latents: Optional[torch.Tensor] = None


class HSIGenePipeline(DiffusionPipeline):
    """Custom diffusers pipeline for HSIGene hyperspectral image generation.

    Supports conditional generation with local controls (HED, segmentation,
    sketch, MLSD), global controls (content, text), and metadata embeddings.

    Args:
        crs_model: The CRSControlNet model instance.
        scheduler: A diffusers scheduler (e.g. ``DDIMScheduler``).
    """

    def __init__(self, crs_model, scheduler):
        super().__init__()
        self.register_modules(scheduler=scheduler)
        self.crs_model = crs_model

    @classmethod
    def from_single_file(cls, config_path, ckpt_path, device="cuda",
                         scheduler_kwargs=None):
        """Load the pipeline from a YAML config and a checkpoint file.

        Args:
            config_path: Path to the model YAML config (e.g.
                ``configs/inference.yaml``).
            ckpt_path: Path to the model checkpoint (``.ckpt`` or
                ``.safetensors``).
            device: Device to place the model on.
            scheduler_kwargs: Optional overrides for ``DDIMScheduler``.
        """
        from models.util import create_model, load_state_dict

        model = create_model(config_path).cpu()
        state_dict = load_state_dict(ckpt_path, location="cpu")
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device).eval()

        default_kwargs = dict(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )
        if scheduler_kwargs:
            default_kwargs.update(scheduler_kwargs)

        scheduler = DDIMScheduler(**default_kwargs)
        return cls(crs_model=model, scheduler=scheduler)

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = "",
        num_samples: int = 1,
        height: int = 256,
        width: int = 256,
        num_inference_steps: int = 50,
        eta: float = 0.0,
        global_strength: float = 1.0,
        text_strength: Optional[float] = None,
        local_conditions: Optional[torch.Tensor] = None,
        global_conditions: Optional[torch.Tensor] = None,
        metadata: Optional[torch.Tensor] = None,
        condition_resolution: int = 512,
        guidance_scale: float = 1.0,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None,
        output_type: str = "numpy",
        return_dict: bool = True,
        save_memory: bool = False,
    ):
        """Generate hyperspectral images.

        Args:
            prompt: Text prompt(s) for conditional generation.
            num_samples: Number of images to generate.
            height: Output image height (pixels).
            width: Output image width (pixels).
            num_inference_steps: Number of DDIM denoising steps.
            eta: DDIM eta parameter (0 = deterministic).
            global_strength: Strength of global content conditioning.
            text_strength: Strength of text conditioning.
            local_conditions: Local condition tensor ``(B, C, H, W)``.
            global_conditions: Global condition tensor ``(B, D)``.
            metadata: Metadata tensor ``(D,)`` or ``(B, D)``.
            condition_resolution: Spatial resolution for default (zero) local
                conditions when *local_conditions* is ``None``.
            guidance_scale: Classifier-free guidance scale (1.0 = disabled).
            negative_prompt: Negative prompt(s) for CFG.
            generator: Optional ``torch.Generator`` for reproducibility.
            latents: Pre-generated noise latents.
            output_type: ``"numpy"`` or ``"latent"``.
            return_dict: If ``True``, return :class:`HSIGeneOutput`.
            save_memory: Enable low-VRAM mode (CPU offloading).

        Returns:
            :class:`HSIGeneOutput` when *return_dict* is ``True``, otherwise a
            tuple.
        """
        device = next(self.crs_model.parameters()).device

        # Handle prompt
        if isinstance(prompt, str):
            prompts = [prompt] * num_samples
        else:
            prompts = list(prompt)
            num_samples = len(prompts)

        # 1. Encode text prompt
        if save_memory:
            self.crs_model.low_vram_shift(is_diffusing=False)

        text_embedding = self.crs_model.get_learned_conditioning(prompts)

        # 2. Prepare local conditions (default: zeros)
        if local_conditions is None:
            local_conditions = torch.zeros(
                num_samples, 18, condition_resolution, condition_resolution,
                device=device, dtype=torch.float32,
            )
        else:
            local_conditions = local_conditions.to(
                device=device, dtype=torch.float32
            )

        # 3. Prepare global conditions (default: zeros)
        if global_conditions is None:
            global_conditions = torch.zeros(
                num_samples, 768, device=device, dtype=torch.float32,
            )
        else:
            global_conditions = global_conditions.to(
                device=device, dtype=torch.float32
            )

        # 4. Prepare metadata (default: zeros)
        if metadata is None:
            metadata = torch.zeros(7, device=device, dtype=torch.float32)
        else:
            metadata = metadata.to(device=device, dtype=torch.float32)

        # 5. Build conditioning dict
        cond = {
            "local_control": [local_conditions],
            "c_crossattn": [text_embedding],
            "global_control": [global_conditions],
            "metadata": [metadata],
        }

        # 6. Prepare unconditional conditioning for CFG
        do_cfg = guidance_scale > 1.0
        uncond = None
        if do_cfg:
            if negative_prompt is None:
                neg_prompts = [""] * num_samples
            elif isinstance(negative_prompt, str):
                neg_prompts = [negative_prompt] * num_samples
            else:
                neg_prompts = list(negative_prompt)

            uc_text = self.crs_model.get_learned_conditioning(neg_prompts)
            uncond = {
                "local_control": [local_conditions],
                "c_crossattn": [uc_text],
                "global_control": [torch.zeros_like(global_conditions)],
                "metadata": [metadata],
            }

        # 7. Prepare latents
        latent_shape = (num_samples, 4, height // 4, width // 4)
        if latents is None:
            latents = torch.randn(
                latent_shape, device=device, generator=generator,
                dtype=torch.float32,
            )
        else:
            latents = latents.to(device)

        # 8. Set timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)

        # 9. Shift for diffusion
        if save_memory:
            self.crs_model.low_vram_shift(is_diffusing=True)

        # 10. Denoising loop
        for t in self.progress_bar(self.scheduler.timesteps):
            t_batch = t.expand(num_samples)

            if do_cfg:
                noise_pred_cond = self.crs_model.apply_model(
                    latents, t_batch, cond,
                    metadata=metadata,
                    global_strength=global_strength,
                    text_strength=text_strength,
                )
                noise_pred_uncond = self.crs_model.apply_model(
                    latents, t_batch, uncond,
                    metadata=metadata,
                    global_strength=global_strength,
                    text_strength=text_strength,
                )
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_cond - noise_pred_uncond
                )
            else:
                noise_pred = self.crs_model.apply_model(
                    latents, t_batch, cond,
                    metadata=metadata,
                    global_strength=global_strength,
                    text_strength=text_strength,
                )

            # Scheduler step
            latents = self.scheduler.step(
                noise_pred, t, latents, eta=eta, generator=generator,
            ).prev_sample

        # 11. Decode or return latents
        if output_type == "latent":
            if not return_dict:
                return (latents,)
            return HSIGeneOutput(latents=latents)

        if save_memory:
            self.crs_model.low_vram_shift(is_diffusing=False)

        images = self.crs_model.decode_first_stage(latents)
        images = images.permute(0, 2, 3, 1).cpu().numpy()
        images = images * 0.5 + 0.5  # Denormalize [-1,1] -> [0,1]
        images = np.clip(images, 0, 1)

        if not return_dict:
            return (images,)

        return HSIGeneOutput(images=images)
