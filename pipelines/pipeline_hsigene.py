"""Custom diffusers pipeline for HSIGene hyperspectral image generation."""

import importlib
import json
import sys
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass

from diffusers import DDIMScheduler, DiffusionPipeline
from diffusers.utils import BaseOutput


def _get_class(target: str):
    """Resolve a class from a dotted path."""
    module_path, cls_name = target.rsplit(".", 1)
    mod = importlib.import_module(module_path)
    return getattr(mod, cls_name)


def _instantiate_from_config(config: dict):
    """Instantiate from a dict with 'target' and optional 'params'."""
    if not isinstance(config, dict) or "target" not in config:
        raise KeyError("Expected key 'target' to instantiate.")
    cls = _get_class(config["target"])
    params = config.get("params", config)
    if "target" in params:
        params = {k: v for k, v in params.items() if k != "target"}
    return cls(**params)


class _CRSModelWrapper(torch.nn.Module):
    """Wrapper that mimics CRSControlNet interface for from_pretrained loading."""

    def __init__(self, unet, vae, text_encoder, local_adapter,
                 global_content_adapter, global_text_adapter, metadata_emb,
                 scale_factor=0.18215, local_control_scales=None):
        super().__init__()
        self.model = type("Model", (), {"diffusion_model": unet})()
        self.first_stage_model = vae
        self.cond_stage_model = text_encoder
        self.local_adapter = local_adapter
        self.global_content_adapter = global_content_adapter
        self.global_text_adapter = global_text_adapter
        self.metadata_emb = metadata_emb
        self.scale_factor = scale_factor
        self.local_control_scales = local_control_scales or [1.0] * 13

    @torch.no_grad()
    def get_learned_conditioning(self, prompts):
        return self.cond_stage_model(prompts)

    def apply_model(self, x_noisy, t, cond, metadata=None, global_strength=1.0, text_strength=1.0, **kwargs):
        if metadata is None:
            metadata = cond["metadata"]
        metadata_emb = self.metadata_emb(metadata)
        content_t = cond["global_control"][0]
        global_control = self.global_content_adapter(content_t)
        cond_txt = torch.cat(cond["c_crossattn"], 1)
        cond_txt = self.global_text_adapter(cond_txt)
        cond_txt = F.normalize(cond_txt, p=2, dim=-1) * text_strength
        global_control = F.normalize(global_control, p=2, dim=-1) * global_strength
        cond_txt = torch.cat([cond_txt, global_control], dim=1)
        local_control = torch.cat(cond["local_control"], 1)
        local_control = self.local_adapter(x=x_noisy, timesteps=t, context=cond_txt, local_conditions=local_control)
        local_control = [c * s for c, s in zip(local_control, self.local_control_scales)]
        return self.model.diffusion_model(
            x=x_noisy, timesteps=t, metadata=metadata_emb, context=cond_txt,
            local_control=local_control, meta=True,
        )

    def decode_first_stage(self, z):
        z = (1.0 / self.scale_factor) * z
        return self.first_stage_model.decode(z)

    def low_vram_shift(self, is_diffusing):
        if is_diffusing:
            self.model.diffusion_model = self.model.diffusion_model.cuda()
            self.local_adapter = self.local_adapter.cuda()
            self.global_text_adapter = self.global_text_adapter.cuda()
            self.global_content_adapter = self.global_content_adapter.cuda()
            self.first_stage_model = self.first_stage_model.cpu()
            self.cond_stage_model = self.cond_stage_model.cpu()
        else:
            self.model.diffusion_model = self.model.diffusion_model.cpu()
            self.local_adapter = self.local_adapter.cpu()
            self.global_text_adapter = self.global_text_adapter.cpu()
            self.global_content_adapter = self.global_content_adapter.cpu()
            self.first_stage_model = self.first_stage_model.cuda()
            self.cond_stage_model = self.cond_stage_model.cuda()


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
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path], device: Optional[str] = None, **kwargs):
        """Load from a diffusers-format directory (created by convert_to_diffusers.py).

        Args:
            pretrained_model_name_or_path: Path to the diffusers-format directory.
            device: Device to load the model onto.

        Returns:
            HSIGenePipeline instance.
        """
        path = Path(pretrained_model_name_or_path)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(pretrained_model_name_or_path))
        path = path.resolve()

        # Add repo to path for model imports
        sys.path.insert(0, str(path))
        try:
            return cls._load_from_pretrained(path, device, **kwargs)
        finally:
            if str(path) in sys.path:
                sys.path.remove(str(path))

    @classmethod
    def _load_from_pretrained(cls, path: Path, device: Optional[str], **kwargs):
        scheduler = DDIMScheduler.from_pretrained(path / "scheduler")

        def load_component(name: str):
            comp_path = path / name
            with open(comp_path / "config.json") as f:
                cfg = json.load(f)
            target = cfg.pop("_target", None)
            if target:
                cls_ref = _get_class(target)
                comp = cls_ref(**{k: v for k, v in cfg.items() if not k.startswith("_")})
            else:
                raise ValueError(f"No _target in {comp_path / 'config.json'}")
            for wfile in ["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"]:
                wp = comp_path / wfile
                if wp.exists():
                    if wfile.endswith(".safetensors"):
                        from safetensors.torch import load_file
                        state = load_file(str(wp))
                    else:
                        try:
                            state = torch.load(wp, map_location="cpu", weights_only=True)
                        except TypeError:
                            state = torch.load(wp, map_location="cpu")
                    comp.load_state_dict(state, strict=True)
                    break
            comp.eval()
            return comp

        unet = load_component("unet")
        vae = load_component("vae")
        text_encoder = load_component("text_encoder")
        local_adapter = load_component("local_adapter")
        global_content_adapter = load_component("global_content_adapter")
        global_text_adapter = load_component("global_text_adapter")
        metadata_emb = load_component("metadata_encoder")

        with open(path / "model_index.json") as f:
            model_index = json.load(f)
        scale_factor = model_index.get("scale_factor", 0.18215)

        crs_model = _CRSModelWrapper(
            unet=unet, vae=vae, text_encoder=text_encoder,
            local_adapter=local_adapter, global_content_adapter=global_content_adapter,
            global_text_adapter=global_text_adapter, metadata_emb=metadata_emb,
            scale_factor=scale_factor,
        )
        pipe = cls(crs_model=crs_model, scheduler=scheduler)
        if device:
            pipe = pipe.to(device)
        return pipe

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
