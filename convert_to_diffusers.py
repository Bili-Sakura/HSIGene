#!/usr/bin/env python3
"""
Convert HSIGene from original checkpoint format to diffusers-style format.

The main HSIGene checkpoint (last.ckpt) should be downloaded from:
    https://drive.google.com/file/d/1euJAbsxCgG1wIu_Eh5nPfmiSP9suWsR4/view?usp=drive_link

Note: models/raw/HSIGene contains annotator/auxiliary models only, not the
main diffusion checkpoint.

Usage:
    python convert_to_diffusers.py \\
        --config_path configs/inference.yaml \\
        --ckpt_path checkpoints/last.ckpt \\
        --output_dir /root/worksapce/models/BiliSakura/HSIGene
"""

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file as save_safetensors

# Project root for imports
_script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(_script_dir))


def _to_standard_config(raw):
    """Convert raw {target, params} to standard diffusers-style flat config (plain Python types)."""
    # Force full conversion to plain Python dict (handles nested OmegaConf)
    if hasattr(raw, "to_container"):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, dict):
        raw = {}
    # Extract params from {target, params} structure
    if "params" in raw and raw["params"]:
        params = raw["params"]
    else:
        params = raw
    if hasattr(params, "to_container"):
        params = OmegaConf.to_container(params, resolve=True)
    if not isinstance(params, dict):
        params = dict(params) if params else {}
    params = dict(params)  # copy
    params.pop("target", None)
    params.pop("ckpt_path", None)
    params.pop("ignore_keys", None)
    if "lossconfig" in params:
        params["lossconfig"] = {}
    # Ensure JSON-serializable
    def _sanitize(obj):
        try:
            from omegaconf import DictConfig, ListConfig
            if isinstance(obj, (DictConfig, ListConfig)):
                return _sanitize(OmegaConf.to_container(obj, resolve=True))
        except ImportError:
            pass
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize(x) for x in obj]
        return obj
    return _sanitize(params)


def save_custom_component(component, config, save_path: Path, safe_serialization: bool = True,
                         target: str = None):
    """Save a custom component in diffusers-style (config.json + weights)."""
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    config_to_save = _to_standard_config(config)
    if target:
        config_to_save["_target"] = target  # for from_pretrained
    config_path = save_path / "config.json"
    try:
        with open(config_path, "w") as f:
            json.dump(config_to_save, f, indent=2)
    except (TypeError, ValueError) as e:
        raise RuntimeError(f"Failed to serialize config for {save_path}: {e}") from e

    state_dict = component.state_dict()
    if safe_serialization:
        weights_path = save_path / "diffusion_pytorch_model.safetensors"
        save_safetensors(state_dict, weights_path)
    else:
        weights_path = save_path / "diffusion_pytorch_model.bin"
        torch.save(state_dict, weights_path)


def main():
    parser = argparse.ArgumentParser(description="Convert HSIGene to diffusers format")
    parser.add_argument("--config_path", type=str, required=True,
                        help="Path to model YAML config (e.g. configs/inference.yaml)")
    parser.add_argument("--ckpt_path", type=str, required=True,
                        help="Path to main checkpoint (last.ckpt from GoogleDrive)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory (e.g. /root/worksapce/models/BiliSakura/HSIGene)")
    parser.add_argument("--safe_serialization", action="store_true", default=True,
                        help="Use safetensors (default)")
    parser.add_argument("--no_safe_serialization", action="store_true",
                        help="Use PyTorch .bin instead of safetensors")
    parser.add_argument("--device", type=str, default="cpu", help="Device for loading")
    args = parser.parse_args()

    safe_serialization = not args.no_safe_serialization

    config_path = Path(args.config_path)
    ckpt_path = Path(args.ckpt_path)
    output_dir = Path(args.output_dir)

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Download last.ckpt from "
            "https://drive.google.com/file/d/1euJAbsxCgG1wIu_Eh5nPfmiSP9suWsR4/view?usp=drive_link"
        )

    from models.util import create_model, load_state_dict

    # Patch config: use HuggingFace CLIP ID for conversion (original uses local path)
    config = OmegaConf.load(str(config_path))
    if "cond_stage_config" in config.model.params:
        OmegaConf.update(
            config.model.params.cond_stage_config,
            "params",
            OmegaConf.create({"version": "openai/clip-vit-large-patch14"}),
            merge=True,
        )
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        OmegaConf.save(config, f.name)
        config_path_use = f.name

    print("Loading HSIGene model...")
    model = create_model(config_path_use).cpu()
    state_dict = load_state_dict(str(ckpt_path), location="cpu")
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    config = OmegaConf.load(config_path_use)
    model_config = config.model.params

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {output_dir}...")

    # 1. Scheduler
    scheduler_path = output_dir / "scheduler"
    scheduler_path.mkdir(parents=True, exist_ok=True)
    scheduler_cfg = {
        "num_train_timesteps": model.num_timesteps,
        "beta_start": float(model.linear_start),
        "beta_end": float(model.linear_end),
        "beta_schedule": "scaled_linear",
        "clip_sample": False,
        "set_alpha_to_one": False,
        "prediction_type": "epsilon",
        "timestep_spacing": "leading",
    }
    with open(scheduler_path / "scheduler_config.json", "w") as f:
        json.dump(scheduler_cfg, f, indent=2)
    from diffusers import DDIMScheduler
    scheduler = DDIMScheduler(**scheduler_cfg)
    scheduler.save_pretrained(scheduler_path)
    print(f"  Saved scheduler -> {scheduler_path}")

    def _extract_params(cfg):
        """Extract params dict from OmegaConf config, ensuring plain Python types."""
        if cfg is None:
            return {}
        d = OmegaConf.to_container(cfg, resolve=True)
        if isinstance(d, dict) and "params" in d and d["params"]:
            d = d["params"]
        return d if isinstance(d, dict) else {}

    def _save_component(component, config_dict, save_path):
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        with open(save_path / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        state_dict = component.state_dict()
        if safe_serialization:
            save_safetensors(state_dict, save_path / "diffusion_pytorch_model.safetensors")
        else:
            torch.save(state_dict, save_path / "diffusion_pytorch_model.bin")

    # 2. UNet (HSIGeneUNet = LocalControlUNetModel)
    unet = model.model.diffusion_model
    unet_cfg = {"_target": "hsigene.HSIGeneUNet", **_extract_params(model_config.unet_config)}
    unet_cfg.pop("target", None)
    _save_component(unet, unet_cfg, output_dir / "unet")
    print(f"  Saved unet -> {output_dir / 'unet'}")

    # 3. VAE (HSIGeneAutoencoderKL with diffusers-style config)
    vae = model.first_stage_model
    fs_params = _extract_params(model_config.first_stage_config)
    ddconfig = fs_params.get("ddconfig", fs_params)
    if hasattr(ddconfig, "to_container"):
        ddconfig = OmegaConf.to_container(ddconfig, resolve=True)
    ch = ddconfig.get("ch", 64)
    ch_mult = ddconfig.get("ch_mult", [1, 2, 4])
    vae_cfg = {
        "_target": "hsigene.HSIGeneAutoencoderKL",
        "in_channels": ddconfig.get("in_channels", 48),
        "out_channels": ddconfig.get("out_ch", 48),
        "latent_channels": ddconfig.get("z_channels", 96),
        "embed_dim": fs_params.get("embed_dim", 4),
        "block_out_channels": [ch * m for m in ch_mult],
        "num_res_blocks": ddconfig.get("num_res_blocks", 4),
        "attn_resolutions": ddconfig.get("attn_resolutions", [16, 32, 64]),
        "dropout": ddconfig.get("dropout", 0.0),
        "double_z": ddconfig.get("double_z", True),
        "resolution": ddconfig.get("resolution", 256),
    }
    _save_component(vae, vae_cfg, output_dir / "vae")
    print(f"  Saved vae -> {output_dir / 'vae'}")

    # 4. Text encoder (CLIP)
    text_encoder = model.cond_stage_model
    te_config = OmegaConf.to_container(model_config.cond_stage_config.params or {}, resolve=True)
    if not isinstance(te_config, dict):
        te_config = {}
    te_config.setdefault("version", "openai/clip-vit-large-patch14")
    save_path_te = output_dir / "text_encoder"
    save_path_te.mkdir(parents=True, exist_ok=True)
    with open(save_path_te / "config.json", "w") as f:
        json.dump({"_target": "hsigene.CLIPTextEncoder", **te_config}, f, indent=2)
    state_dict = text_encoder.state_dict()
    if safe_serialization:
        save_safetensors(state_dict, save_path_te / "diffusion_pytorch_model.safetensors")
    else:
        torch.save(state_dict, save_path_te / "diffusion_pytorch_model.bin")
    print(f"  Saved text_encoder -> {output_dir / 'text_encoder'}")

    # 5. Local adapter
    la_cfg = {"_target": "hsigene.LocalAdapter", **_extract_params(model_config.local_control_config)}
    _save_component(model.local_adapter, la_cfg, output_dir / "local_adapter")
    print(f"  Saved local_adapter -> {output_dir / 'local_adapter'}")

    # 6. Global content adapter
    gca_cfg = {"_target": "hsigene.GlobalContentAdapter", **_extract_params(model_config.global_content_control_config)}
    _save_component(model.global_content_adapter, gca_cfg, output_dir / "global_content_adapter")
    print(f"  Saved global_content_adapter -> {output_dir / 'global_content_adapter'}")

    # 7. Global text adapter
    gta_cfg = {"_target": "hsigene.GlobalTextAdapter", **_extract_params(model_config.global_text_control_config)}
    _save_component(model.global_text_adapter, gta_cfg, output_dir / "global_text_adapter")
    print(f"  Saved global_text_adapter -> {output_dir / 'global_text_adapter'}")

    # 8. Metadata encoder
    meta_cfg = {"_target": "hsigene.metadata_embeddings", **_extract_params(model_config.metadata_config)}
    _save_component(model.metadata_emb, meta_cfg, output_dir / "metadata_encoder")
    print(f"  Saved metadata_encoder -> {output_dir / 'metadata_encoder'}")

    # 9. model_index.json
    scale_factor = float(model.scale_factor) if hasattr(model.scale_factor, "item") else model.scale_factor
    model_index = {
        "_class_name": "HSIGenePipeline",
        "_diffusers_version": "0.25.0",
        "scheduler": ["diffusers", "DDIMScheduler"],
        "unet": ["hsigene", "HSIGeneUNet"],
        "vae": ["hsigene", "HSIGeneAutoencoderKL"],
        "text_encoder": ["hsigene", "CLIPTextEncoder"],
        "local_adapter": ["hsigene", "LocalAdapter"],
        "global_content_adapter": ["hsigene", "GlobalContentAdapter"],
        "global_text_adapter": ["hsigene", "GlobalTextAdapter"],
        "metadata_encoder": ["hsigene", "metadata_embeddings"],
        "scale_factor": scale_factor,
        "conditioning_key": "crossattn",
    }
    with open(output_dir / "model_index.json", "w") as f:
        json.dump(model_index, f, indent=2)
    print(f"  Saved model_index.json")

    # 10. Copy hsigene package and pipeline wrapper (no ldm/models)
    hsigene_src = _script_dir / "hsigene"
    if not hsigene_src.exists():
        hsigene_src = _script_dir.parent.parent / "models" / "BiliSakura" / "HSIGene" / "hsigene"
    if hsigene_src.exists():
        shutil.copytree(hsigene_src, output_dir / "hsigene", dirs_exist_ok=True)
        print(f"  Saved hsigene/")
    else:
        raise FileNotFoundError(
            "hsigene package not found. Copy it to projects/HSIGene-Diffusers/hsigene/ or run from workspace."
        )

    # Thin pipeline wrapper for from pipeline_hsigene import HSIGenePipeline
    pipeline_wrapper = '''"""HSIGene pipeline - re-export from hsigene package."""
import sys
from pathlib import Path
_path = Path(__file__).resolve().parent
if str(_path) not in sys.path:
    sys.path.insert(0, str(_path))
from hsigene import HSIGenePipeline
__all__ = ["HSIGenePipeline"]
'''
    (output_dir / "pipeline_hsigene.py").write_text(pipeline_wrapper)
    print(f"  Saved pipeline_hsigene.py")

    # Requirements for inference (diffusers + standard deps only)
    req = """# HSIGene inference - no external project needed
diffusers>=0.25.0
transformers>=4.28.0
torch
einops
safetensors
"""
    (output_dir / "requirements.txt").write_text(req)
    print(f"  Saved requirements.txt")

    print(f"\nDone! Diffusers-format model saved to {output_dir}")
    print("Load with: HSIGenePipeline.from_pretrained('<path>')")


if __name__ == "__main__":
    main()
