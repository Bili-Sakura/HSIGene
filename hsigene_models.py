"""
HSIGene model classes with diffusers-style config.

Provides HSIGeneAutoencoderKL and HSIGeneUNet that accept diffusers-style
config (in_channels, out_channels, latent_channels, etc.) for compatibility
with diffusers pipelines.

Requires: this directory on sys.path (so ldm/ and models/ are importable).
"""

# LDM and models live in same model repo - import after path is set
from ldm.models.autoencoder import AutoencoderKL as _LDMAutoencoderKL
from models.local_adapter import LocalControlUNetModel, LocalAdapter
from models.global_adapter import GlobalContentAdapter, GlobalTextAdapter
from models.metadata_embedding import metadata_embeddings


class HSIGeneAutoencoderKL(_LDMAutoencoderKL):
    """
    HSIGene VAE with diffusers-style config.
    Accepts in_channels, out_channels, latent_channels, block_out_channels.
    """

    def __init__(
        self,
        in_channels: int = 48,
        out_channels: int = 48,
        latent_channels: int = 96,
        embed_dim: int = 4,
        block_out_channels: tuple = (64, 128, 256),
        num_res_blocks: int = 4,
        attn_resolutions: tuple = (16, 32, 64),
        dropout: float = 0.0,
        double_z: bool = True,
        resolution: int = 256,
        **kwargs,
    ):
        ch = block_out_channels[0]
        ch_mult = tuple(block_out_channels[i] // ch for i in range(len(block_out_channels)))
        ddconfig = dict(
            double_z=double_z,
            z_channels=latent_channels,
            resolution=resolution,
            in_channels=in_channels,
            out_ch=out_channels,
            ch=ch,
            ch_mult=list(ch_mult),
            num_res_blocks=num_res_blocks,
            attn_resolutions=list(attn_resolutions),
            dropout=dropout,
        )
        lossconfig = {"target": "torch.nn.Identity", "params": {}}
        super().__init__(ddconfig=ddconfig, lossconfig=lossconfig, embed_dim=embed_dim, **kwargs)


# Alias for UNet - LocalControlUNetModel with metadata + local_control
HSIGeneUNet = LocalControlUNetModel

__all__ = [
    "HSIGeneAutoencoderKL",
    "HSIGeneUNet",
    "LocalAdapter",
    "GlobalContentAdapter",
    "GlobalTextAdapter",
    "metadata_embeddings",
]
