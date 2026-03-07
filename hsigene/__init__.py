"""HSIGene - self-contained package for hyperspectral image generation. No ldm/models deps."""

from hsigene.adapters import (
    LocalAdapter,
    LocalControlUNetModel,
    GlobalContentAdapter,
    GlobalTextAdapter,
    MetadataMLP,
    metadata_embeddings,
)
from hsigene.autoencoder import HSIGeneAutoencoderKL
from hsigene.pipeline import HSIGenePipeline
from hsigene.text_encoder import CLIPTextEncoder

# Alias for UNet
HSIGeneUNet = LocalControlUNetModel

__all__ = [
    "HSIGeneUNet",
    "HSIGeneAutoencoderKL",
    "LocalAdapter",
    "GlobalContentAdapter",
    "GlobalTextAdapter",
    "metadata_embeddings",
    "CLIPTextEncoder",
    "HSIGenePipeline",
]
