"""HSIGene utilities - no ldm/models imports."""

import math
import torch
import torch.nn as nn
from einops import repeat


def exists(val):
    return val is not None


def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :param repeat_only: if True, just repeat timesteps to fill dim.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    if repeat_only:
        return repeat(timesteps, "b -> b d", d=dim)
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def conv_nd(dims, *args, **kwargs):
    """Create a 1D, 2D, or 3D convolution module."""
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


def linear(*args, **kwargs):
    """Create a linear module."""
    return nn.Linear(*args, **kwargs)


def zero_module(module):
    """Zero out the parameters of a module and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


def checkpoint(func, inputs, params, flag):
    """
    Evaluate a function without caching intermediate activations.
    :param func: the function to evaluate.
    :param inputs: the argument sequence to pass to `func`.
    :param params: a sequence of parameters `func` depends on.
    :param flag: if False, disable gradient checkpointing.
    """
    if flag:
        return _CheckpointFunction.apply(func, len(inputs), *(tuple(inputs) + tuple(params)))
    return func(*inputs)


class _CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])
        ctx.gpu_autocast_kwargs = {
            "enabled": torch.is_autocast_enabled(),
            "dtype": torch.get_autocast_gpu_dtype(),
            "cache_enabled": torch.is_autocast_cache_enabled(),
        }
        with torch.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        return output_tensors

    @staticmethod
    def backward(ctx, *output_grads):
        ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]
        with torch.enable_grad(), torch.cuda.amp.autocast(**ctx.gpu_autocast_kwargs):
            shallow_copies = [x.view_as(x) for x in ctx.input_tensors]
            output_tensors = ctx.run_function(*shallow_copies)
        input_grads = torch.autograd.grad(
            output_tensors,
            ctx.input_tensors + ctx.input_params,
            output_grads,
            allow_unused=True,
        )
        return (None, None) + input_grads


def normalization(channels):
    """Make a standard normalization layer (GroupNorm32)."""
    return GroupNorm32(32, channels)


class GroupNorm32(nn.GroupNorm):
    """GroupNorm that casts to float for forward, then back to input dtype."""

    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal embedding for metadata - uses input device, no .cuda()."""

    def __init__(self, max_value, embedding_dim):
        super().__init__()
        self.max_value = max_value
        self.embedding_dim = embedding_dim
        self.omega = 10000.0

    def forward(self, k):
        # k: (B, metadata_dim)
        device = k.device
        k_normalized = k * self.max_value
        embedding = torch.zeros(
            (k.size(0), k.size(1), self.embedding_dim),
            device=device,
            dtype=k.dtype,
        )
        for j in range(k.size(1)):
            for i in range(self.embedding_dim // 2):
                omega_term = self.omega ** (-2 * i / self.embedding_dim)
                embedding[:, j, 2 * i] = torch.sin(k_normalized[:, j] * omega_term)
                embedding[:, j, 2 * i + 1] = torch.cos(k_normalized[:, j] * omega_term)
        return embedding.view(k.size(0), -1)


def create_condition_vector(embedded_metadata, mlp_models, embedding_dim):
    """Create condition vector from metadata embeddings and MLPs. Uses input device."""
    metadata_embeddings = [
        mlp_models[j](embedded_metadata[:, j * embedding_dim : (j + 1) * embedding_dim])
        for j in range(len(mlp_models))
    ]
    return sum(metadata_embeddings)
