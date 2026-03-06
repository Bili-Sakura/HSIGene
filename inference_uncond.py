import sys
sys.path.append("./latentdiff")
sys.path.append("./models")
from os.path import join
import utils.config as config
from pipelines import HSIGenePipeline
import einops
import numpy as np
import os
from scipy.io import *
import torch
from PIL import Image
import argparse

def rsshow(I, scale=0.005):
    low, high = np.quantile(I, [scale, 1 - scale])
    I[I > high] = high
    I[I < low] = low
    I = (I - low) / (high - low)
    return I

parser = argparse.ArgumentParser()
parser.add_argument('--num-samples', type=int, default=10)
parser.add_argument('--ddim-steps', type=int, default=50)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--save-dir', type=str, default='save_uncond')
opts = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu

num_samples = opts.num_samples
ddim_steps = opts.ddim_steps
save_dir = opts.save_dir

H=256
W=256

pipe = HSIGenePipeline.from_single_file(
    'configs/inference.yaml',
    'checkpoints/last.ckpt',
    device='cuda',
)

result = pipe(
    prompt='',
    num_samples=num_samples,
    height=H,
    width=W,
    num_inference_steps=ddim_steps,
    global_strength=1.0,
    guidance_scale=1.0,
    save_memory=config.save_memory,
)
results = [(img * 255).clip(0, 255).astype(np.uint8) for img in result.images]


save_path = save_dir
os.makedirs(join(save_path, 'pngs'), exist_ok=True)
os.makedirs(join(save_path, 'mats'), exist_ok=True)


for i, image in enumerate(results):
    savemat(f'{save_path}/mats/hsi_{i}.mat', {'data': image})

    image_rgb = image[..., [20, 12, 4]]
    image_rgb = rsshow(image_rgb, 0.001)
    image_rgb = Image.fromarray((image_rgb*255).astype(np.uint8))
    image_rgb.save(f'{save_path}/pngs/hsi_{i}.png')
