"""Smoke test and benchmark for sd-turbo + taesd img2img, without the web app.

python server/smoke_sdturbo.py input.jpg output.png [--dtype float32] [--guidance 1.1]
"""

import argparse
import time

import numpy as np
import torch
from diffusers import AutoencoderTiny, AutoPipelineForImage2Image
from PIL import Image, ImageOps

from device import device

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--prompt", default="oil painting of a cat, thick brush strokes")
parser.add_argument("--dtype", default="float16", choices=["float32", "float16"])
parser.add_argument("--guidance", type=float, default=1.0)  # same as the app
parser.add_argument("--frames", type=int, default=20)
args = parser.parse_args()
dtype = getattr(torch, args.dtype)

pipe = AutoPipelineForImage2Image.from_pretrained(
    "stabilityai/sd-turbo", safety_checker=None
)
pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd")
pipe.to(device=device, dtype=dtype)
pipe.set_progress_bar_config(disable=True)

image = ImageOps.fit(Image.open(args.input).convert("RGB"), (512, 512))


def frame() -> Image.Image:
    # 2 steps at strength 0.5 = 1 denoising step, the app's defaults.
    # PIL output copies to the CPU, so the timing includes all GPU work.
    return pipe(
        prompt=args.prompt,
        negative_prompt="blurry, low quality",
        image=image,
        generator=torch.manual_seed(2159232),
        strength=0.5,
        num_inference_steps=2,
        guidance_scale=args.guidance,
        output_type="pil",
    ).images[0]


for _ in range(3):
    frame()
times = []
for _ in range(args.frames):
    start = time.perf_counter()
    out = frame()
    times.append(time.perf_counter() - start)

out.save(args.output)
pixels = np.asarray(out)
print(
    f"{device} {args.dtype} guidance={args.guidance}: "
    f"{np.mean(times):.3f} s/frame avg, {np.min(times):.3f} min, "
    f"{np.max(times):.3f} max, {1 / np.mean(times):.1f} FPS"
)
print(f"pixels: mean={pixels.mean():.1f} std={pixels.std():.1f}")
assert pixels.std() > 10, "output is black or flat"
