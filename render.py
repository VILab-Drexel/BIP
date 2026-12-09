"""Render frontal portraits from the raw ArcFace embeddings stored in the s_raw field of an allocation archive."""
import argparse
import os

import numpy as np

import torch
from diffusers.models import ControlNetModel
from PIL import Image
from tqdm import tqdm

from pipeline_gapgen import StableDiffusionXLInstantIDPipeline, draw_kps


ARCFACE_DST_112 = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def default_kps(w=1024, h=1024, face_scale=0.28, y_offset_frac=-0.05):
    centered = ARCFACE_DST_112 - ARCFACE_DST_112.mean(axis=0, keepdims=True)
    scale = (face_scale * min(w, h)) / (ARCFACE_DST_112[:, 1].max() - ARCFACE_DST_112[:, 1].min())
    return centered * scale + np.array([[w/2.0, h/2.0 + y_offset_frac*h]], dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz_files', nargs='+', required=True,
                   help='One or more .npz files containing s_raw embeddings.')
    p.add_argument('--controlnet', default='checkpoints/ControlNetModel', help='IdentityNet model directory')
    p.add_argument('--base_model', default='SG161222/RealVisXL_V5.0')
    p.add_argument('--checkpoint', '--ip_adapter', metavar='FILE', default='checkpoints/gapgen.bin',
                   help='Path to the GapGen checkpoint (default: %(default)s)')
    p.add_argument('--out_dir', default='outputs/portraits')
    p.add_argument('--n', type=int, default=None,
                   help='Number of images per npz file. Default = all.')
    p.add_argument('--start_idx', type=int, default=0,
                   help='Start index (inclusive) within s_raw.')
    p.add_argument('--end_idx', type=int, default=None,
                   help='End index (exclusive) within s_raw. Default = start_idx + n or len(s_raw).')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--guidance_scale', type=float, default=3.0)
    p.add_argument('--canvas', type=int, default=1024)
    p.add_argument('--prompt',
                   default='candid color portrait photo of a person, natural lighting')
    p.add_argument('--neg_prompt',
                   default='(lowres, low quality, worst quality:1.2), (text:1.5), '
                           '(watermark:1.5), (logo:1.4), cartoon, illustration, anime, '
                           'painting, CGI, 3D render, octane render, smooth skin, airbrushed, '
                           'plastic skin, oily skin, shiny skin, glossy, overprocessed, '
                           'oversaturated, deformed, ugly, disfigured, monochrome, black and white')
    args = p.parse_args()
    if not os.path.isfile(args.checkpoint):
        p.error(f'Checkpoint file not found: {args.checkpoint}')

    os.makedirs(args.out_dir, exist_ok=True)


    print(f"Loading pipeline (base: {args.base_model}) ...")
    controlnet = ControlNetModel.from_pretrained(args.controlnet, torch_dtype=torch.float16)
    pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
        args.base_model, controlnet=controlnet, torch_dtype=torch.float16,
        variant="fp16")
    pipe.cuda()
    pipe.load_ip_adapter_instantid(args.checkpoint)

    kps = default_kps(args.canvas, args.canvas)
    kps_image = draw_kps(Image.new('RGB', (args.canvas, args.canvas)), kps)

    for npz_path in args.npz_files:
        print(f"Loading {npz_path}")

        d = np.load(npz_path)
        s_raw = d['s_raw'].astype(np.float32)
        if s_raw.ndim != 2 or s_raw.shape[1] != 512:
            p.error(f'{npz_path}: expected s_raw with shape (N, 512)')
        if args.start_idx < 0 or (args.n is not None and args.n < 1) or (args.end_idx is not None and args.end_idx < args.start_idx):
            p.error('Invalid index range')

        start = args.start_idx
        if args.end_idx is not None:
            end = min(args.end_idx, len(s_raw))
        elif args.n is not None:
            end = min(start + args.n, len(s_raw))
        else:
            end = len(s_raw)
        print(f"  generating indices [{start}, {end})  ({end - start} images)")

        subdir_name = os.path.splitext(os.path.basename(npz_path))[0]
        img_dir = os.path.join(args.out_dir, subdir_name)
        os.makedirs(img_dir, exist_ok=True)

        existing = set(os.listdir(img_dir))

        for i in tqdm(range(start, end), desc=f"{subdir_name}[{start}:{end}]",
                      mininterval=30, maxinterval=60):
            img_name = f'{i:06d}.jpg'
            if img_name in existing:
                continue

            emb = s_raw[i]
            generator = torch.Generator('cuda').manual_seed(args.seed + i)
            img = pipe(
                prompt=args.prompt, negative_prompt=args.neg_prompt,
                image_embeds=emb, image=kps_image,
                controlnet_conditioning_scale=0.8, ip_adapter_scale=0.8,
                num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
                generator=generator,
            ).images[0]

            path = os.path.join(img_dir, img_name)
            temp = f'{path}.{os.getpid()}.tmp'
            try:
                img.save(temp, format='JPEG', quality=95)
                os.replace(temp, path)
            finally:
                if os.path.exists(temp):
                    os.unlink(temp)

        print(f"  Done. Images saved to {img_dir}")


if __name__ == '__main__':
    main()
