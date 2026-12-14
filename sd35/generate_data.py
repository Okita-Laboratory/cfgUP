"""
Generates the training images for the adapter with the original SD3.5 pipeline (standard CFG).
"""
import argparse
import json
import os
import random

import torch
from diffusers import StableDiffusion3Pipeline
from tqdm.auto import tqdm

from model import MODEL_ID, NEGATIVE_PROMPT


def main(args):
    with open(args.pairs, encoding="utf-8") as f:
        pairs = json.load(f)
    random.seed(args.seed)
    pairs = random.sample(pairs, min(args.num_samples, len(pairs)))

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "pairs.json"), "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=4)

    pipe = StableDiffusion3Pipeline.from_pretrained(args.model_id, torch_dtype=torch.float16).to("cuda")
    for item in tqdm(pairs, desc="Generating images"):
        path = os.path.join(args.output_dir, f"gen_{os.path.basename(item['image_path'])}")
        if os.path.exists(path):
            continue
        image = pipe(
            prompt=item["prompt"],
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=args.num_steps,
            guidance_scale=args.cfg_scale,
        ).images[0]
        image.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--pairs", type=str, default="coco_dataset/image_prompt_pairs.json")
    parser.add_argument("--output-dir", type=str, default="sd35_generated")
    parser.add_argument("--num-samples", type=int, default=10_000)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
