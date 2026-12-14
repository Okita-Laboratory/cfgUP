"""
Generates an image with Stable Diffusion 3.5, using cfgUP or standard CFG.
"""
import argparse
import time

import torch
from diffusers import StableDiffusion3Pipeline

from model import MODEL_ID, SD3cfgUP


@torch.no_grad()
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    pipe = StableDiffusion3Pipeline.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    model = SD3cfgUP(pipe.transformer)
    if args.method == "cfgup":
        assert args.ckpt is not None, "--method cfgup needs an adapter trained with train.py (--ckpt)."
        model.load_adapter(args.ckpt)
    model.eval().to(device, dtype=dtype)

    def encode(prompt):
        embeds, _, pooled, _ = pipe.encode_prompt(
            prompt=prompt, prompt_2=prompt, prompt_3=prompt, device=device, do_classifier_free_guidance=False
        )
        return embeds.to(dtype), pooled.to(dtype)

    cond, cond_pooled = encode(args.prompt)
    uncond, uncond_pooled = encode("")

    size = args.image_size // pipe.vae_scale_factor
    generator = torch.Generator(device=device).manual_seed(args.seed)
    x = torch.randn(
        (1, pipe.transformer.config.in_channels, size, size), generator=generator, device=device, dtype=dtype
    )
    pipe.scheduler.set_timesteps(args.num_steps, device=device)

    start = time.perf_counter()
    for t in pipe.scheduler.timesteps:
        ts = t.unsqueeze(0)
        if args.method == "cfgup":
            v_cond, v_uncond = model(x, cond, cond_pooled, ts, return_uncond=True)
        else:
            v_cond = model(x, cond, cond_pooled, ts)
            v_uncond = model(x, uncond, uncond_pooled, ts)
        v = v_uncond + args.cfg_scale * (v_cond - v_uncond)
        x = pipe.scheduler.step(v, t, x).prev_sample

    x = x / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    image = pipe.vae.decode(x, return_dict=False)[0]
    pipe.image_processor.postprocess(image, output_type="pil")[0].save(args.output)
    print(f"Sampling took {time.perf_counter() - start:.2f} seconds. Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--method", type=str, choices=["cfgup", "cfg"], default="cfgup")
    parser.add_argument("--ckpt", type=str, default=None, help="Adapter checkpoint from train.py")
    parser.add_argument("--prompt", type=str, default="A close up of a clear vase with flowers.")
    parser.add_argument("--cfg-scale", type=float, default=7.0)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="sample_sd35.png")
    main(parser.parse_args())
