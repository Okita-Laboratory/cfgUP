## Efficient Inference for Flow Matching via Unified Path CFG

### <a href="https://link.springer.com/chapter/10.1007/978-981-92-1465-5_14"><img src="https://img.shields.io/static/v1?label=Paper&message=Springer&color=white" alt="Paper"></a> <a href="./"><img src="https://img.shields.io/static/v1?label=Code&message=Github&color=white&logo=github" alt="Code"></a> <a href="https://kosuke-ukita.github.io/assets/slides/PAKDD2026.pdf"><img src="https://img.shields.io/static/v1?label=Slides&message=PDF&color=blue" alt="Slides"></a>

**PAKDD 2026 Oral Presentation**<br>
This repo contains PyTorch model definitions and training/sampling code for our paper presented at PAKDD 2026 as an oral presentation.

> [**Efficient Inference for Flow Matching via Unified Path CFG**](https://link.springer.com/chapter/10.1007/978-981-92-1465-5_14)<br>
> Kosuke Ukita, Tsuyoshi Okita
> <br>Kyushu Institute of Technology<br>

Classifier-Free Guidance (CFG) is indispensable for high-fidelity image generation in generative models such as Flow Matching. However, CFG suffers from a severe drawback: it necessitates two forward passes—conditional and unconditional—per step, doubling the inference computational cost. In this paper, we propose CFG with Unified Path (**cfgUP**) to halve this inference cost. Built on the hypothesis that the internal representations of a conditional path contain sufficient information to reconstruct unconditional predictions, we introduce a lightweight adapter—comprising less than 1% of total parameters—attached to a frozen backbone model. This enables the computation of the CFG term within a single forward pass. Evaluations on ImageNet demonstrate that cfgUP effectively doubles inference speed while maintaining generation quality (FID). Furthermore, our method requires no retraining of the backbone model and can be trained efficiently on a single GPU, significantly enhancing the practicality of large-scale generative models.

<img src="./assets/cfgUP.png" alt="Overview of cfgUP" width="100%"/>

## Method

cfgUP estimates the unconditional prediction from the features of the conditional path, so the guided velocity is computed in a single pass:

$$\tilde{v}(x_t, c) = s \cdot F_f(h, c) + (1 - s) \cdot A_\phi(h, c), \qquad h = F_b(x_t, c)$$

Here $F_b$ and $F_f$ are the Transformer blocks and the final layer of the frozen backbone, $A_\phi$ is the trained adapter, and $s$ is the guidance scale.

- **No backbone retraining.** Only the adapter is trained (less than 1% of the backbone parameters; 2.69M, or 0.39%, for SiT-XL/2).
- **Adjustable guidance.** The scale $s$ can still be changed at inference time.
- **Low training cost.** About 10 hours on a single NVIDIA A100 (40GB) with a random 10% subset of ImageNet-1k.

## Setup

```bash
git clone https://github.com/Okita-Laboratory/cfgUP.git
cd cfgUP
pip install -r requirements.txt
```

We used Python 3.12, PyTorch 2.6.0 (CUDA 12.6), timm 1.0.22, diffusers 0.35.2 and torchdiffeq 0.2.5.

**Data.** Training needs the ImageNet-1k training set in the `ImageFolder` layout (`train/<class>/<image>.JPEG`). Sampling does not need any data.

**Backbone.** The pre-trained SiT-XL/2 (256×256) is downloaded to `pretrained_models/` on first use. For other model sizes, pass a local SiT checkpoint with `--ckpt`.

## Training

Train the adapter for SiT-XL/2 on a random 10% subset of ImageNet-1k with a single GPU:

```bash
torchrun --nnodes=1 --nproc_per_node=1 train.py \
    --data-path /path/to/ImageNet-1k/train \
    --model SiT-XL/2 \
    --data-fraction 0.1 \
    --epochs 10 \
    --global-batch-size 32 \
    --lr 1e-3
```

Checkpoints are written to `results/<run>/checkpoints/`. Each one contains the frozen backbone and the adapter, so it can be used directly for sampling. To train on the full dataset, use `--data-fraction 1.0 --lr 1e-4`. To log to Weights & Biases, set `WANDB_KEY`, `ENTITY` and `PROJECT` and add `--wandb`.

> **Note on the learning rate.** The paper reports a learning rate of 1e-4. This is the value used for the full-dataset run. The 10% subset run used 1e-3, as in the command above.

## Pre-trained weights

The trained adapter for SiT-XL/2 will be released.

## Sampling

```bash
# cfgUP (single pass)
python sample.py ODE --model SiT-XL/2 --method cfgup --cfg-scale 2.0 --ckpt /path/to/checkpoint.pt

# Standard CFG (two passes), using the pre-trained SiT-XL/2
python sample.py ODE --model SiT-XL/2 --method cfg --cfg-scale 1.5
```

The images are saved to `sample.png`. The default solver is Dopri5 with `atol = rtol = 1e-2`; change it with `--sampling-method`, `--atol` and `--rtol`.

## Evaluation

Generate 50,000 images and pack them into an `.npz` file:

```bash
torchrun --nnodes=1 --nproc_per_node=1 sample_ddp.py ODE \
    --model SiT-XL/2 \
    --method cfgup \
    --cfg-scale 2.0 \
    --num-fid-samples 50000 \
    --per-proc-batch-size 50 \
    --atol 1e-4 --rtol 1e-4 \
    --ckpt /path/to/checkpoint.pt
```

Then compute FID, sFID, IS, Precision and Recall with the [ADM evaluation suite](https://github.com/openai/guided-diffusion/tree/main/evaluations), using `VIRTUAL_imagenet256_labeled.npz` as the reference batch:

```bash
python evaluator.py VIRTUAL_imagenet256_labeled.npz samples/<run>.npz
```

## Stable Diffusion 3.5

`sd35/` contains the code for the text-to-image experiment with Stable Diffusion 3.5 Medium (Appendix 2 of the paper). Accept the license on the [model page](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and log in with `hf auth login` first.

```bash
# 1. Download COCO 2014 (val) and collect the captions
python sd35/prepare_coco.py

# 2. Generate 10,000 training images with the original model
python sd35/generate_data.py

# 3. Train the adapter
accelerate launch sd35/train.py

# 4. Generate an image with cfgUP, or with standard CFG
python sd35/sample.py --method cfgup --cfg-scale 7.0 --ckpt results/sd35/adapter_008500.pt
python sd35/sample.py --method cfg --cfg-scale 4.0
```

The adapter is trained to predict the output for a fixed negative prompt (`NEGATIVE_PROMPT` in `sd35/model.py`).

## Code structure

| File | Description |
|---|---|
| `models.py` | SiT with the cfgUP adapter (`forward_with_cfgup`) and standard CFG (`forward_with_cfg`) |
| `train.py` | Adapter training |
| `sample.py` | Generates a small grid of images |
| `sample_ddp.py` | Generates images for FID evaluation |
| `transport/` | Flow matching paths and ODE/SDE solvers (from SiT) |
| `sd35/` | cfgUP for Stable Diffusion 3.5 |

## Results

Class-conditional ImageNet 256×256, SiT-XL/2. Values are from the paper.

| Method | ODE solver | FID-50k ↓ | NFE ↓ | Latency (s/img) ↓ | Speedup ↑ |
|---|---|---|---|---|---|
| SiT-XL/2 (cfg=1.5) | Euler | 2.15 | 500 | 17.71 | 1.0× |
| SiT-XL/2 (without CFG) | Euler | 9.35 | 250 | 8.857 | 2.0× |
| SiT-XL/2 (cfg=1.5) | Dopri5 | – | 40–50 | 1.855 | 9.5× |
| **SiT-XL/2 + cfgUP** | Dopri5 | 3.47 | 20–25 | 0.9692 | 18.3× |

Dopri5 uses `atol = rtol = 1e-2`. With `atol = rtol = 1e-4` and s = 2.0, cfgUP reaches an FID-50k of 3.16. NFE counts every pass through the Transformer blocks, so standard CFG counts twice per evaluation.

Text-to-image generation on 10,000 COCO prompts, Stable Diffusion 3.5 Medium:

| Method | FID ↓ | IS ↑ | CLIP score ↑ | Latency (s/img) ↓ |
|---|---|---|---|---|
| Standard CFG | 23.56 | 40.16 | 31.85 | 9.23 |
| cfgUP | 37.62 | 25.49 | 29.92 | 4.77 |

ImageNet samples from SiT-XL/2 with the same seeds (top: baseline, bottom: cfgUP):

<p align="center"><img src="assets/sample.jpg" width="100%" alt="Samples from the baseline (top) and cfgUP (bottom)"></p>

## Citation

```bibtex
@inproceedings{ukita2026efficient,
  title     = {Efficient Inference for Flow Matching via Unified Path {CFG}},
  author    = {Ukita, Kosuke and Okita, Tsuyoshi},
  booktitle = {Proceedings of the 30th Pacific-Asia Conference on Knowledge Discovery and Data Mining (PAKDD 2026)},
  pages     = {172--185},
  publisher = {Springer},
  year      = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE). It is based on [SiT](https://github.com/willisma/SiT), which is also under the MIT License ([licenses/LICENSE-SiT.txt](licenses/LICENSE-SiT.txt)).

## Acknowledgements

We thank the authors of [SiT](https://github.com/willisma/SiT), [DiT](https://github.com/facebookresearch/DiT) and [ADM](https://github.com/openai/guided-diffusion) for releasing their code.
