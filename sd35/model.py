"""
cfgUP for Stable Diffusion 3.5. The forward pass follows SD3Transformer2DModel in diffusers.
"""
import copy

import torch
import torch.nn as nn
from diffusers import SD3Transformer2DModel

MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
NEGATIVE_PROMPT = (
    "low quality, bad quality, worst quality, blurry, distorted, deformed, artifacts, "
    "bad anatomy, poorly drawn, text, watermark"
)


class SD3cfgUP(nn.Module):
    """
    Frozen SD3.5 transformer with an adapter that predicts the negative (unconditional) velocity
    from the conditional features. The adapter starts from a copy of the output layers.
    """
    def __init__(self, transformer: SD3Transformer2DModel):
        super().__init__()
        self.transformer = transformer
        self.adapter_norm = copy.deepcopy(transformer.norm_out)
        self.adapter_proj = copy.deepcopy(transformer.proj_out)

        self.transformer.requires_grad_(False)
        self.adapter_norm.requires_grad_(True)
        self.adapter_proj.requires_grad_(True)

    def adapter_parameters(self):
        return list(self.adapter_norm.parameters()) + list(self.adapter_proj.parameters())

    def adapter_state_dict(self):
        return {"adapter_norm": self.adapter_norm.state_dict(), "adapter_proj": self.adapter_proj.state_dict()}

    def load_adapter(self, path):
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        self.adapter_norm.load_state_dict(state_dict["adapter_norm"])
        self.adapter_proj.load_state_dict(state_dict["adapter_proj"])

    def unpatchify(self, x, height, width):
        p, c = self.transformer.config.patch_size, self.transformer.out_channels
        h, w = height // p, width // p
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(self, hidden_states, encoder_hidden_states, pooled_projections, timestep, return_uncond=False):
        height, width = hidden_states.shape[-2:]
        h = self.transformer.pos_embed(hidden_states)
        temb = self.transformer.time_text_embed(timestep, pooled_projections)
        context = self.transformer.context_embedder(encoder_hidden_states)
        for block in self.transformer.transformer_blocks:
            context, h = block(hidden_states=h, encoder_hidden_states=context, temb=temb)

        v_cond = self.transformer.proj_out(self.transformer.norm_out(h, temb))
        v_cond = self.unpatchify(v_cond, height, width)
        if not return_uncond:
            return v_cond
        v_uncond = self.adapter_proj(self.adapter_norm(h, temb))
        return v_cond, self.unpatchify(v_uncond, height, width)
