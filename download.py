# Modified from SiT (https://github.com/willisma/SiT), Copyright (c) Meta Platforms, Inc. and affiliates.
# See licenses/LICENSE-SiT.txt for the original license.

"""
Functions for downloading pre-trained SiT models
"""
from torchvision.datasets.utils import download_url
import argparse
import torch
import os


pretrained_models = {'SiT-XL-2-256x256.pt'}


def find_model(model_name):
    """
    Finds a pre-trained SiT model, downloading it if necessary. Alternatively, loads a model from a local path.
    """
    if model_name in pretrained_models:  
        return download_model(model_name)
    else:  
        assert os.path.isfile(model_name), f'Could not find SiT checkpoint at {model_name}'
        # argparse.Namespace is allowed because early checkpoints store the training arguments in that form.
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(model_name, map_location='cpu', weights_only=True)
        if "ema" in checkpoint:  # supports checkpoints from train.py
            checkpoint = checkpoint["ema"]
        return checkpoint


def download_model(model_name):
    """
    Downloads a pre-trained SiT model from the web.
    """
    assert model_name in pretrained_models
    local_path = f'pretrained_models/{model_name}'
    if not os.path.isfile(local_path):
        os.makedirs('pretrained_models', exist_ok=True)
        web_path = f'https://www.dl.dropboxusercontent.com/scl/fi/as9oeomcbub47de5g4be0/SiT-XL-2-256.pt?rlkey=uxzxmpicu46coq3msb17b9ofa&dl=0'
        download_url(web_path, 'pretrained_models', filename=model_name)
    model = torch.load(local_path, map_location='cpu', weights_only=True)
    return model


def load_weights(model, state_dict):
    """
    Load SiT or cfgUP weights into a model. Returns True if the checkpoint contains a trained adapter.
    For an original SiT checkpoint, the adapter is initialized from the final layer.
    """
    # The adapter was called `uncond_eps_predictor` in early checkpoints.
    state_dict = {k.replace('uncond_eps_predictor.', 'adapter.'): v for k, v in state_dict.items()}
    has_adapter = any(k.startswith('adapter.') for k in state_dict)
    if not has_adapter:
        for k in [k for k in state_dict if k.startswith('final_layer.')]:
            state_dict[k.replace('final_layer.', 'adapter.')] = state_dict[k].clone()
    model.load_state_dict(state_dict)
    return has_adapter
