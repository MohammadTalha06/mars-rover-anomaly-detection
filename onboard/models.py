"""Loads DINOv3 (required) and the sky model (optional).
"""
import torch
from transformers import AutoModel

from config import cfg
import horizon_model


class Models:
    def __init__(self, dino, device):
        self.dino = dino
        self.device = device


def load_models(device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[Setup] Device: {device}')

    print(f'[Setup] Loading DINOv3 ({cfg.dino_model_id})...')
    dino = AutoModel.from_pretrained(cfg.dino_model_id).to(device).eval()
    print(f'[Setup] DINOv3 ready '
          f'(patch {cfg.patch}, input {cfg.size}, grid {cfg.grid}x{cfg.grid}).')

    horizon_model.load_horizon_model(device)
    if cfg.horizon_suppression and not horizon_model.is_active(device):
        print('[Setup] NOTE: horizon_suppression=True but the sky/ground '
              'model is unavailable -- nothing will be suppressed this run '
              '(fail-open). Results will match horizon_suppression=False.')

    return Models(dino, device)
