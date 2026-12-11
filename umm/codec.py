"""Wan VAE used in the native UMM training and inference paths."""
import torch
from runtime_paths import MODELS
from modeling.vae.wan.vae2_2 import Wan2_2_VAE


class Codec:
    def __init__(self, device):
        self.device = torch.device(device)
        self.vae = Wan2_2_VAE(
            vae_pth=str(MODELS / "Wan2.2_VAE.pth"), device=device, dtype=torch.bfloat16
        )

    @torch.no_grad()
    def encode(self, frames):
        x = torch.from_numpy(frames.copy()).to(self.device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            mean, _ = self.vae.encode(x.bfloat16())
        return mean[0].permute(1, 2, 3, 0).contiguous().float()

    @torch.no_grad()
    def decode(self, z):
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            x = self.vae.decode(z.permute(3, 0, 1, 2)[None].bfloat16())
        return ((x[0].permute(1, 2, 3, 0) + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
