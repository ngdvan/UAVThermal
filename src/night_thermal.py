"""Local inference for the reviewed ThermalGen-B/2 checkout."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_REVISION = "8df3bbd9e396a4667202b850414711195f2634d5"
SOURCE_REVISION = "681f8f96be1bb55779b49e10af0a273ff8e74895"


class ThermalGenerator:
    def __init__(self, width=160, height=128, steps=8, seed=42, device="cuda:0"):
        import torch
        from safetensors.torch import load_model

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("ThermalGen requires a CUDA-enabled PyTorch installation")
        self.torch = torch
        self.size = (height, width)
        self.seed = seed
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        sys.path.insert(0, str(ROOT / "checkpoints/thermalgen-code"))
        from thermalgen_demo import AutoencoderKL, ThermalGenSIT

        checkpoint = ROOT / "checkpoints/thermalgen-b"
        config = json.loads((checkpoint / "config.json").read_text())["model_config"]
        vae = AutoencoderKL.from_pretrained(
            ROOT / "checkpoints/sd-vae-ema", local_files_only=True, use_safetensors=True, low_cpu_mem_usage=False
        )
        with patch.object(AutoencoderKL, "from_pretrained", return_value=vae):
            self.model = ThermalGenSIT(config).eval()
        load_model(self.model, checkpoint / "model.safetensors", strict=True, device="cpu")
        self.model.to(self.device)
        self.sample = self.model.sampler.sample_ode(sampling_method="euler", num_steps=steps + 1)
        self.label = torch.tensor([1000], device=self.device)

    def __call__(self, rgb):
        torch = self.torch
        model = self.model
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected H×W×3 uint8 RGB")
        source_size = rgb.shape[:2]
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        with torch.inference_mode():
            image = torch.from_numpy(rgb).to(device=self.device, dtype=torch.float32)
            image = image.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1
            image = torch.nn.functional.interpolate(
                image, size=self.size, mode="bilinear", align_corners=False, antialias=True
            )
            latent = model.RGB_vae.encode(image).latent_dist.mode() * model.RGB_normalizer
            noise = torch.randn(latent.shape, device=self.device, generator=generator)
            sampled = self.sample(noise, model.ema.forward, y=self.label, x_RGB=latent)[-1]
            thermal = model.thermal_vae.decode(sampled / model.thermal_normalizer).sample
            if thermal.shape != (1, 1, *self.size) or not torch.isfinite(thermal).all().item():
                raise RuntimeError(f"Unexpected ThermalGen output {thermal.shape}")
            thermal = torch.nn.functional.interpolate(
                thermal, size=source_size, mode="bilinear", align_corners=False
            )
            return ((thermal[0, 0] * .5 + .5).clamp(0, 1) * 255).round().byte().cpu().numpy()
