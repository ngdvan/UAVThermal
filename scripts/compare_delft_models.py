"""Generate matched ThermalGen and TherA images from a frozen Delft capture set."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.night_thermal import MODEL_REVISION, SOURCE_REVISION, ThermalGenerator
from src.thera import make_scheduler, text_adapter_class


class TheraGenerator:
    def __init__(self):
        self.device = torch.device("cuda:0")
        root = ROOT / "checkpoints/thera"
        checkpoint = torch.load(root / "model.pt", weights_only=True, mmap=True, map_location="cpu")
        with torch.device("meta"):
            self.unet = UNet2DConditionModel.from_config(
                UNet2DConditionModel.load_config(root / "merged_models/unet"), in_channels=8)
            adapter_class = text_adapter_class(ROOT / "data/thera-textadapter.py")
            adapter = adapter_class.from_config(adapter_class.load_config(root / "merged_models/adapter"))
        self.unet.load_state_dict(checkpoint["unet"], strict=True, assign=True)
        adapter.load_state_dict({k.removeprefix("adapter."): v
                                 for k, v in checkpoint["llava_adapter"].items()
                                 if k.startswith("adapter.")}, strict=True, assign=True)
        self.unet.eval().to(self.device)
        adapter.eval().to(self.device)
        self.vae = AutoencoderKL.from_pretrained(root / "stable-diffusion/vae",
                                                 local_files_only=True, use_safetensors=True).eval().to(self.device)
        night = torch.load(root / "palettes/NIGHT.pt", weights_only=True, map_location=self.device)
        with torch.inference_mode():
            self.token = adapter(night.float().reshape(1, -1, 4096)).sample
        self.empty = torch.zeros_like(self.token)
        self.schedule = root / "stable-diffusion/scheduler/scheduler_config.json"

    @torch.inference_mode()
    def __call__(self, rgb, seed):
        image = torch.from_numpy(rgb).to(self.device, dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1
        image = torch.nn.functional.interpolate(image, size=(128, 160), mode="bilinear",
                                                align_corners=False, antialias=True)
        scale = self.vae.config.scaling_factor
        rgb_latents = self.vae.encode(image).latent_dist.mode() * scale
        state = torch.randn(rgb_latents.shape, device=self.device,
                            generator=torch.Generator(device=self.device).manual_seed(seed))
        scheduler = make_scheduler(self.schedule, "original", 8)
        scheduler.set_timesteps(8, device=self.device)
        zeros = torch.zeros_like(rgb_latents)
        for t in scheduler.timesteps:
            inputs = torch.cat([state, rgb_latents], dim=1)
            without_rgb = torch.cat([state, zeros], dim=1)
            full = self.unet(inputs, t, encoder_hidden_states=self.token).sample
            no_text = self.unet(inputs, t, encoder_hidden_states=self.empty).sample
            no_img = self.unet(without_rgb, t, encoder_hidden_states=self.token).sample
            eps = (full + 3.5 * (full - no_text) + 1.5 * (full - no_img)).clamp(-5, 5)
            state = scheduler.step(eps, t, state, eta=0.).prev_sample
        color = (self.vae.decode(state / scale).sample / 2 + .5).clamp(0, 1)
        gray = (color * torch.tensor([.2126, .7152, .0722], device=self.device)[None, :, None, None]).sum(1, keepdim=True)
        gray = torch.nn.functional.interpolate(gray, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        if not torch.isfinite(gray).all().item():
            raise ValueError("Nonfinite TherA frame")
        return (gray[0, 0] * 255).round().byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()
    from src.records import digest
    records = [json.loads(line) for line in (args.flight / "frames.jsonl").read_text().splitlines()]
    args.output.mkdir(parents=True)
    for model_name in ("thermalgen", "thera"):
        torch.cuda.reset_peak_memory_stats()
        model = ThermalGenerator() if model_name == "thermalgen" else TheraGenerator()

        def infer(rgb, seed):
            if model_name == "thermalgen":
                model.seed = seed
                return model(rgb)
            return model(rgb, seed)

        warm = np.array(Image.open(args.flight / f'{records[0]["id"]}.png'))
        infer(warm, args.seeds[0])
        with (args.output / f"{model_name}.jsonl").open("w") as log:
            for seed in args.seeds:
                for record in records:
                    key = record["id"]
                    rgb = np.array(Image.open(args.flight / f"{key}.png"))
                    start = time.perf_counter()
                    image = infer(rgb, seed)
                    elapsed = time.perf_counter() - start
                    filename = f"{model_name}-{seed}-{key}.png"
                    Image.fromarray(image).save(args.output / filename)
                    log.write(json.dumps(dict(id=key, seed=seed, seconds=elapsed, file=filename)) + "\n")
                    log.flush()
                print(model_name, seed, len(records), flush=True)
        peak = torch.cuda.max_memory_allocated() / 2**20
        (args.output / f"{model_name}-peak-mib.txt").write_text(f"{peak:.2f}\n")
        del model
        torch.cuda.empty_cache()
    (args.output / "models.json").write_text(json.dumps(dict(
        frame_manifest_sha256=digest(args.flight / "frames.jsonl"), seeds=args.seeds,
        resolution_hw=[128, 160], steps=8, gpu=torch.cuda.get_device_name(),
        thermalgen=dict(revision=MODEL_REVISION, source=SOURCE_REVISION, sampler="fixed Euler",
                        artifact_sha256=digest(ROOT / "checkpoints/thermalgen-b/model.safetensors")),
        thera=dict(revision="f06978ac1f99b167ecfa6d0b8a67a397fa7a6ce8", sampler="DDIM",
                   artifact_sha256=digest(ROOT / "checkpoints/thera/model.pt"),
                   conditioning="released NIGHT cache and original dual guidance")
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
