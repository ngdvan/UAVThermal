"""Fine-tune ThermalGen cross-attention and predict on frozen DroneVehicle splits."""

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.night_thermal import MODEL_REVISION, ROOT, SOURCE_REVISION, ThermalGenerator
from src.records import digest, dump

SIZE = (160, 128)
CROP = (100, 100, 740, 612)
RANK = 8
SEED = 42
SEEDS = (42, 123, 2026)


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.up = nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)
        self.enabled = True

    def forward(self, value):
        output = self.base(value)
        if self.enabled:
            return output + self.up(self.down(value))
        return output


class Pairs(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        arrays = []
        for key, mode in [('rgb', 'RGB'), ('thermal', 'L')]:
            with Image.open(row[key]) as image:
                arrays.append(np.array(image.convert(mode).crop(CROP).resize(
                    SIZE, Image.Resampling.BILINEAR)))
        return row['id'], arrays[0], arrays[1]


def frozen_rows(root, split, limit):
    rows = [r for r in json.loads((root / f'{split}.json').read_text()) if r['eligible']]
    if limit and len(rows) > limit:
        rows = [rows[i] for i in np.linspace(0, len(rows)-1, limit, dtype=int)]
    return rows


def network():
    thermal = ThermalGenerator()
    thermal.model.requires_grad_(False)
    adapters = nn.ModuleList()
    for block in thermal.model.model.blocks:
        for name in ('qkv', 'qkv_RGB', 'proj'):
            adapter = LoRALinear(getattr(block.cross_attn, name))
            setattr(block.cross_attn, name, adapter)
            adapters.append(adapter)
    return thermal, adapters


def encode(model, rgb, ir=None):
    rgb = rgb.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1
    rgb_latent = model.RGB_vae.encode(rgb).latent_dist.mode() * model.RGB_normalizer
    if ir is None:
        return rgb_latent
    ir = ir.cuda(non_blocking=True)[:, None].float() / 127.5 - 1
    return rgb_latent, model.thermal_vae.encode(ir).latent_dist.mode() * model.thermal_normalizer


def sample(thermal, rgb_latent, seed):
    generator = torch.Generator(device='cuda').manual_seed(seed)
    noise = torch.randn((1, *rgb_latent.shape[1:]), generator=generator, device='cuda')
    noise = noise.expand_as(rgb_latent).contiguous()
    labels = thermal.label.expand(len(rgb_latent))
    latent = thermal.sample(noise, thermal.model.model, y=labels, x_RGB=rgb_latent)[-1]
    image = thermal.model.thermal_vae.decode(latent / thermal.model.thermal_normalizer).sample
    return ((image[:, 0] * .5 + .5).clamp(0, 1) * 255).round().byte().cpu().numpy()


def adapter_state(adapters):
    return {name: parameter.detach().cpu() for name, parameter in adapters.named_parameters()
            if parameter.requires_grad}


def load_adapters(adapters, state):
    parameters = {name: p for name, p in adapters.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError('Adapter checkpoint keys do not match')
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name])


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def evaluate_split(thermal, adapters, loader, output, seeds):
    output.mkdir(exist_ok=True)
    total, count = 0., 0
    for ids, rgb, truth in loader:
        latent = encode(thermal.model, rgb)
        arrays = {}
        for name in ('pretrained', 'transfer'):
            for adapter in adapters:
                adapter.enabled = name == 'transfer'
            predictions = np.stack([sample(thermal, latent, seed) for seed in seeds], axis=1)
            arrays[name] = predictions
        reference = truth.numpy().astype(np.float32)[:, None] / 255
        mse = ((arrays['transfer'].astype(np.float32) / 255 - reference)**2).mean(axis=(-1, -2))
        total += float((-10 * np.log10(np.maximum(mse, 1e-12))).sum())
        count += mse.size
        np.savez(output / f'{ids[0]}.npz', ids=ids, rgb=rgb.numpy(), truth=truth.numpy(), **arrays)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--eval-limit', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or min(args.train_limit, args.eval_limit) < 0:
        parser.error('epochs and batch must be positive and limits nonnegative')
    start = time.monotonic()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    selected = {split: frozen_rows(args.manifest, split,
                                   args.train_limit if split == 'train' else args.eval_limit)
                for split in ('train', 'val', 'test')}
    config = dict(seed=SEED, inference_seeds=[SEED] if args.train_limit else list(SEEDS),
                  resolution=SIZE, crop=CROP, batch=args.batch, rank=RANK, epochs=args.epochs,
                  learning_rate=1e-4, steps=8, checkpoint_revision=MODEL_REVISION,
                  source_revision=SOURCE_REVISION,
                  git_commit=subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'],
                                            capture_output=True, text=True).stdout.strip() or None,
                  evaluator_sha256=digest(Path(__file__)),
                  checkpoint_sha256=digest(ROOT / 'checkpoints/thermalgen-b/model.safetensors'),
                  vae_sha256=digest(ROOT / 'checkpoints/sd-vae-ema/diffusion_pytorch_model.safetensors'),
                  hashes={split: digest(args.manifest / f'{split}.json') for split in selected},
                  selected_ids={split: [r['id'] for r in rows] for split, rows in selected.items()})
    config_file = args.output / 'config.json'
    if args.resume and json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('Resume requires the same config and frozen manifests')
    dump(config_file, config)
    thermal, adapters = network()
    model = thermal.model
    optimizer = torch.optim.AdamW([p for p in adapters.parameters() if p.requires_grad], lr=1e-4)
    datasets = {split: Pairs(rows) for split, rows in selected.items()}
    eval_loaders = {split: DataLoader(datasets[split], batch_size=args.batch)
                    for split in ('val', 'test')}
    checkpoint = args.output / 'last.pt'
    epoch, offset, best = 0, 0, -math.inf
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        load_adapters(adapters, state['adapters'])
        optimizer.load_state_dict(state['optimizer'])
        epoch, offset, best = state['epoch'], state['offset'], state['best']
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])

    def persist(next_epoch, next_offset):
        save_checkpoint(checkpoint, dict(adapters=adapter_state(adapters),
                        optimizer=optimizer.state_dict(), epoch=next_epoch, offset=next_offset,
                        best=best, cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))

    while epoch < args.epochs:
        indices = list(range(len(datasets['train'])))
        random.Random(SEED + epoch).shuffle(indices)
        loader = DataLoader(torch.utils.data.Subset(datasets['train'], indices[offset:]),
                            batch_size=args.batch, pin_memory=True,
                            generator=torch.Generator().manual_seed(SEED))
        for adapter in adapters:
            adapter.enabled = True
        for batch, (_, rgb, truth) in enumerate(loader, 1):
            with torch.no_grad():
                rgb_latent, thermal_latent = encode(model, rgb, truth)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model.transport.training_losses(
                    model.model, thermal_latent,
                    dict(y=thermal.label.expand(len(rgb)), x_RGB=rgb_latent))['loss'].mean()
            if not torch.isfinite(loss).item():
                raise ValueError('Non-finite flow-matching loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapters.parameters(), 1.)
            optimizer.step()
            offset += len(rgb)
            if batch == 1 or batch % 100 == 0:
                print(f'epoch {epoch+1}: {offset}/{len(indices)} loss {loss.item():.4f} '
                      f'elapsed {time.monotonic()-start:.1f}s', flush=True)
                persist(epoch, offset)
        persist(epoch, offset)
        val = evaluate_split(thermal, adapters, eval_loaders['val'],
                             args.output / f'val-epoch-{epoch+1}', config['inference_seeds'])
        print(f'epoch {epoch+1}: validation PSNR {val:.4f}', flush=True)
        if val > best:
            best = val
            save_checkpoint(args.output / 'best.pt', dict(adapters=adapter_state(adapters),
                            epoch=epoch+1, val_psnr=val, config=config))
        epoch += 1
        offset = 0
        persist(epoch, offset)
    best_checkpoint = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)
    load_adapters(adapters, best_checkpoint['adapters'])
    evaluate_split(thermal, adapters, eval_loaders['test'], args.output / 'test',
                   config['inference_seeds'])
    dump(args.output / 'summary.json', dict(best_epoch=best_checkpoint['epoch'],
         validation_psnr=best_checkpoint['val_psnr'], elapsed_seconds=time.monotonic()-start,
         peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
         adapter_sha256=digest(args.output / 'best.pt'), torch_version=torch.__version__))


if __name__ == '__main__':
    main()
