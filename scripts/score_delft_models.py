"""Score matched predictions against semantic thermal priors and create comparison grids."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import evaluate
from src.records import digest, write_csv

HOT_THRESHOLD = .35  # Fixed above the background material priors.
MODELS = ("grayscale", "thermalgen", "thera")


def summarize(rows):
    rng = np.random.default_rng(42)
    for name in MODELS:
        subset = [r for r in rows if r["model"] == name]
        result = dict(model=name, frames=len({r["id"] for r in subset}), predictions=len(subset))
        for metric in ("mae", "psnr", "ssim", "pearson", "hot_recall", "hot_precision",
                       "predicted_hot_fraction", "true_hot_fraction", "false_hot", "vehicle_contrast"):
            blocks = defaultdict(list)
            for row in subset:
                if np.isfinite(row[metric]):
                    blocks[row["leg"]].append(row[metric])
            if not blocks:
                continue
            values = np.array([np.mean(block) for block in blocks.values()])
            draws = rng.choice(values, (2000, len(values)), replace=True).mean(1)
            result[metric] = values.mean()
            result[f"{metric}_legs"] = len(values)
            result[f"{metric}_lo"], result[f"{metric}_hi"] = np.quantile(draws, [.025, .975])
        timings = [r["seconds"] for r in subset if r["seconds"] is not None]
        if timings:
            result["p50_ms"], result["p95_ms"] = np.quantile(timings, [.5, .95]) * 1000
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    frames_path = args.flight / "frames.jsonl"
    frames = [json.loads(line) for line in frames_path.read_text().splitlines()]
    config = json.loads((args.predictions / "models.json").read_text())
    if config["frame_manifest_sha256"] != digest(frames_path) or len(frames) < 8:
        raise ValueError("Expected matching captures and model settings")
    predictions = {}
    for name in MODELS[1:]:
        rows = [json.loads(line) for line in (args.predictions / f"{name}.jsonl").read_text().splitlines()]
        predictions[name] = {(r["id"], r["seed"]): r for r in rows}
    rows, tiles, replay = [], {}, []
    selected = {frames[i]["id"] for i in np.linspace(0, len(frames)-1, 6).astype(int)}
    for frame in frames:
        key = frame["id"]
        rgb = np.array(Image.open(args.flight / f"{key}.png")) / 255.
        with np.load(args.flight / f"{key}.npz", allow_pickle=False) as buffers:
            reference = buffers["reference"]
            ids = buffers["ids"]
        vehicle = ids == 7
        surround = binary_dilation(vehicle, iterations=5) & (ids == 2)
        gray = rgb @ np.array([.2126, .7152, .0722])
        for seed in config["seeds"]:
            samples = [rgb, reference]
            for name in MODELS:
                record = predictions[name][(key, seed)] if name != "grayscale" else None
                prediction = (np.array(Image.open(args.predictions / record["file"])) / 255.
                              if record else gray)
                samples.append(prediction)
                if name == "grayscale" and seed != config["seeds"][0]:
                    continue
                contrast = (prediction[vehicle].mean() - prediction[surround].mean()
                            if vehicle.sum() >= 5 and surround.sum() >= 5 else np.nan)
                reference_contrast = (reference[vehicle].mean() - reference[surround].mean()
                                      if np.isfinite(contrast) else np.nan)
                rows.append(dict(model=name, id=key, seed=seed, leg=frame["leg"],
                                 vehicle_pixels=int(vehicle.sum()), vehicle_contrast=contrast,
                                 reference_vehicle_contrast=reference_contrast,
                                 seconds=record["seconds"] if record else None,
                                 **evaluate(prediction, reference, rgb, HOT_THRESHOLD)))
            if seed == config["seeds"][0]:
                replay.append((key, frame["sim_s"], samples))
                if key in selected:
                    tiles[key] = samples
    write_csv(args.predictions / "per_frame.csv", rows)
    write_csv(args.predictions / "aggregate.csv", list(summarize(rows)))
    (args.predictions / "scoring.json").write_text(json.dumps(dict(
        threshold=HOT_THRESHOLD, bootstrap="2,000 resamples over flight-leg means within one scene",
        reference="Relative geometry and temperature prior renderer",
        comparison_seed=config["seeds"][0]), indent=2) + "\n")
    width, height = 320, 256
    canvas = Image.new("RGB", (5*width, (height+24)*len(tiles)+22), "#161c22")
    draw = ImageDraw.Draw(canvas)
    for i, (key, samples) in enumerate(tiles.items()):
        y = (height+24)*i
        for j, (title, sample) in enumerate(zip(("RGB", "Thermal proxy", "Grayscale", "ThermalGen", "TherA"), samples)):
            draw.text((j*width+8, y+6), f"{title} | frame {key}", fill="white")
            tile = Image.fromarray(np.rint(np.clip(sample, 0, 1)*255).astype(np.uint8))
            canvas.paste(tile.convert("RGB"), (j*width, y+24))
    attribution = "Map data © OpenStreetMap contributors · openstreetmap.org/copyright"
    draw.text((8, canvas.height - 17), attribution, fill="white")
    canvas.save(args.predictions / "comparison.png")

    movie = []
    for key, when, samples in replay:
        strip = Image.new("RGB", (4*width, height+50), "#161c22")
        labels = ImageDraw.Draw(strip)
        for column, (title, sample) in enumerate(zip(
            ("RGB", "Thermal proxy", "ThermalGen", "TherA"), [samples[i] for i in (0, 1, 3, 4)]
        )):
            labels.text((column*width+8, 6), f"{title} | {when:.0f} s | {key}", fill="white")
            tile = Image.fromarray(np.rint(np.clip(sample, 0, 1)*255).astype(np.uint8))
            strip.paste(tile.convert("RGB"), (column*width, 24))
        labels.text((8, strip.height-17), attribution, fill="white")
        movie.append(strip)
    movie[0].save(args.predictions / "flight-comparison.webp", save_all=True,
                  append_images=movie[1:], duration=550, loop=0, quality=86)


if __name__ == "__main__":
    main()
