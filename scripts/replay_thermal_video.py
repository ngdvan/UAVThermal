"""Replay RGB flight footage beside synchronized, generated thermal video."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.night_thermal import MODEL_REVISION, SOURCE_REVISION, ThermalGenerator
from src.records import digest


def replay(args, ffmpeg):
    started = time.perf_counter()
    model_size = (256, 144) if args.wide_model_input else (160, 128)
    model = ThermalGenerator(*model_size, steps=args.steps, seed=args.seed)
    width, height = args.width, args.height
    scale = f'scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1'
    source = [ffmpeg, '-nostdin', '-v', 'error', '-i', str(args.video), '-map', '0:V:0']
    probe = subprocess.run(source + ['-vf', scale, '-frames:v', '1', '-threads', '1',
                                     '-c:v', 'png', '-f', 'image2pipe', 'pipe:1'],
                           check=True, stdout=subprocess.PIPE)
    with Image.open(BytesIO(probe.stdout)) as image:
        frame_width, frame_height = image.size
    size = frame_width * frame_height * 3
    left, top = (width - frame_width)//2, (height - frame_height)//2
    vertical = slice(top, top + frame_height)
    rgb_region = slice(left, left + frame_width)
    thermal_region = slice(width + left, width + left + frame_width)
    sample = f'fps=fps={args.fps}:start_time=0,{scale}'
    decoder = source + [
               '-vf', sample, '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    if args.max_frames is not None:
        decoder[-1:-1] = ['-frames:v', str(args.max_frames)]

    preview = args.output / 'replay.partial.mp4'
    encoder = [ffmpeg, '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{2*width}x{height}', '-framerate', str(args.fps), '-i', 'pipe:0',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(preview)]
    panel = np.zeros((height, 2*width, 3), dtype=np.uint8)
    display_map = np.rint(np.arange(256) * args.rgb_brightness).astype(np.uint8)
    timings = []

    with (args.output / 'ffmpeg.log').open('wb') as log:
        reader = subprocess.Popen(decoder, stdout=subprocess.PIPE, stderr=log)
        try:
            writer = subprocess.Popen(encoder, stdin=subprocess.PIPE, stderr=log)
            try:
                while raw := reader.stdout.read(size):
                    if len(raw) != size:
                        raise RuntimeError('Decoder returned a truncated frame')
                    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(frame_height, frame_width, 3).copy()
                    start = time.perf_counter()
                    generated = model(rgb)
                    timings.append(time.perf_counter() - start)
                    panel[vertical, rgb_region] = display_map[rgb]
                    panel[vertical, thermal_region] = generated[:, :, None]
                    writer.stdin.write(panel.tobytes())
                writer.stdin.close()
                if reader.wait() or writer.wait() or not timings:
                    raise RuntimeError('Video decoding or encoding failed, or no frames were available')
            finally:
                stop(writer)
        finally:
            stop(reader)

    preview.rename(args.output / 'replay.mp4')
    metadata = dict(source=str(args.video), source_sha256=digest(args.video), frames=len(timings),
                    fps=args.fps, seconds=len(timings)/args.fps, panel_size=[width, height],
                    frame_size=[frame_width, frame_height], model_input_size=list(reversed(model.size)),
                    rgb_panel='left', thermal_panel='right, white hot, generated relative intensity',
                    rgb_brightness=args.rgb_brightness, model='ThermalGen-B/2', model_revision=MODEL_REVISION,
                    model_source_revision=SOURCE_REVISION, steps=args.steps, seed=args.seed,
                    elapsed_seconds=time.perf_counter()-started,
                    median_inference_ms=float(1000*np.median(timings)))
    (args.output / 'replay.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(f"{args.output / 'replay.mp4'} ({len(timings)} frames)")


def stop(process):
    if process.poll() is None:
        process.kill()
        process.wait()
    if process.stdout:
        process.stdout.close()
    if process.stdin:
        process.stdin.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path, help='new directory')
    parser.add_argument('--ffmpeg', default='ffmpeg', help='FFmpeg executable with libx264')
    parser.add_argument('--fps', type=float, default=10)
    parser.add_argument('--width', type=int, default=640, help='width of each panel')
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--rgb-brightness', type=float, default=1, help='RGB display gain from 0 to 1')
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--wide-model-input', action='store_true',
                        help='use 256×144 inference for 16:9 footage')
    parser.add_argument('--max-frames', type=int, help='limit output length for a smoke test')
    args = parser.parse_args()
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg or not args.video.is_file():
        parser.error('An FFmpeg executable and a readable source video are required')
    if (not 0 < args.fps <= 120 or not 0 <= args.rgb_brightness <= 1
            or args.steps < 1 or any(value < 2 or value % 2 for value in (args.width, args.height))
            or (args.max_frames is not None and args.max_frames < 1)):
        parser.error('Use positive FPS, steps and frame limit, even panel dimensions, and RGB gain from 0 to 1')
    args.output.mkdir(parents=True)
    replay(args, ffmpeg)


if __name__ == '__main__':
    main()
