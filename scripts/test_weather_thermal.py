"""Exercise environmental controls on saved Isaac Sim RGB, masks and depth."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from src.records import digest, dump, write_csv
from src.scene import band_radiance
from src.weather_thermal import HOURS, NAMES, evolve, render_lwir, temperature_map

FLIGHT = Path('runs/delft-final')
GEN = Path('runs/delft-final-models')
REAL = Path('runs/rgb-refinement-hot-full')
SCENARIOS = {
    'clear_calm': (0., 1., .1),
    'warmer_air': (5., 1., .1),
    'higher_wind': (0., 6., .1),
    'cloudier': (0., 1., .9),
    'warm_cloudy_windy': (5., 6., .9),
}
TIMES = ('21:00', '00:00', '04:00')


def texture(generated, ids):
    """Extract within-class detail from cached ThermalGen, with no mean heat input."""
    result = np.zeros(ids.shape)
    for value in np.unique(ids):
        if value == 0:
            continue
        m = ids == value
        support = gaussian_filter(m.astype(float), 2)
        smooth = gaussian_filter(generated * m, 2) / np.maximum(support, 1e-8)
        d = (generated - smooth)[m]
        d -= d.mean()
        result[m] = d / max(.04, np.max(np.abs(d)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    start = time.monotonic()
    out = args.output
    out.mkdir(mode=0o700, parents=True)
    manifest = FLIGHT/'frames.jsonl'
    frames = [json.loads(line) for line in manifest.read_text().splitlines()]
    if args.smoke:
        frames = [frames[i] for i in np.linspace(0, len(frames)-1, 8, dtype=int)]
    states, diagnostics, trajectories = {}, {}, []
    for scene, conditions in SCENARIOS.items():
        states[scene], error = evolve(*conditions)
        fine, _ = evolve(*conditions, step_s=15)
        diagnostics[scene] = dict(flux_bookkeeping_error_w_m2=error,
                                  timestep_difference_k=max(float(np.max(np.abs(v[0]-fine[h][0])))
                                                            for h,v in states[scene].items()))
        for hour, (values, air, sky) in states[scene].items():
            for i, material in enumerate(NAMES[1:], 1):
                trajectories.append(dict(scenario=scene, hour_after_sunset=hour, material=material,
                                    air_kelvin=air, sky_kelvin=sky, low_kelvin=values[0,1,i],
                                    central_kelvin=values[1,1,i], high_kelvin=values[2,1,i]))
    base = states['clear_calm']
    assert set(base) == set(HOURS)
    for h in HOURS:
        assert np.all(states['warmer_air'][h][0][:,:,1:] > base[h][0][:,:,1:])
        assert np.all(states['cloudier'][h][0][:,:,1:] > base[h][0][:,:,1:])
        assert states['higher_wind'][h][0][1,1,2] < base[h][0][1,1,2]
    assert base[10][0][1,1,2] < base[3][0][1,1,2]
    assert max(v['timestep_difference_k'] for v in diagnostics.values()) < .05
    low, high = band_radiance(np.array([267., 313.]))
    records, source = [], []
    selected = frames[len(frames)//2]['id']
    width, height = 320, 256
    canvas = Image.new('RGB', (4*width, (height+28)*(len(SCENARIOS)+1)), '#222830')
    draw = ImageDraw.Draw(canvas)
    for frame in frames:
        key = frame['id']
        source_paths = [FLIGHT/f'{key}.png', FLIGHT/f'{key}.npz', GEN/f'thermalgen-42-{key}.png']
        source.append(dict(id=key, files={str(path):digest(path) for path in source_paths}))
        with Image.open(source_paths[0]) as img:
            rgb = img.convert('RGB')
        with Image.open(source_paths[2]) as img:
            generated = np.asarray(img.convert('L'))/255
        with np.load(source_paths[1], allow_pickle=False) as data:
            ids, depth = data['ids'], data['depth_m']
        valid = ids > 0
        residual = texture(generated, ids)
        if key == selected:
            for j, (label, img) in enumerate([('Fixed Isaac Sim RGB', rgb),
                 ('RGB-only ThermalGen, every condition', Image.fromarray(np.uint8(generated*255))),]):
                draw.text((j*width+8, 7), label, fill='white')
                canvas.paste(img, (j*width,28))
        for i, (name, snapshots) in enumerate(states.items(), 1):
            for j, (hour, time_label) in enumerate(zip(HOURS, TIMES)):
                values, air, sky = snapshots[hour]
                pure = values[1,1,ids]
                constrained = temperature_map(values[1], ids, residual)
                assert np.all((constrained >= values[1,0,ids]) & (constrained <= values[1,2,ids]))
                radiance = render_lwir(constrained, ids, depth, air, sky)
                physics = render_lwir(pure, ids, depth, air, sky)
                assert np.isfinite(radiance).all()
                records.append(dict(id=key, scenario=name, local_time=time_label,
                                    temperature_kelvin=float(constrained[valid].mean()),
                                    radiance_w_m2_sr=float(radiance[valid].mean()),
                                    detail_delta_kelvin=float(np.max(np.abs(constrained-pure))),
                                    detail_radiance_abs_mean=float(np.abs(radiance-physics)[valid].mean()),
                                    initial_uncertainty_width_kelvin=float((values[2,1,ids]-values[0,1,ids])[valid].mean()),
                                    rgb_only_counterfactual_change=0.))
                if key == selected:
                    y = i*(height+28)
                    x = (j+1)*width
                    draw.text((x+8,y+7), f'{name.replace("_"," ")} | {time_label}', fill='white')
                    if j == 0:
                        canvas.paste(rgb,(0,y+28))
                    image = np.uint8(np.round(np.clip((radiance-low)/(high-low),0,1)*255))
                    canvas.paste(Image.fromarray(image), (x,y+28))
                    np.savez_compressed(out/f'{name}-{hour:02}.npz', temperature_k=constrained,
                                        radiance_w_m2_sr=radiance, physics_only_w_m2_sr=physics)
    canvas.save(out/'weather_comparison.png')
    write_csv(out/'surface_trajectories.csv', trajectories)
    write_csv(out/'per_frame.csv', records)
    with (REAL/'aggregate.csv').open() as f:
        real = [{k:r[k] for k in ('model','n','psnr','ssim','hot_recall')} for r in csv.DictReader(f)]
    dump(out/'run.json', dict(isaac_views=len(frames), scenarios=SCENARIOS, times=TIMES,
         initial_offsets_kelvin=[-3,0,3], detail_initial_cap_kelvin=.6,
         fixed_display_blackbody_kelvin=[267,313], frame_manifest_sha256=digest(manifest),
         frame_sources=source, diagnostics=diagnostics, seed=42,
         synthetic_weather=True, calibrated_sensor=False, illustrative_frame=selected,
         real_appearance_context=dict(source=str(REAL/'aggregate.csv'), results=real,
             weather_validation='No matched timestamps, weather histories and calibrated surface state in current evaluation manifest.'),
         source_hashes={str(path):digest(path) for path in (Path(__file__), Path('src/weather_thermal.py'))},
         elapsed_seconds=time.monotonic()-start))
    print(f'{len(frames)} views, {len(records)} conditions processed in {time.monotonic()-start:.2f}s')


if __name__ == '__main__':
    main()
