"""Decode local FLIR observations and test an open-loop nighttime forecast."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import subprocess
import time
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

from src.records import digest, dump, write_csv
from src.weather_thermal import CAPACITY, CORE_COUPLING, EMISSIVITY, SIGMA, SKY_VIEW


def apparent_c(path, exiftool):
    tags = ('PlanckR1', 'PlanckR2', 'PlanckB', 'PlanckF', 'PlanckO', 'RawThermalImageType',
            'DateTimeOriginal', 'CameraModel')
    metadata = json.loads(subprocess.check_output(
        [str(exiftool), '-j', '-n', *['-'+tag for tag in tags], str(path)]))[0]
    payload = subprocess.check_output([str(exiftool), '-b', '-RawThermalImage', str(path)])
    with Image.open(io.BytesIO(payload)) as im:
        raw = np.array(im, dtype=np.uint16)
    if metadata.get('RawThermalImageType') == 'PNG':
        # FLIR's common reversed PNG byte order is diagnosed from spatial
        # continuity, without using weather or the reference temperatures.
        flipped = raw.byteswap()
        def roughness(a):
            return np.median(np.abs(np.diff(a.astype(float), axis=1)))
        if roughness(flipped) < roughness(raw):
            raw = flipped
    signal = raw.astype(float) + metadata['PlanckO']
    with np.errstate(invalid='ignore', divide='ignore'):
        t = metadata['PlanckB'] / np.log(metadata['PlanckR1'] /
              (metadata['PlanckR2'] * signal) + metadata['PlanckF']) - 273.15
    if t.ndim != 2 or not np.isfinite(t).all() or not -20 < np.median(t) < 80:
        raise ValueError(f'Unexpected apparent temperatures in {path.name}')
    return t, metadata


def morichi_weather(source):
    stations = []
    with zipfile.ZipFile(source) as z:
        for name in z.namelist():
            if not Path(name).name.startswith('WEATHER_STATION_') or not name.endswith('.csv'):
                continue
            values = {}
            with z.open(name) as raw:
                for r in csv.DictReader(io.TextIOWrapper(raw)):
                    try:
                        ts = datetime.strptime(r['Timestamp'], '%m/%d/%y %I:%M %p')
                        t = (float(r['Temp'])-32)*5/9
                        wind = float(r['Avg Wind Speed'])*.44704
                    except (KeyError, ValueError):
                        continue
                    values[ts] = (t, wind)
            stations.append(values)
    times = sorted(set().union(*(station.keys() for station in stations)))
    return [(t, *np.median([s[t] for s in stations if t in s], axis=0)) for t in times]


def integrate(initial, times, forcing, material, static=False):
    _, air, _ = forcing(0)
    # Fixed substrate prior anchored to first conditions. Only the initial
    # thermal frame is used; later thermal images are withheld.
    core = .5*(initial+air)
    temp = initial.copy()
    elapsed = 0.
    means = [float(temp.mean()-273.15)]
    frames = [temp.copy()-273.15]
    for target in times[1:]:
        while elapsed < target:
            dt = min(30., target-elapsed)
            elapsed += dt
            cloud, air, wind = forcing(0 if static else elapsed)
            sky = air - (17. - 14.*cloud)
            flux = ((3. + 2.8*wind**.8)*(air-temp)
                    + EMISSIVITY[material]*SIGMA*(SKY_VIEW[material]*sky**4
                    + (1.-SKY_VIEW[material])*air**4-temp**4)
                    + CORE_COUPLING[material]*(core-temp))
            temp += dt*flux/CAPACITY[material]
        means.append(float(temp.mean()-273.15))
        frames.append(temp.copy()-273.15)
    return means, frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--exiftool', required=True, type=Path)
    p.add_argument('--frames', type=Path, help='For external datasets: CSV of path, timestamp and weather.csv of timestamp,air_c,wind_m_s')
    p.add_argument('--decode-only', action='store_true')
    a = p.parse_args()
    started = time.monotonic()
    a.output.mkdir(mode=0o700, parents=True)
    boxed = []
    if a.frames:
        with a.frames.open() as stream:
            entries = [(datetime.fromisoformat(r['timestamp']), Path(r['path'])) for r in csv.DictReader(stream)]
    else:
        entries = [(datetime.strptime(f.name[4:26], '%Y_%m_%d_%I_%M_%S_%p'), f)
                   for f in (a.data/'overnight').glob('*.seq')]
    entries.sort()
    if len(entries) < (1 if a.decode_only else 8):
        raise ValueError('Insufficient sampled frames')
    observations = []
    for i,(ts,path) in enumerate(entries):
        image, meta = apparent_c(path, a.exiftool)
        if not a.frames:
            camera_time = datetime.strptime(meta['DateTimeOriginal'], '%Y:%m:%d %H:%M:%S.%f%z')
            utc = camera_time.astimezone(ZoneInfo('UTC')).replace(tzinfo=None)
            if abs((utc-ts).total_seconds()) > 3:
                raise ValueError(f'Clip name disagrees with camera UTC time for {path.name}')
            ts = camera_time.astimezone(ZoneInfo('America/New_York')).replace(tzinfo=None)
            entries[i] = (ts,path)
        np.save(a.output/f'observed-{i:02}.npy', image.astype(np.float32), allow_pickle=False)
        digest_record = dict(time=ts.isoformat(), path=str(path), sha256=digest(path), metadata=meta)
        boxed.append(digest_record)
        observations.append(image)
    dump(a.output/'frames.json', boxed)
    low, high = np.quantile(observations[0], [.02,.98])
    scale = lambda image: Image.fromarray(np.uint8(np.round(255*np.clip((image-low)/(high-low),0,1))))
    scale(observations[0]).save(a.output/'first_frame.png')
    if a.decode_only:
        return
    h, w = observations[0].shape
    if a.frames:
        with (a.data/'weather.csv').open() as stream:
            weather = [(datetime.fromisoformat(r['timestamp']), float(r['air_c']), float(r['wind_m_s']))
                       for r in csv.DictReader(stream)]
    else:
        weather = morichi_weather(a.data/'MO.zip')
    t0 = entries[0][0]
    seconds = np.array([(ts-t0).total_seconds() for ts,_ in entries])
    relevant = sorted((float((t-t0).total_seconds()), air, wind) for t,air,wind in weather
                      if -3600 <= (t-t0).total_seconds() <= seconds[-1]+3600)
    weather_t, air, wind = np.asarray(relevant).T
    max_gap = 3600 if a.frames else 1800
    if weather_t[0] > 0 or weather_t[-1] < seconds[-1] or np.diff(weather_t).max() > max_gap:
        raise ValueError('Weather samples do not cover the night within the allowed cadence')
    utc_cloud = a.data/'cloud-era5-utc.json'
    cloud_source = utc_cloud if utc_cloud.exists() else a.data/'cloud-era5.json'
    cloud_data = json.loads(cloud_source.read_text())['hourly'] if cloud_source.exists() else None
    if cloud_data:
        cloud_times = [datetime.fromisoformat(t) for t in cloud_data['time']]
        if cloud_source == utc_cloud:
            zone = ZoneInfo('Asia/Singapore' if a.frames else 'America/New_York')
            cloud_times = [t.replace(tzinfo=ZoneInfo('UTC')).astimezone(zone).replace(tzinfo=None)
                           for t in cloud_times]
        cloud_t = np.array([(t-t0).total_seconds() for t in cloud_times])
        clouds = np.asarray(cloud_data['cloud_cover'])/100
        if cloud_t[0] > 0 or cloud_t[-1] < seconds[-1] or not np.isfinite(clouds).all():
            raise ValueError('Cloud reanalysis does not cover the night')
    def forcing(s):
        cloud = np.interp(s,cloud_t,clouds) if cloud_data else .5
        return cloud, np.interp(s,weather_t,air)+273.15, np.interp(s,weather_t,wind)

    # Central field mask excludes borders and most sky. This is a single
    # effective surface benchmark, so no object-level material claim is made.
    roi = np.s_[h//2:3*h//4, w//4:3*w//4]
    imgs = [image[roi] for image in observations]
    observed = np.mean(imgs,axis=(1,2))
    initial = imgs[0]+273.15
    weather_means, pred = integrate(initial, seconds, forcing, 4)
    static, _ = integrate(initial, seconds, forcing, 4, static=True)
    lower,_ = integrate(initial-3, seconds, forcing, 4)
    upper,_ = integrate(initial+3, seconds, forcing, 4)
    rows = []
    for i,(ts,_) in enumerate(entries):
        cloud,temp,wind_now = forcing(seconds[i])
        rows.append(dict(timestamp=ts.isoformat(), elapsed_min=seconds[i]/60, air_c=temp-273.15,
                         wind_m_s=wind_now, cloud_fraction=cloud, observed_c=observed[i],
                         persistence_c=observed[0], frozen_weather_c=static[i],
                         observed_weather_c=weather_means[i], lower_initial_c=lower[i], upper_initial_c=upper[i]))
    write_csv(a.output/'trajectory.csv', rows)
    scores = []
    for name, x in [('persistence', np.repeat(observed[0],len(observed))),
                    ('frozen_weather', static), ('observed_weather', weather_means)]:
        err = np.asarray(x)[1:]-observed[1:]
        scores.append(dict(model=name, n=len(err), mae_c=np.mean(np.abs(err)),
                           rmse_c=np.sqrt(np.mean(err**2)), bias_c=err.mean()))
    write_csv(a.output/'aggregate.csv', scores)
    panel_w,panel_h = min(320,imgs[0].shape[1]), min(200,imgs[0].shape[0])
    canvas = Image.new('RGB',(3*panel_w,len(entries)*(panel_h+22)),'#202830')
    draw = ImageDraw.Draw(canvas)
    for i,(ts,_) in enumerate(entries):
        for j,(label,im) in enumerate([(ts.strftime('%H:%M RECORDED'),imgs[i]),
               ('PERSISTENCE',imgs[0]),('WEATHER MODEL',pred[i])]):
            x,y=j*panel_w,i*(panel_h+22)
            draw.text((x+5,y+4),label,fill='white')
            canvas.paste(scale(im).resize((panel_w,panel_h)),(x,y+22))
    canvas.save(a.output/'comparison.png')
    dump(a.output/'run.json',dict(frames=len(entries), measured='camera apparent temperatures, emissivity one',
         comparison='first observed frame initializes uncalibrated wall heat balance; later frames held out',
         timestamp_policy='External supplied local time' if a.frames else
                          'Verify embedded timestamp against UTC clip name, then convert to America/New_York',
         cloud_source=str(cloud_source) if cloud_data else 'assumed 0.5',
         fixed_roi=[h//2,3*h//4,w//4,3*w//4], weather_stations='median for MORICHI; supplied hourly forcing otherwise',
         elapsed_seconds=time.monotonic()-started))
    print(scores)


if __name__ == '__main__':
    main()
