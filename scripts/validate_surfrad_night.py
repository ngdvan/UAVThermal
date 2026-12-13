"""Validate the nighttime heat balance using SURFRAD observed longwave flux."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np

from src.records import digest, dump, write_csv
from src.weather_thermal import CAPACITY, CORE_COUPLING, EMISSIVITY, SIGMA

SITES = {'bon': 'America/Chicago', 'dra': 'America/Los_Angeles', 'psu': 'America/New_York'}


def evaluate(path):
    site = path.name[:3]
    zone = ZoneInfo(SITES[site])
    data = np.loadtxt(path, skiprows=2)
    if data.shape[1] != 48:
        raise ValueError('Unexpected NOAA minute data layout')
    t = [datetime(*[int(row[i]) for i in (0,2,3,4,5)], tzinfo=timezone.utc)
         .astimezone(zone) for row in data]
    first = next(i for i, ts in enumerate(t) if ts.hour == 21 and ts.minute == 0)
    subset = data[first:first+421]
    times = t[first:first+421]
    if len(subset) != 421 or any((b-a).total_seconds()!=60 for a,b in zip(times,times[1:])):
        raise ValueError('Night is not a contiguous seven hours')
    if np.any(subset[:,[9,17,23,39,43]] != 0) or np.any(subset[:,8] > 5):
        raise ValueError('Daylight or unsuitable quality flags during night window')
    down, up, air, wind = subset[:,[16,22,38,42]].T
    air += 273.15
    emissivity = EMISSIVITY[1]
    observed = ((up-(1-emissivity)*down)/(emissivity*SIGMA))**.25
    initial = observed[0]
    core = .5*(initial+air[0])
    tracks = {'persistence':np.full(len(observed),initial)}
    for case in ('frozen_weather','observed_weather'):
        current = initial
        predicted = [current]
        for a,l,w in zip(air[1:],down[1:],wind[1:]):
            if case == 'frozen_weather':
                a,l,w = air[0],down[0],wind[0]
            for _ in range(2):
                flux = ((3+2.8*w**.8)*(a-current)+emissivity*(l-SIGMA*current**4)
                        +CORE_COUPLING[1]*(core-current))
                current += 30*flux/CAPACITY[1]
            predicted.append(current)
        tracks[case] = np.array(predicted)
    for model, prediction in tracks.items():
        err = prediction[1:]-observed[1:]
        yield dict(site=site, model=model, n=len(err), mae_c=float(np.abs(err).mean()),
                   rmse_c=float(np.sqrt((err**2).mean())), bias_c=float(err.mean()),
                   start=times[0].isoformat(), end=times[-1].isoformat(),
                   observed_start_c=initial-273.15, observed_end_c=observed[-1]-273.15,
                   predicted_end_c=prediction[-1]-273.15)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    started=time.monotonic()
    a.output.mkdir(mode=0o700,parents=True)
    files=sorted(a.source.glob('*.dat'))
    if not files:
        raise ValueError('No official NOAA station files')
    rows, excluded = [], {}
    for path in files:
        try:
            rows.extend(evaluate(path))
        except (ValueError, StopIteration) as error:
            excluded[path.name] = str(error)
    if not rows:
        raise ValueError(f'No quality-screened nights: {excluded}')
    write_csv(a.output/'aggregate.csv',rows)
    dump(a.output/'run.json',dict(input_files={str(p):digest(p) for p in files},
         reference='Broadband ground-footprint temperature estimate with emissivity 0.96 and measured up/down flux',
         test='Unfitted land surface parameters. First minute initializes state, next 420 scored.',
         source='https://gml.noaa.gov/grad/surfrad/', excluded=excluded,
         elapsed_seconds=time.monotonic()-started))
    for row in rows:
        print(row['site'],row['model'],f"{row['mae_c']:.3f} °C MAE")


if __name__=='__main__':
    main()
