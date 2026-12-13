"""Build a per-USD-prim thermal catalog with nighttime weather trajectories."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom

from src.records import digest, dump, write_csv
from src.scene import band_radiance
from src.weather_thermal import (
    CAPACITY, CORE, CORE_COUPLING, EMISSIVITY, HEAT, INITIAL, NAMES,
    SKY_VIEW, boundary, evolve, surface_flux,
)

CELSIUS_OFFSET = 273.15
STEP = 30


def objects(scene, configuration):
    stage = Usd.Stage.Open(str(scene))
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
    overrides = configuration['object_overrides']
    catalog = []
    found = set()
    for prim in stage.Traverse():
        attr = prim.GetAttribute('semantics:labels:class')
        labels = attr.Get() if attr else None
        if not labels or labels[0] not in NAMES[1:]:
            continue
        i = NAMES.index(labels[0])
        key = str(prim.GetPath())
        override = overrides.get(key, {})
        if override:
            found.add(key)
        center = bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMidpoint()
        catalog.append(dict(object_id=key, material_id=i, class_name=NAMES[i],
                            state_assumption=override.get('state_assumption','Shared class prior'),
                            initial_k=override.get('initial_k', float(INITIAL[i])),
                            initial_half_range_k=override.get('initial_half_range_k',
                                             configuration['initial_half_range_k']),
                            core_k=override.get('core_k', float(CORE[i])),
                            heat_w_m2=override.get('heat_w_m2',float(HEAT[i])),
                            emissivity=EMISSIVITY[i], capacity_j_m2_k=CAPACITY[i],
                            core_coupling_w_m2_k=CORE_COUPLING[i], sky_view_factor=SKY_VIEW[i],
                            x_m=center[0],y_m=center[1],z_m=center[2]))
    if not catalog or found != overrides.keys():
        raise ValueError(f'Object catalog is empty or unknown override IDs: {overrides.keys()-found}')
    return sorted(catalog, key=lambda o:o['object_id'])


def simulate(catalog, weather, hours):
    def array(key):
        return np.asarray([row[key] for row in catalog])
    ids, core, heat = array('material_id'), array('core_k'), array('heat_w_m2')
    initial, spread = array('initial_k'), array('initial_half_range_k')
    temperature = initial + np.array([-1.,0.,1.])[:,None]*spread
    if np.any(temperature <= 0) or np.any(spread < 0) or not np.isfinite(temperature).all():
        raise ValueError('Invalid initial thermal states')
    for case, conditions in weather.items():
        state = temperature.copy()
        for step in range(0, int(max(hours)*3600/STEP)+1):
            hour = step*STEP/3600
            air, sky, convection = boundary(hour,*conditions)
            if step:
                state += STEP*surface_flux(state, air, sky, convection, ids, core, heat)/CAPACITY[ids]
            if hour not in hours:
                continue
            if not np.isfinite(state).all() or np.any(state[0]>state[1]) or np.any(state[1]>state[2]):
                raise ValueError('Invalid or inverted initial-state envelope')
            emitted = EMISSIVITY[ids]*band_radiance(state[1])
            yield case,hour,state.copy(),emitted,air,sky


def draw_curves(path, scenarios, reps, snapshots):
    """Draw labeled small multiples with a shared temperature scale."""
    cells_w,cells_h=330,215
    canvas=Image.new('RGB',(cells_w*4,cells_h*3+75),'#f8fafc')
    draw=ImageDraw.Draw(canvas)
    draw.text((20,10),'Delft | overnight object surface temperatures (°C)',fill='#142333')
    colors=['#1856a8','#bc3b23','#238358','#8956b1','#937110']
    for i,(name,color) in enumerate(zip(scenarios,colors)):
        draw.line((20+250*i,41,42+250*i,41),fill=color,width=3)
        draw.text((50+250*i,35),name.replace('_',' '),fill='#142333')
    displayed = np.stack([state[:, [i for _,i in reps]] for state in snapshots.values()])-CELSIUS_OFFSET
    lower = int(np.floor(displayed.min()/15))*15
    upper = max(lower+15,int(np.ceil(displayed.max()/15))*15)
    for panel,(label,i) in enumerate(reps):
        x0=panel%4*cells_w+42
        y0=panel//4*cells_h+73
        width,height=267,155
        draw.text((x0,y0-15),label,fill='#142333')
        def point(hour,t):
            return (x0+width*hour/10,y0+height*(upper-t)/(upper-lower))
        for t in range(lower,upper+1,15):
            x,y=point(0,t)
            draw.line((x,y,x+width,y),fill='#c9d3df')
            draw.text((x-24,y-5),str(t),fill='#526273')
        hours=sorted(h for case,h in snapshots if case=='clear_calm')
        cool=[point(h,snapshots['clear_calm',h][0,i]-CELSIUS_OFFSET) for h in hours]
        warm=[point(h,snapshots['clear_calm',h][2,i]-CELSIUS_OFFSET) for h in reversed(hours)]
        draw.polygon(cool+warm,fill='#dce8f9')
        for name,color in zip(scenarios,colors):
            draw.line([point(h,snapshots[name,h][1,i]-CELSIUS_OFFSET) for h in hours],fill=color,width=2)
        for h,label in ((0,'18:00'),(3,'21:00'),(6,'00:00'),(10,'04:00')):
            x,y=point(h,lower)
            draw.text((x-12,y+6),label,fill='#526273')
    draw.text((20,canvas.height-18),
              'Blue band: clear/calm initial-state range only. Temperatures are modeled. Scene geometry © OpenStreetMap contributors.',
              fill='#526273')
    canvas.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    started=time.monotonic()
    a.output.mkdir(mode=0o700,parents=True)
    config=json.loads(a.config.read_text())
    if config['sunset_local']!='18:00':
        raise ValueError('This nighttime configuration expects an 18:00 local sunset')
    catalog=objects(a.scene,config)
    reps=[]
    for material in NAMES[1:]:
        idx=next(i for i,row in enumerate(catalog) if row['class_name']==material
                 and row['state_assumption']=='Shared class prior')
        reps.append((material.title()+' · class prior',idx))
    reps.extend((key.rsplit('/',1)[-1]+' · '+('off' if 'Lamp' in key else
                 'cool at sunset' if key.endswith('0') else 'warm at sunset'),
                 next(i for i,row in enumerate(catalog) if row['object_id']==key))
                for key in config['object_overrides'])
    if a.smoke or a.pilot:
        chosen=[i for _,i in reps]
        if a.pilot:
            others=sorted(set(range(len(catalog)))-set(chosen))
            chosen.extend(others[i] for i in np.linspace(0,len(others)-1,64-len(reps),dtype=int))
        catalog=[catalog[i] for i in chosen]
        reps=[(label,i) for i,(label,_) in enumerate(reps)]
    hours=tuple(config['hours_after_sunset'])
    weather=config['weather']
    baseline=evolve(*weather['clear_calm'])[0]
    snapshots={}
    rows=[]
    for case,h,state,emitted,air,sky in simulate(catalog,weather,hours):
        snapshots[case,h]=state
        for i,o in enumerate(catalog):
            key=o['object_id']
            if case=='clear_calm' and h in baseline and o['state_assumption']=='Shared class prior':
                expected=baseline[h][0][:,1,o['material_id']]
                select = slice(None) if o['initial_half_range_k']==3 else slice(1,2)
                if not np.allclose(expected[select],state[select,i],atol=1e-10,rtol=0):
                    raise ValueError(f'Prior solver mismatch: {key}')
            rows.append(dict(object_id=key,class_name=o['class_name'],scenario=case,
                             local_time=f'{(18+h)%24:02}:00',hours_after_sunset=h,
                             air_c=round(air-CELSIUS_OFFSET,3), effective_sky_c=round(sky-CELSIUS_OFFSET,3),
                             low_c=round(state[0,i]-CELSIUS_OFFSET,3),
                             surface_c=round(state[1,i]-CELSIUS_OFFSET,3),
                             high_c=round(state[2,i]-CELSIUS_OFFSET,3),
                             emitted_8_14um_w_m2_sr=round(emitted[i],5)))
    write_csv(a.output/'objects.csv',catalog)
    write_csv(a.output/'profiles.csv',rows)
    final=snapshots['clear_calm',10][1]
    summary=[]
    for i,o in enumerate(catalog):
        temps=[snapshots['clear_calm',h][1,i]-CELSIUS_OFFSET for h in (3,6,10)]
        summary.append(dict(object_id=o['object_id'], class_name=o['class_name'],
            state_assumption=o['state_assumption'], c_at_21=round(temps[0],3),
            c_at_midnight=round(temps[1],3), c_at_04=round(temps[2],3),
            change_21_to_04_c=round(temps[2]-temps[0],3),
            low_c_at_04=round(snapshots['clear_calm',10][0,i]-CELSIUS_OFFSET,3),
            high_c_at_04=round(snapshots['clear_calm',10][2,i]-CELSIUS_OFFSET,3),
            cloud_delta_at_04_c=round(snapshots['cloudier',10][1,i]-final[i],3),
            wind_delta_at_04_c=round(snapshots['higher_wind',10][1,i]-final[i],3),
            warmer_air_delta_at_04_c=round(snapshots['warmer_air',10][1,i]-final[i],3)))
    write_csv(a.output/'object_summary.csv',summary)
    write_csv(a.output/'representative_summary.csv',[dict(display_label=label,**summary[i]) for label,i in reps])
    draw_curves(a.output/'thermal_profiles.png',weather,reps,snapshots)
    dump(a.output/'run.json',dict(objects=len(catalog),scenarios=len(weather),samples=len(rows),
         hours=hours,scene_sha256=digest(a.scene),config_sha256=digest(a.config),
         source_hashes={str(p):digest(p) for p in (Path(__file__),Path('src/weather_thermal.py'))},
         git_commit=subprocess.run(['git','rev-parse','--verify','HEAD'],capture_output=True,text=True).stdout.strip() or None,
         weather=weather, weather_fields=['air_offset_k','wind_m_s','cloud_fraction'],
         scope='Modeled surface state per thermal USD prim. Defaults share material-class parameters. No measured temperature calibration.',
         band_radiance='Emitted 8–14 μm radiance leaving the surface before atmosphere and reflection',
         initial_range='Deterministic initial temperature sensitivity, not a confidence interval',
         license='Scene geometry based on OpenStreetMap data © OpenStreetMap contributors, ODbL',
         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         elapsed_seconds=time.monotonic()-started))
    print(f'{len(catalog)} prims, {len(rows)} profile records in {time.monotonic()-started:.2f}s')


if __name__=='__main__':
    main()
