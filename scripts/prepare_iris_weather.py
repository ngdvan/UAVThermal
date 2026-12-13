"""Prepare one fixed-view IRIS subset and its published station weather."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from src.records import digest, dump, write_csv

NS = {'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def station_rows(archive, start, end):
    values = defaultdict(list)
    headers = []
    with ZipFile(archive) as outer:
        for name in sorted(n for n in outer.namelist() if n.startswith(('WS_6','WS_7','WS_8'))):
            with ZipFile(BytesIO(outer.read(name))) as station, ZipFile(
                    BytesIO(station.read(station.namelist()[0]))) as book:
                strings = [''.join(node.itertext()) for node in ET.fromstring(
                    book.read('xl/sharedStrings.xml')).findall('x:si',NS)]
                with book.open('xl/worksheets/sheet1.xml') as xml:
                    for _, row in ET.iterparse(xml, events=['end']):
                        if row.tag != '{'+NS['x']+'}row':
                            continue
                        cells = {}
                        for cell in row:
                            v = (''.join(cell.find('x:is',NS).itertext())
                                 if cell.get('t')=='inlineStr' else
                                 cell.findtext('x:v',namespaces=NS))
                            if v is not None:
                                cells[re.match(r'[A-Z]+',cell.attrib['r'])[0]] = (
                                    strings[int(v)] if cell.get('t')=='s' else v)
                        row.clear()
                        if cells.get('A')=='Line#':
                            headers.append(cells.get('E'))
                            continue
                        try:
                            ts = datetime.strptime(cells['B']+' '+cells['C'],'%d/%m/%y %H:%M:%S')
                        except (KeyError,ValueError):
                            continue
                        if ts > end:
                            break
                        if ts >= start and 'H' in cells and ('E' in cells or 'L' in cells):
                            values[ts].append((float(cells.get('E',cells.get('L'))),float(cells['H'])))
    return [dict(timestamp=t.isoformat(),air_c=float(np.median(v,axis=0)[0]),
                 wind_m_s=float(np.median(v,axis=0)[1])) for t,v in sorted(values.items())],headers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('daily_zip',type=Path)
    p.add_argument('station_zip',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--start',required=True)
    p.add_argument('--end',required=True)
    p.add_argument('--count',type=int,default=12)
    a=p.parse_args()
    first,last=map(datetime.fromisoformat,(a.start,a.end))
    a.output.mkdir(mode=0o700,parents=True)
    with ZipFile(a.daily_zip) as z:
        images=[]
        for name in z.namelist():
            path=Path(name)
            if path.parent.name=='view-1' and path.stem.startswith('snap-') and path.suffix=='.jpeg':
                ts=datetime.strptime(path.stem[5:],'%Y-%m-%dT%H-%M-%S.%f')
                if first<=ts<=last:
                    images.append((ts,name))
        images.sort()
        if len(images)<a.count:
            raise ValueError(f'Only {len(images)} view-1 frames in requested interval')
        targets=np.linspace(first.timestamp(),last.timestamp(),a.count)
        selected=[min(images,key=lambda e:abs(e[0].timestamp()-t)) for t in targets]
        if len(set(selected))!=a.count:
            raise ValueError('The requested cadence repeats images')
        rows=[]
        for ts,name in selected:
            path=a.output/Path(name).name
            path.write_bytes(z.read(name))
            rows.append(dict(path=str(path),timestamp=ts.isoformat()))
    weather,headers=station_rows(a.station_zip,first-timedelta(hours=1),last+timedelta(hours=1))
    if not weather:
        raise ValueError('No published IRIS weather records match the requested dates')
    write_csv(a.output/'frames.csv',rows)
    write_csv(a.output/'weather.csv',weather)
    dump(a.output/'provenance.json',dict(frame_count=len(rows),weather_count=len(weather),
         station_metadata=headers, source_sha256={str(p):digest(p) for p in (a.daily_zip,a.station_zip)}))


if __name__=='__main__':
    main()
