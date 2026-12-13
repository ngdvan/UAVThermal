# Paired RGB–thermal video evaluation

A frozen CPU Translator trained on MSRS night pairs was applied independently to each RGB frame at 96×72. The same predictions were compared with recursive 50:50 smoothing, with and without RGB optical-flow warping. No model or threshold was tuned on these sequences. This is a follow-up to direction D using seed 42 and the existing checkpoint. ThermalGen and TherA were outside this run.

| Dataset | Sequences / frame pairs | Stable-region flicker, independent → flow | Paired flicker delta, 95% clip bootstrap | Frame MAE, independent → flow | Thermal-change MAE, independent → flow |
| --- | ---: | ---: | ---: | ---: | ---: |
| M3SVD enhanced test | 30 / 900 | .000523 → .000316 | [−.000248, −.000172] | .084259 → .084234 | .114065 → .113829 |
| VTUAV via RefRT test | 6 / 96 | .001075 → .000745 | [−.000432, −.000221] | .310809 → .310725 | .080293 → .080240 |
| KAIST test mirror | 6 / 96 | .004122 → .002241 | [−.002441, −.001357] | .087759 → .087752 | .067405 → .067070 |

Flow smoothing reduced stable-region flicker by about 40%, 31% and 46%, respectively. The frozen model was already smoother than observed thermal in every dataset. Frame error and thermal-change error barely moved. Unwarped smoothing increased VTUAV flicker to .001440. Optical-flow consistency masks retained 92.6% of VTUAV pixels and 56.8% of KAIST pixels on average. KAIST's one-second interval limits the result's relevance to native-rate video. Compare variants within each dataset because sampling intervals, display mappings, and resizing differ. The intervals resample clips and describe this sample. The experiment evaluates normalized display intensity and supplies no calibrated temperature or object-level heat-persistence estimates.

## Data and access

- M3SVD covers all 30 official enhanced RGB/IR test clips, with 30 frames per clip from indices 16 through 132 at stride four. The range downloader fetched the 44 previously missing archive members using 499,131,115 bytes. The acquisition excludes the altered noise and blur streams. [Author release](https://github.com/Linfeng-Tang/M3SVD)
- VTUAV uses six evenly spaced eligible sequence names in the RefRT VTUAV test subset, including vehicle and pedestrian scenes. Each window contains the first 16 pairs sampled every four source frames. The archive entries matched by filename and passed ZIP CRC verification. The official Drive archive returned a quota error. The experiment used byte ranges from the public RefRT archive and retains VTUAV's CC BY-NC 4.0 terms. The original benchmark applies the initial-frame registration to the full sequence. Residual pixel-level alignment was unaudited. [VTUAV release](https://zhang-pengyu.github.io/DUT-VTUAV/) · [Pinned RefRT archive](https://huggingface.co/datasets/jz-fan/RefRT/tree/0c3198e110a5b58f3bc83c2abf62c49d4cae9abc)
- KAIST uses the first 16 published test samples of sequence V000 in each of sets 06–11, spanning three day and three night sets. The mirror supplies every 20th frame of the 20 Hz capture. The run verified ordered frame IDs, paired dimensions and decoding, and froze a SHA-256 hash per file. Publisher checksums apply to the official archive and were unavailable for individual mirror frames. [KAIST release and terms](https://soonminhwang.github.io/rgbt-ped-detection/) · [Pinned frame mirror](https://huggingface.co/datasets/koifisharriet/KAIST-Multispectral-Pedestrian-Benchmark/tree/e0b3fec736a317101174e1e84d076095eae7be14)

## Reproduce scoring

Use the existing CPU environment and checkpoint from the [reproduction guide](REPRODUCE.md). Use fresh output directories for reruns. The first command derives the official M3SVD enhanced test member names from the archive index and skips existing local files.

```bash
.venv/bin/python scripts/acquire_m3svd.py
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import subprocess

root = Path('data/m3svd')
records = json.loads((root / 'archive.json').read_text())['members']
prefixes = ('test/visible_Enhance/', 'test/infrared_Enhance/')
missing = [r['path'] for r in records if r['path'].startswith(prefixes)
           and not (root / 'video' / r['path']).is_file()]
if missing:
    subprocess.run(['.venv/bin/python', 'scripts/acquire_m3svd.py',
                    '--budget-mib', '768', '--members', *missing], check=True)
PY
.venv/bin/python scripts/acquire_temporal_frames.py vtuav
.venv/bin/python scripts/acquire_temporal_frames.py kaist
export OPENBLAS_NUM_THREADS=1
checkpoint=runs/a-calibrated/night-42.pt
.venv/bin/python -m src.real_temporal "$checkpoint" runs/d-m3svd-final
.venv/bin/python -m src.real_temporal "$checkpoint" runs/d-vtuav-final --frame-manifest data/vtuav-temporal/windows-16.json
.venv/bin/python -m src.real_temporal "$checkpoint" runs/d-kaist-final --frame-manifest data/kaist-temporal/windows-16.json
```

Each run directory holds the manifest, input and checkpoint hashes, per-frame and clip-level CSVs, aggregate uncertainty, and a private comparison grid. The imagery and video remain local.
