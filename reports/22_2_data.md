# 22.2 Paired dataset pilot

Three anonymous author-provided sources were used on this machine. Raw files, full manifests and any depictions of people are local and gitignored.

| Dataset | Training and development | Official test subset | Clean subset | Native format | Terms |
| --- | --- | ---: | ---: | --- | --- |
| MSRS | 174 train (88 night), 44 dev (22 night) | 73 (37 night) | 72 (37 night) | 640×480 RGB and 8-bit IR PNG | Author publishes the files for research. Explicit downstream reuse license remains unresolved |
| LLVIP | None | 48 | 47 | 1280×1024 RGB and grayscale-coded JPEG | Noncommercial research, citation and privacy conditions |
| SegFly | None | 40 | 40 | 640×512 JPEG viewer assets | CC BY-NC-SA 4.0 |

- MSRS was published from MFNet with misaligned samples removed and infrared contrast enhanced. A deterministic stride of five within lighting and official split sampled the pinned tree. Dev uses blocks of 60 in filename order exclusively within official training. Filename blocks are acquisition-order proxies and site or scene disjointness is unverified. ThermalGen training includes MSRS. [MSRS](https://github.com/Linfeng-Tang/MSRS/tree/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5)
- LLVIP contains aligned ground pairs under mostly low-light collection conditions. The official archive is 4,003,858,172 bytes. The range downloader reads the ZIP directory and 48 spread test entries per modality plus XML labels. Per-frame lighting, exact timestamp, sensor units and official sequence IDs were unavailable in the sampled records. Repeated viewpoints are visible. [Dataset terms](https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md)
- SegFly contains 15,007 publisher-aligned RGB–thermal pairs. The preview pilot uses only scene_09, the publisher's held-out thermal scene. Viewer rows supplied registered RGB and display LWIR JPEG. These bytes are preserved. Full-resolution original sensor values, poses, and labels were outside the viewer experiment. Viewer offsets past 19999 exceeded the server scan cap for the selected page size. [SegFly](https://huggingface.co/datasets/markus-42/SegFly/tree/3b8fd22435d3cbc9df1e208ecba2e05d231c9c4b)

## Validation

Manifest SHA-256 is `62269ef5edd5473f7f4a1088147bcbed9598bc3890b470842830a3ceded16323`. Pair lengths, decode and dimensions passed for all 379 pairs. MSRS blobs matched their Git hashes and LLVIP members their official ZIP CRCs. The manifest stores separate SHA-256 hashes of each file. Exact byte duplicates within datasets were absent. A low-frequency DCT perceptual hash (≤5 bits per modality) flagged MSRS `00671D` versus dev `00666D` and LLVIP `190434` versus `190073`. The designated test records were excluded from clean splits. Loose near-duplicates and same-site dependence can remain. SegFly is a single scene.

Contact sheets and a visual spot audit used curb lines, building edges, skylights and vehicle outlines. The 192×144 edge audit compares registered support within two pixels against shifts of eight pixels. It is a diagnostic for misregistration and shared structure, with no validation against surveyed ground control. Geometric transforms are identical within each pair. Evaluation uses a documented bilinear common grid of 96×72 (stretch from 5:4 for LLVIP and SegFly), plus a native-grid comparison for seed 42. IR uses fixed 8-bit intensity divided by 255 and fixed luminance conversion for grayscale-coded JPEG. 16-bit loader behavior is unit-tested. Recorded values are non-radiometric.

MSRS person and car masks and LLVIP person annotation boxes provide evaluation labels. [Dataset counts](dataset_counts.json) record connected components by size at the common resolution and lighting metadata where available. Occlusion, semantic aerial labels, calibration, intrinsics and camera pose remain incomplete. SegFly reports use the overall scene metrics and no object-region denominator.

```bash
.venv/bin/python scripts/acquire_msrs.py
.venv/bin/python scripts/acquire_llvip.py
.venv/bin/python scripts/acquire_segfly.py
.venv/bin/python -m src.datasets data/preliminary
.venv/bin/python -m scripts.audit_counts data/preliminary/manifest.json reports/dataset_counts.json
.venv/bin/python -m scripts.registration_audit data/preliminary/manifest.json data/preliminary/registration.csv
```

[Dataset registry](../registry/datasets.csv) records the remaining candidates. A confirmed license for MSRS downstream redistribution and raw aerial radiometry are the most important data prerequisites for moving beyond this pilot.

The median excess RGB-edge support over the shifted control was +.098 for MSRS, +.139 for LLVIP and +.028 for SegFly. Aligned support exceeded the control in 288/291, 48/48 and 35/40 pairs respectively. Assess the aerial result with particular caution because modalities show different texture and the preview covers one site.

The separate adaptation audit sampled 40 CRC-verified pairs from LLVIP official train, leaving the frozen main test manifest intact. A different two-digit filename prefix and a hash screen were required before adaptation. The audit emits its own train provenance in runs/a-external-audit/adapt_manifest.json. See the paired test results in [direction A](22_3_A.md).

An additional temporal pilot extracted eight paired official M3SVD test clips from the author's non-solid 7z archive using anonymous byte ranges. The clips use enhanced RGB and thermal video streams at 640×480, typically 30 FPS (one matched 22 FPS pair). The repository license covers its software and documentation. Dataset-specific redistribution terms remain unresolved, so the clips remain local. This is separate from the still manifest and from calibrated sensor output. [M3SVD release](https://github.com/Linfeng-Tang/M3SVD)
