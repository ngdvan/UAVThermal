# 22.2 — Data acquisition and standardization

## Candidate datasets (verify official availability and terms before download)
| Dataset | Intended role | Caution |
|---|---|---|
| MSRS | reproduce Group 2 | training overlap and near duplicates |
| LLVIP | nighttime cross-domain | verify alignment, labels and split |
| KAIST multispectral pedestrian | day/night and sequence | registration and annotation versions |
| FLIR ADAS | sensor/domain shift | RGB/thermal pairing and alignment not guaranteed |
| M3FD | diverse paired scenes | verify license and day/night metadata |
| DroneVehicle | aerial RGB/IR vehicle domain | alignment, annotations, sensor characteristics |
| HIT-UAV | aerial thermal detection | thermal-only; not paired translation ground truth |
| other recent aerial RGB/LWIR datasets | aerial validation | verify actual pairing, camera pose, license |

Search official dataset pages/repositories and download a permitted subset automatically; expand after audit. Do not treat unpaired data as aligned pairs. If access requires login or terms acceptance, log and choose public alternative. Prioritize MSRS, LLVIP and at least one aerial source. No invented download URLs.

## Pipeline
1. Manifest fields: dataset, sample_id, sequence/site, timestamp, rgb_path, thermal_path, annotation_path, split, day/night, aerial/ground, camera/sensor, bit depth, radiometric flag, alignment quality, pose/environment (nullable), source/license, hash. Preserve raw files. Record missing metadata explicitly.
2. Validate decoding, dimensions, pairing, duplicate hashes and near duplicates (perceptual hash plus sequence review); check registration via landmarks/edges and visual audit, not RGB intensity correlation alone. Record exclusion reasons. Never warp test ground truth to match predictions.
3. Split by sequence/site before augmentation; preserve official split and report clean subset separately. Freeze manifests and hashes. Separate train/dev/test; no prompt tuning or normalization statistics from test. Cross-dataset zero-shot and adaptation protocols distinct.
4. Preserve raw thermal bit depth and sensor metadata. For display use documented fixed mapping or sensor AGC; never confuse 8-bit intensity with Celsius. Apply identical geometric transforms to paired images/masks; document resize and aspect ratio. Maintain native and common-resolution evaluation.
5. Audit counts by object class, lighting, viewpoint, occlusion, target size, background and sensor. Human labels only when licensed; VLM pseudo-labels flagged, not ground truth. Use no face identification. Keep raw and generated data separate.

## Deliver
Download scripts with resume/checksums, registry, validated manifests, dataset cards, sample contact sheets, leakage report, frozen split hashes, data loader tests. Report actual counts, disk, license and blockers. Dataset acquisition is internal research; 5,000 generated images is downstream programme specification, not a requirement to download 5,000 real pairs now.
