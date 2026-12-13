# Delft night-flight thermal comparison

The previous Isaac Sim experiment flew for 19.8 s over a 42 × 42 m procedural stage and saved 76 synchronized RGB–ThermalGen pairs. It established live capture and inference. This experiment extends the evaluation to a larger mapped neighborhood and uses a shared capture set to isolate differences between generators. [Previous experiment](STATUS.md#isaac-sim-night-flight-on-2026-12-09-asiabangkok)

## Scene and flight

A roughly 405 × 423 m OpenStreetMap extract of Delft around Oostpoort anchors the roads, buildings, waterways and mapped trees. Isaac Sim 6.0.1 extrudes 708 building outlines and renders 919 road segments, 82 water elements and 52 trees. The scene adds 18 warm lights and 16 simplified parked vehicles. Building heights use tags where available and capped estimates otherwise. Materials, illumination, parked vehicles and thermal priors are simulated. The scene has no surveyed terrain, photogrammetric facade textures, or synchronized real thermal imagery. Map data © OpenStreetMap contributors, available under the Open Database License. [Attribution and license](https://www.openstreetmap.org/copyright)

The PhysX flight reached all nine waypoint targets including takeoff and landing. It covered 540.3 m over 157.7 simulated seconds, peaked at 42.0 m altitude and reached 4.08 m/s. After disarming, the vehicle settled within 1 mm horizontally of the launch point. The stabilized camera looked toward the neighborhood as its down-angle varied between 40° and 72°. RGB, distance and semantic IDs share the 320×256 camera and simulation time. The 38 captures were sampled every 4 s above 10 m. Ground collision is enabled. Most structures are render geometry and the route is planned above their assigned heights.

The reference is a relative LWIR proxy using geometry, scene-assigned temperatures and emissivities, reflected radiation, and gray atmospheric attenuation. This reference tests whether RGB-only generators recover scene-assigned heat. Agreement measures do not establish real sensor accuracy. The prior renderer has privileged geometry and material inputs.

## Reproduce

Run from the repository root with GPU device access and the existing Isaac Sim environment documented in the README. Use fresh run directories. The OSM source changes over time. The local snapshot `data/delft-night.osm` has SHA-256 `357d31ad7cb51d688951f1ac432d4a0fe464c4fd1e2f633949c0803fc2d63c41`. [Map snapshot source](https://api.openstreetmap.org/api/0.6/map?bbox=4.3652,52.0085,4.3711,52.0123)

```bash
~/.venvs/uavthermal-isaacsim-6.0.1/bin/python -u scripts/delft_night_flight.py \
  --map data/delft-night.osm --output runs/delft-final --interval 4
~/.venvs/uavthermal-isaacsim-6.0.1/bin/python -u scripts/compare_delft_models.py \
  runs/delft-final runs/delft-final-models --seeds 42 123 2026
.venv/bin/python scripts/score_delft_models.py runs/delft-final runs/delft-final-models
```

The generator wrappers use the same 160×128 RGB input size and produce 320×256 outputs with fixed display mapping. ThermalGen-B/2 uses eight fixed Euler steps and unconditional class 1000. TherA uses eight DDIM steps with the released NIGHT cache and original dual guidance. Per seed the initial noise is fixed across frames. Native model-specific preprocessing and decoding are preserved. These are single-scene, offline replay timings after one warm-up per model.

- [Flight manifest and scene configuration](../runs/delft-final/flight.json)
- [Model settings, checkpoint hashes and frame manifest hash](../runs/delft-final-models/models.json)
- [Fixed-order comparison grid](../runs/delft-final-models/comparison.png) and [animated flight comparison](../runs/delft-final-models/flight-comparison.webp)
- [Per-frame results](../runs/delft-final-models/per_frame.csv) and [aggregates with leg resampling intervals](../runs/delft-final-models/aggregate.csv)

## Results

Each learned model successfully generated 114 images from 38 frames and three seeds. Metrics below give each populated flight leg equal weight. The aggregate CSV includes 95% bootstrap intervals from resampling legs within the same flight. These intervals describe within-flight variability and leave cross-site uncertainty unresolved.

| Model | PSNR (dB) | SSIM | Hot recall | Hot precision | Predicted hot pixels | Median / p95 |
|---|---:|---:|---:|---:|---:|---:|
| RGB grayscale | 16.50 | 0.339 | 0.11% | 71.43% | 0.00076% | — |
| ThermalGen-B/2 | 15.12 | 0.677 | 60.90% | 0.28% | 53.93% | 38.7 / 39.7 ms |
| TherA NIGHT | 12.54 | 0.474 | 50.26% | 0.27% | 44.60% | 420.1 / 422.5 ms |

Only 0.28% of proxy pixels passed the fixed 0.35 hot threshold. High recall for the generators coincided with excessive hot area. Grayscale almost never crossed the threshold, so its precision has a very small denominator. Across legs containing vehicles with sufficient neighboring road pixels, average generated vehicle-to-road intensity contrast was approximately −0.001 for ThermalGen and +0.013 for TherA, compared with about +0.28 in the proxy on qualifying frames. Grayscale's higher PSNR reflected better average intensity agreement and very low hot recall.

ThermalGen had the stronger SSIM and ran about 11× faster than TherA here. Its p95 was under the 250 ms budget for inference alone at 4 Hz, while TherA's exceeded that budget. These timings do not measure capture or display latency. The sparse replay is unsuitable for temporal flicker evaluation. For this scene, the direct geometry/material renderer remains the practical choice for controlling where heat appears. ThermalGen is the faster learned comparison when only RGB is available, with substantial limitations in localizing simulated heat.

Scene authoring and flight capture used 32.59 s wall time with about 8.68 GiB peak host RSS. Model inference including startup and checkpoint hashing took 60.71 s with about 6.78 GiB peak host RSS. Peak PyTorch CUDA allocation was 1,413 MiB for ThermalGen and 4,999 MiB for TherA. Scoring and visual exports took 4.34 s. The [flight checksums](../runs/delft-final/checksums.json) record input and source hashes. The [model registry](../registry/models.csv) records checkpoint provenance and licenses.
