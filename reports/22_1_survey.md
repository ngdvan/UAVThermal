# 22.1 Thermal simulation in 3D

RGB provides visible appearance, silhouette and some material or geometry cues. Relative LWIR also depends on surface temperature, emissivity, angular reflectance, reflected surroundings, path transmission and atmospheric emission, the camera spectral response, exposure and gain mapping. Multiple combinations of those variables produce the same RGB. Shadows and headlights can change RGB independently of LWIR. Geometry and environmental metadata narrow the possibilities.

| Family | Main prerequisite | Strength | Failure mode |
| --- | --- | --- | --- |
| Band-integrated rendering | Mesh or depth and visibility, material and temperature priors, atmosphere and sensor settings | Controlled interventions, consistent projection, inspectable provenance | Incorrect heat priors and omitted reflections or sensor response propagate to the image |
| Paired translation | Registered observations and a held-out sensor/site split | Learns conditional appearance and sensor style | Low-light cues and enhancement curves may fail across sensors. A high PSNR can coexist with missed hot regions |
| Geometry-conditioned generation and reconstruction | Synchronized geometry or estimated depth and labels. Multiview fitting also needs poses and observations | Can preserve boundaries and model view changes | RGB-only area may remain underdetermined. Reconstruction methods evaluated with thermal inputs address an easier observability problem than RGB-only synthesis |

The paper [registry](../registry/papers.csv) ranks relevance to the tasks. The authors released TherA (CVPR, June 2026) with R2T2 and palette conditioning. ThermalGen (NeurIPS 2025) uses conditional flow and a learned style code, with author-supplied B/2 and larger checkpoints. PhysIR-Splat (CVPR 2026) explicitly models thermal radiative transfer with multiview inputs. ThermalGaussian (ICLR 2025) is an earlier RGB–thermal novel-view baseline. Compare these methods on their stated inputs and splits. [TherA](https://arxiv.org/abs/2602.19430), [ThermalGen](https://arxiv.org/abs/2509.24878), [PhysIR-Splat](https://openaccess.thecvf.com/content/CVPR2026/html/Gao_PhysIR-Splat_Physically_Consistent_Thermal_Infrared_Radiative_Transfer_in_3D_Gaussian_CVPR_2026_paper.html), [ThermalGaussian](https://proceedings.iclr.cc/paper_files/paper/2025/hash/03bdba50e3741ac5e3eaa0e55423587e-Abstract-Conference.html).

## Executed scene

```bash
.venv/bin/python -m src.geometry runs/geometry-smoke --smoke
.venv/bin/python -m src.geometry runs/geometry-controlled
.venv/bin/python -m unittest discover -s tests -v
```

The CPU renderer ray-casts a plane and three scene objects. Nearest intersections provide per-pixel semantic IDs, ray length in meters and world normals. Exports include the perspective intrinsics, camera-to-world rotation, sensor-band assumptions, per-ID temperature and emissivity priors, RGB, and a normalized grayscale proxy using trapezoidal Planck integration over 8–14 μm. The comparison target adds a different view-dependent term and atmospheric attenuation. These are synthetic relative intensities. The observed scene grid has RGB, normalized distance, ID, approximate proxy and synthetic target from left to right. Rows correspond to reference, dim light, heat, angle and distance.

Tests assert identical RGB-independent geometry and proxy under a visible-light intervention, positive heating restricted to visible object pixels, decreased projected area at distance, unit normals and identity reprojection. The target varies with view and distance through ray geometry, incidence and transmission. The simulator omits heat transfer, emissivity spectra, spectral atmosphere, thermal shadows, a calibrated sensor model and actual aerial altitude ranges. No second simulator was installed.

I recommend passing co-registered RGB, geometry, camera intrinsics and extrinsics, environment, material priors and an explicit sensor mapping into 22.3. [src/handoff.py](../src/handoff.py) accepts these buffers and returns a relative frame with provenance. The direct interface has atmospheric attenuation, while the benchmark proxy omits it to expose the effect of a model mismatch. 22.4 can consume that interface as an initial rendering baseline.
