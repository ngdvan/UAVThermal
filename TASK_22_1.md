# 22.1 — Thermal simulation in 3D: survey + executable baselines

## Questions
What information is recoverable from RGB alone? Which variables (material emissivity, temperature, reflected radiation, atmosphere, distance, viewing angle, sensor response, AGC) require metadata or assumptions? Which approaches can produce spatially aligned thermal appearance from virtual scenes?

## Work
- Search recent literature (2024 onward plus foundational work) for RGB-to-thermal translation, conditional diffusion/flow matching, thermal rendering, thermal NeRF/3D Gaussian Splatting, aerial thermal datasets, video consistency. Search official CVF/arXiv/publisher and author repositories. Verify TherA/ThermalGen exact identity and releases. Record paper, DOI/arXiv, date, code, weights, license, data, metrics, limitations and reproducibility status. Rank by task relevance, not date alone.
- Compare three families: physical/approximate thermal rendering; paired image translation (pix2pix, diffusion); geometry-conditioned generation. Include simple grayscale/constant baselines to expose metric pitfalls.
- Build minimal local 3D test scene (Blender or available simulator) with depth, normals, semantic IDs, camera pose, and per-object thermal priors. Export RGB, depth, masks, metadata. Produce relative thermal proxy using material/temperature assumptions and optional band-integrated Planck response; clearly label non-radiometric outputs. No claim of calibrated temperature without calibrated measurements.
- Run controlled changes of camera angle, distance, object thermal prior and visible illumination. Check geometry projection, occlusion, invariance to RGB lighting where thermal conditions fixed. Save visual grid and tests. Compare alternative simulator only if feasible.

## Deliver
`reports/22_1_survey.md`, paper registry, executable scene export and thermal proxy baseline, comparison table and recommended conditioning variables for 22.3. Do not implement complete 22.4 flight simulator.
