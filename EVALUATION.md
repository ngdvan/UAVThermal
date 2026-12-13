# Shared evaluation and reporting protocol

- Paired aligned test: Pearson per image (constant images undefined, report count), PSNR/SSIM with fixed documented range, DISTS/LPIPS with documented grayscale conversion, edge precision/recall and RGB leakage. Do not compare unaligned images pixelwise. Report raw and display-normalized metrics separately if applicable.
- Thermal semantics: define hot-region threshold and connected-component matching on dev only; report hot-region retention, false components/image, person/vehicle region recall with explicit denominator, class counts and target-size strata. Distinguish thermal region recall from detector recall. Reuse Group 2 metric implementation if obtained; otherwise mark non-identical definitions.
- Downstream detector: fixed detector trained on real thermal data with no test overlap, compare real vs generated on same paired test labels (mAP50, mAP50:95, recall, false positives). Optional train synthetic vs real vs mixed, equal sample budget and same held-out real test. Do not tune detector on test.
- Three seeds for stochastic shortlisted runs (e.g. 42, 123, 2026); paired bootstrap 95% CI, cluster by sequence/site when possible; report sample counts, paired deltas and uncertainty. Smoke tests may use one seed, explicitly label. Do not select best test seed. Freeze dev-selected configurations before test.
- Qualitative examples chosen by fixed order plus separately labeled worst cases. Include RGB, real thermal, baseline, candidate, masks/errors. Record failures: missing targets, false heat, visible-light leakage, misalignment, saturation, flicker. Report latency, peak VRAM, GPU, resolution, steps and training time.
- No single metric determines winner; discuss Pareto tradeoffs and transfer to aerial domain. Do not infer physical temperature from non-radiometric images. Negative results count as evidence.

## Run table fields
run_id, direction, dataset, split_hash, model_revision, config, seed, n, Pearson, PSNR, SSIM, DISTS, LPIPS, hot_recall, false_hot_per_image, person_region_recall, vehicle_region_recall, detector_mAP, latency, peak_vram, status, artifact_path. Use NA with reason when not applicable.

## Final report structure
Research question; verified literature/data/model registry; environment; method and controls; exact reproduction commands; results and CIs; representative images; failures; limits; recommendation; interface to 22.4; next experiments. Separate reported Group 2 values, reproduced values and new results. No fabricated numbers or claims of state-of-the-art without verified comparison.
