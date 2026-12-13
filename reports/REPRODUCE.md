# Reproduce the CPU research runs

Run from the repository root. The existing research documents and PDFs remain unchanged. Source files and reports are the tracked deliverables. Keep `data/`, `checkpoints/`, and `runs/` local. Existing runs contain private sample imagery. Save reruns under new run names.

```bash
uv venv .venv
uv pip install --python .venv/bin/python 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --index https://download.pytorch.org/whl/cpu
sed '/^torch==/d; /^torchvision==/d' requirements.lock > /tmp/uav-requirements-cpu.txt
uv pip install --python .venv/bin/python -r /tmp/uav-requirements-cpu.txt
.venv/bin/python -m unittest discover -s tests -v
```

Use the acquisition commands in [22.2 data](22_2_data.md). The source URLs and fixed versions are in [datasets](../registry/datasets.csv) and [models](../registry/models.csv). For an image run, redirect stdout to a run-specific log and collect resource use with `/usr/bin/time -v` on Linux. The run JSON also records source hashes and peak RSS. The workspace had no Git commit, so provenance records `git_commit: null`.

## Model acquisition

```bash
repo=arplaboratory/ThermalGen
git clone "https://github.com/$repo.git" checkpoints/thermalgen-code
git -C checkpoints/thermalgen-code checkout --detach 681f8f96be1bb55779b49e10af0a273ff8e74895

.venv/bin/python scripts/acquire_model.py xjh19972/ThermalGen-B-2 8df3bbd9e396a4667202b850414711195f2634d5 checkpoints/thermalgen-b config.json model.safetensors --parallel-large
.venv/bin/python scripts/acquire_model.py stabilityai/sd-vae-ft-ema f04b2c4b98319346dad8c65879f680b1997b204a checkpoints/sd-vae-ema config.json diffusion_pytorch_model.safetensors
.venv/bin/python scripts/acquire_model.py depth-anything/Depth-Anything-V2-Small-hf 5426e4f0f36572d16453bbda7a8389317b1bef99 checkpoints/depthv2 config.json preprocessor_config.json model.safetensors

smol_files=(config.json generation_config.json preprocessor_config.json processor_config.json tokenizer_config.json tokenizer.json special_tokens_map.json chat_template.json model.safetensors)
.venv/bin/python scripts/acquire_model.py HuggingFaceTB/SmolVLM-256M-Instruct d039ab0d4b9311b617e8ffec1d06c8464364aeb3 checkpoints/smol256 "${smol_files[@]}"
.venv/bin/python scripts/acquire_model.py HuggingFaceTB/SmolVLM-500M-Instruct 753c1752602b5e739af7a7fa6947a635051897a3 checkpoints/smol500 "${smol_files[@]}"
.venv/bin/python scripts/acquire_model.py florence-community/Florence-2-base-ft 0b03b6f15a4a211370fb204aee4e7dd48887ea37 checkpoints/florence-native config.json generation_config.json preprocessor_config.json processor_config.json tokenizer_config.json tokenizer.json special_tokens_map.json vocab.json merges.txt added_tokens.json model.safetensors

.venv/bin/python scripts/acquire_model.py donkeymouse/TherA f06978ac1f99b167ecfa6d0b8a67a397fa7a6ce8 checkpoints/thera model.pt palettes/NIGHT.pt merged_models/unet/config.json merged_models/adapter/config.json stable-diffusion/vae/config.json stable-diffusion/vae/diffusion_pytorch_model.safetensors stable-diffusion/scheduler/scheduler_config.json --parallel-large
curl -fLsS https://raw.githubusercontent.com/donkeymouse/TherA/206b6ebd0d3d4d0d75fc2fde8863e5e190c92673/lavi_bridge/modules/adapters.py -o data/thera-textadapter.py
```

Training checkpoints from this sprint contain weights, optimizer state, seeds and the step count when applicable. Model downloads are checked against Hub SHA-256 for LFS files, Git blobs or ZIP CRC for the original datasets. The system had sufficient disk and RAM. Applicable Hugging Face terms acknowledgments were left untouched for gated candidates.

## Evaluation

- [Direction A commands and methods](22_3_A.md)
- [Direction B commands and methods](22_3_B.md)
- [Direction C and D commands and methods](22_3_C.md)
- [Status, execution and blockers](STATUS.md)

The relative frame interface takes `rgb[H,W,3]`, per-pixel distance `depth_m[H,W]`, `semantic_ids[H,W]`, a pose dictionary containing `position_m` and `camera_to_world_rotation`, and environment/material dictionaries as emitted by `src.scene.render()`. It returns float32 intensity in [0, 1] and provenance. Inputs use meters and explicit Kelvin priors. Consumer software can use the pose and ID buffers as metadata and the intensity grid as a synthetic sensor-like observation.

Source hashes in the current run files were collected when the run finished. Some independent experiment modules were refined while other tests were running. The frozen manifest hash, checkpoints, configuration, command and logs fix each reported comparison. Older saved bootstrap interval endpoints may vary slightly on replay because the metric iteration order was subsequently stabilized. Point estimates are unaffected by that reporting change.

## Isaac Sim headless thermal smoke

Use a local Isaac Sim 6.0.1 installation with its standalone `python.sh` or an isolated Python 3.12 environment using NVIDIA's pinned `isaacsim[all,extscache]==6.0.1.0`. The first runtime launch requires the operator to review and accept NVIDIA's Omniverse EULA. The compatibility checker entry point for the Python package installation is `isaacsim isaacsim.exp.compatibility_check`. [NVIDIA installation and first launch](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/install_python.html)

From the repository root, run with the standalone distribution's interpreter and choose a new output directory.

```bash
/path/to/isaacsim/python.sh scripts/isaac_thermal_smoke.py --output runs/isaac-thermal-smoke
```

The script creates a procedural inspection scene with ground, a shed and a heater. Two camera poses and two illumination levels yield four aligned 320×256 RGB, depth and semantic captures. Applying two heater priors per capture yields eight relative White Hot PNGs. Metadata records the camera transform and model assumptions. The script checks that heating changes the visible heater only and that a lighting change preserves the thermal proxy at fixed pose and heat. It uses a simplified 8–14 μm radiance model with assumed temperature, emissivity, reflected background and atmospheric attenuation. The test covers geometry-conditioned relative LWIR output. Isaac Sim 6.0.1 completed the headless test on 2026-12-09. See `runs/isaac-smoke-tcIgXi` for the capture files, visual comparison, verification table and logs. For the validated Python package installation, replace `/path/to/isaacsim/python.sh` in the command above with `~/.venvs/uavthermal-isaacsim-6.0.1/bin/python`.
