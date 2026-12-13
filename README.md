# Research sprint — UAV Digital Twin / Thermal AI

## Scope and sources
- `Nội dung.pdf`, printed p.38: 22.1 survey thermal simulation in 3D; 22.2 collect/standardize thermal training data; 22.3 generative AI for thermal images in complex scenes. 22.4 integration is downstream, not part of this sprint.
- `bao-cao-1711.pdf`, pp.1–15: Group 2 progress, 17/11/2026, nighttime RGB-to-thermal, TherA adaptation. See BASELINE.md.
- Decision 3527/QĐ-BGDĐT, product 47: one simulation-level software. Detailed p.38 specifications are from programme proposal, not independently confirmed as individually approved.

## Research questions
A. Can nighttime RGB-to-thermal models generalize across sensors, datasets and aerial viewpoints?
B. Can modern VLMs provide useful, grounded thermal conditioning rather than hallucinated heat?
C. Can geometry/material/environment-conditioned generative models preserve scene structure and thermal semantics?
D. Can sequence/multi-view conditioning reduce flicker and inconsistent hot regions?

## Start
Open this directory in Codex, place source PDFs in `references/` (copies included), then ask: “Read AGENTS.md and execute the research sprint, starting with environment audit, registry, dataset smoke tests and baseline reproduction. Continue through A–C, and D when feasible. Record actual results and blockers.”

## Downstream constraints (p.38, not extra sprint deliverables)
3 scenes (urban, vegetation, mixed rescue), 6 sample flight scenarios, 10 waypoints, altitude 10–120 m, speed 1–15 m/s, camera 0 to −90 degrees, 5 thermal object groups (people, vehicles, buildings, vegetation, heat sources), 320×256 minimum, grayscale/White Hot/Ironbow, 5,000 generated images with UAV position, camera angle, environmental parameters and object labels; save/load/replay; PNG/JPG and JSON or CSV; installation/user guide. Do not claim these have been implemented by this sprint.

## Isaac Sim night inspection flight

The entrypoint runs a takeoff, three waypoint legs, return, descent, and motor-off landing in [the local night stage](scenes/night_env.usd). A downward-angled RGB camera rides on a PhysX quadrotor body. The onboard scripted controller computes four rotor thrusts and applies their combined force and torque to the body at 60 simulation steps per second. There is no ROS 2 or external autopilot dependency. The [scene assets](scenes/assets/README.md) include two CC0 meshes, warm streetlights, dim blue ambient light, and fixed camera exposure.

### Setup

Use NVIDIA Isaac Sim 6.0.1 with Python 3.12 and an RTX GPU. Complete NVIDIA's license prompt during installation or first launch. This project uses a separate environment from the CPU research benchmarks. [Isaac Sim installation](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/install_python.html)

```bash
source ~/.venvs/uavthermal-isaacsim-6.0.1/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'isaacsim[all,extscache]==6.0.1.0' --extra-index-url https://pypi.nvidia.com
python -m pip install diffusers==0.35.2 safetensors==0.7.0 timm==1.0.22 torchdiffeq==0.2.5 huggingface-hub==0.36.0 trimesh==4.11.1
```

From the repository root, follow the ThermalGen and SD VAE EMA acquisition commands in the [model acquisition notes](reports/REPRODUCE.md#model-acquisition) if the local checkpoints or reviewed ThermalGen source are missing. The flight loads those files locally. The stage ships with the project. To regenerate it after changing lighting or geometry, run `python scripts/run_night_thermal_sim.py --build-scene`.

### Run

```bash
python scripts/run_night_thermal_sim.py --output outputs/night-flight
```

Use `--gui` on a machine with a graphical session. Choose a fresh output directory for each run. The default capture rate is 4 Hz and the generator uses eight fixed Euler steps. Tune those independently with `--capture-hz` and `--ode-steps`.

The capture loop copies each 320×256 RGB frame and submits it to one CUDA worker. A busy worker causes the next scheduled capture to be skipped and counted, keeping the queue bounded. ThermalGen-B/2 accepts RGB only. The wrapper passes float32 `[1,3,128,160]` in `[-1,1]`, decodes one channel and maps the output to an 8-bit image at the capture resolution. The exported intensities represent generated relative thermal appearance. No depth, semantic, or temperature channel is passed to the checkpoint.

Each output contains matching `rgb/`, `thermal/`, and side-by-side `comparison/` PNGs. `frames.jsonl` records the simulation step, simulation time, camera pose, and inference time for each pair. `flight.csv` records the vehicle state and rotor commands. `summary.json` records model revisions, realized throughput, skipped captures, waypoints, and touchdown.

### Verified run

The RTX 5070 Ti completed all six waypoints and settled on the pad. The headless test saved 76 pairs over 19.8 seconds of flight and settling, with 78 ms median inference and zero busy skips. The GUI run saved 75 pairs with one busy skip. The runs establish synchronization and throughput for this configuration. The generated images show weak correspondence on some small objects, and this scene has no calibrated thermal reference. Local artifacts are in `outputs/night-flight-20261209/` and `outputs/night-flight-gui-20261209/`. See the [run record](reports/STATUS.md#isaac-sim-night-flight-on-2026-12-09-asiabangkok).

## Replay a drone RGB video with simulated thermal vision

Use the ThermalGen checkpoints and CUDA Python environment from the night-flight setup above. The replay also needs FFmpeg with libx264. If FFmpeg is outside PATH, pass its executable with `--ffmpeg`.

```bash
python scripts/replay_thermal_video.py drone-flight.mp4 outputs/drone-thermal-replay \
  --fps 10 --rgb-brightness 0.35
```

Open `replay.mp4` for synchronized RGB on the left and generated White Hot thermal on the right. The output directory also contains `replay.json` with the input hash, playback settings, model revisions, frame count, and inference timing. The output uses constant-rate sampling, preserves the source framing with padding, and omits audio. Choose a fresh output directory. For an already-dark night recording, keep the default RGB brightness of 1.

The brightness option dims only the RGB display. ThermalGen uses the source RGB at its original brightness after resizing. The thermal panel is generated relative intensity. This is recorded-route playback with the original camera movement. Interactive steering and repeatable physical heat conditions use the separate Isaac Sim scene workflow.

For 16:9 footage, try `--width 640 --height 360 --wide-model-input`. Display padding is now applied after inference. The 256×144 input preserved somewhat more aerial structure in the VTUAV diagnostic, but the generated frames still lost features visible in the recorded thermal channel. See the aerial replay follow-up in [STATUS.md](reports/STATUS.md).
