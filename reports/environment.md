# Environment

2026-12-08 (Asia/Bangkok). Linux x86_64, Intel i9-14900K (32 logical CPUs), 62 GiB RAM, 8 GiB swap, 3.3 TiB disk free at start. PCI detects NVIDIA device 2c05 but nvidia-smi cannot communicate with its driver. Intel graphics nodes exist. No Blender on PATH. Python 3.12.3. No system pip or ensurepip. Created an isolated environment with uv. Repository has no commits, simulator, code, datasets, or checkpoints at start. User-provided Markdown and PDFs were untracked and preserved. No system changes.

Ubuntu 24.04.4 LTS. The first uv dependency command detected the shell's parent virtualenv and was interrupted during dependency download. Subsequent package commands target the project interpreter explicitly with --python. No completed install in the parent environment was observed. CUDA was false in the installed PyTorch CPU build. All benchmarks ran locally. No credentials, paid APIs, direct private-image uploads, dataset gate acknowledgments, GPU driver changes or system package modifications were needed.

Environment replay uses the pinned requirements.lock and direct PyTorch CPU wheels. Execution time varies with concurrent model downloads and CPU runs. Measured process RSS and elapsed values are recorded in each run; /usr/bin/time -v logs include process startup and model loading.

## Isaac Sim recheck on 2026-12-08 (Asia/Bangkok)

`nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv` succeeded. The RTX 5070 Ti is bound to driver 595.112.07 and reports 16,303 MiB VRAM. NVIDIA device nodes and `/usr/share/vulkan/icd.d/nvidia_icd.json` are present. RAM was 62 GiB with 57 GiB available and 3.3 TiB disk free. Python is 3.12.3. No Isaac Sim executable, Python package, or checked-in USD scene was found. The default Docker socket was unavailable. NVIDIA documentation was reachable, and no simulator components were installed.

NVIDIA's 6.0.1 requirements list 16 GB VRAM and Linux driver 595.58.03. The local hardware makes a small headless test plausible, subject to the official compatibility check. [Isaac Sim 6.0.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html)

## Night flight on 2026-12-09 (Asia/Bangkok)

Isaac Sim 6.0.1.0 and PyTorch 2.11.0+cu130 ran in `~/.venvs/uavthermal-isaacsim-6.0.1`. CUDA inference and RTX rendering shared the RTX 5070 Ti. Installed Diffusers 0.35.2, safetensors 0.7.0, timm 1.0.22, TorchDiffEq 0.2.5, and Hugging Face Hub 0.36.0 in that isolated environment. Used the preinstalled trimesh 4.11.1, NumPy 2.3.1 and Pillow 12.2.0. No ROS 2 installation or ROS package was found. GUI test used the existing local X11 session. Current source and stage digests are saved with the run. The repository had no Git commit at verification.

### Delft flight recheck (2026-12-09, Asia/Bangkok)

The default tool sandbox hides `/dev/nvidia*` and `/dev/dri`, so its `nvidia-smi` reports a driver communication error. The authorized host-side query detected the GeForce RTX 5070 Ti with 16,303 MiB and driver 595.112.07. Isaac Sim 6.0.1 ran in the existing Python 3.12 environment at `~/.venvs/uavthermal-isaacsim-6.0.1`. Host RAM was 62 GiB with 56 GiB available and the workspace volume had 3.3 TiB free. The only new download was the 2.7 MiB OSM map extract. The existing CPU environment ran metric scoring and tests, with no new packages installed.

## Paired video evaluation follow-up

The sandboxed NVIDIA query could not communicate with the driver. The paired video evaluator uses the existing pinned Python CPU environment with the MSRS-trained night Translator checkpoint. At start there was 3.3 TiB free disk and 56 GiB available RAM. Sandboxed DNS was unavailable and public dataset requests used authorized host network access. All images and video stayed under ignored local data and run directories.

## RGB video thermal replay, 2026-12-11

The existing Isaac Sim Python environment supplied CUDA PyTorch and the local ThermalGen checkpoint. The host RTX 5070 Ti reported 16,303 MiB VRAM. FFmpeg 7.0.2 was supplied by the existing CPU environment's imageio-ffmpeg package. The replay invokes FFmpeg as an executable and does not import the CPU environment's Python packages. No downloads or installations were required.

## Recent aerial downloads evaluation, 2026-12-12 (Asia/Bangkok)

The existing pinned `.venv` supplied Python 3.12.3, PyTorch 2.7.1+cpu and Diffusers 0.35.2. Sandboxed NVIDIA device nodes were unavailable, so ThermalGen ran locally with four CPU threads. The host exposed 62 GiB RAM (54 GiB available at inspection) and 3.3 TiB free workspace disk. The repository had no HEAD commit. Run metadata identifies checked source files by SHA-256. All inputs and weights were already local. No network transfer of imagery or package installation was required.

## DroneVehicle transfer training

Host-side CUDA was available on the existing RTX 5070 Ti with driver 595.112.07. The isolated Isaac Sim environment supplied PyTorch 2.11.0+cu130 and the local ThermalGen checkpoint and VAE. The existing CPU environment handled annotation screening and metrics. Disk had 3.3 TiB free after extraction. No dependencies or data were downloaded for this run.

## RGB object and edge refinement

The existing pinned CPU environment supplied PyTorch 2.7.1+cpu and Transformers 4.57.3. Florence-2 ran locally with four CPU threads. The experiment reused the already-generated epoch-3 ThermalGen arrays and the local pinned detector checkpoint. No download, GPU job or dependency change was needed for the paired pilot.

## Fixed-scene weather controls, 2026-12-13

Used Python 3.12.3 and the existing pinned CPU environment. Sandbox CUDA was unavailable and no GPU was needed. Used stored Isaac Sim outputs and stored ThermalGen seed-42 textures. At inspection, 55 GiB RAM and 3.3 TiB disk were available. No packages or data were downloaded.

## Observed-weather dataset pilots, 2026-12-13

Ran in the existing pinned CPU Python environment. Sandboxed DNS was restricted; approved host HTTP was used for public metadata and downloads. Existing disk had 3.3 TiB free and RAM had 55 GiB available. No global packages installed. Extracted the Ubuntu Noble ExifTool 12.76+dfsg-1 package to `/tmp/uav-exiftool/package` after SHA-256 matched the APT catalog (`4e9c3d6c9804a4ffb19721be60f67ed9b58fb9807cc267f54223f3c05fd3c11f`). With `PERL5LIB=/tmp/uav-exiftool/package/usr/share/perl5`, used `/tmp/uav-exiftool/package/usr/bin/exiftool` for local decoding. Local raw inputs occupy about 1.3 GiB. No image uploads or paid APIs were used.

## Delft object thermal profiles

Read the saved Delft stage with the existing Isaac Sim Python USD bindings on CPU. The RTX 5070 Ti reported 16,303 MiB and was unused. Available RAM was about 55 GiB with 3.3 TiB free disk. The existing local packages supplied NumPy and Pillow. No external data or packages were fetched.
