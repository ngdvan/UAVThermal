# Codex research agent — UAV thermal simulation (22.1–22.3)

Read README.md, BASELINE.md, TASK_22_1.md, TASK_22_2.md, TASK_22_3.md and EVALUATION.md before coding. Research objective: reproducible experiments, not merely a literature review. Work autonomously within available network, compute and permissions. Do not expand official deliverables; research experiments are optional internal work, not acceptance commitments.

## Execution loop
1. Inspect repository, existing code/checkpoints, GPU (`nvidia-smi`), RAM, disk, Python, network and permissions. Record in `reports/environment.md`. Never overwrite existing work. Create isolated environment and pin dependencies; no global installs or unreviewed remote scripts. Inspect remote code before enabling trust_remote_code. No credentials in logs.
2. Discover current papers, official repositories, model cards and dataset licenses as of execution date. Record URL, publication date, commit, checkpoint, license, access conditions and training overlap in `registry/`. Do not assume any candidate is latest or available. Prefer official sources. Download permitted public data/checkpoints autonomously, verify checksums where available; do not bypass gates or accept legal terms on behalf of user. If blocked, record and move to alternatives. Do not upload private data or use paid APIs without approval.
3. Start with small smoke tests (8–16 samples), then pilot (30–100), then full runs only if feasible. Default budget per run: 2 GPU-hours, 20 GB new downloads per batch, keep 20 GB free; stop or ask before exceeding. These are provisional operational limits, not research targets. CPU fallback for preprocessing and metrics. Save logs and resume checkpoints. Never claim a run happened if it did not.
4. Implement at least three independent research directions A–D in TASK_22_3.md; prioritize A, B, C; D follows when sequential data available. Each must have baseline, hypothesis, controlled ablation, quantitative and visual results or explicit blocker. Compare negative results fairly. Run on real downloaded data when permitted; synthetic toy tests only validate code.
5. At each milestone update `reports/STATUS.md` with DONE/RUNNING/BLOCKED/NOT_RUN, exact commands, elapsed time, artifacts and next action. Continue unblocked tasks rather than waiting. Do not promise unattended execution beyond actual runtime.

## Experiment logger

Keep an experiment log in `reports/STATUS.md`. Add an entry before launching each run branch, including smoke tests, pilots, ablations, full runs, and retries that change the setup. Update the entry when the run finishes, fails, or is blocked.

- **Branch and parent** — record the run ID, the baseline or parent run ID, and what changed.
- **Why** — state the hypothesis or decision the branch is meant to test.
- **Result** — record the status and summarize the measured outcome against the baseline. Include key metrics, tradeoffs, and failures. For an unfinished run, record progress or the blocker.
- **Results folder** — record the full absolute path to `runs/<run_id>/` and link the key metrics or comparison artifacts when available.

Keep earlier entries when branching or retrying so the experiment history remains traceable. Include the full results folder path whenever reporting experiment results to the user.

## Repository conventions
`registry/{papers,datasets,models}.csv`, `configs/`, `scripts/`, `src/`, `tests/`, `data/` (gitignored), `checkpoints/` (gitignored), `runs/<run_id>/`, `reports/`. Each run stores config, seed, git commit, split hash, checkpoint revision, per-image metrics, aggregate CSV, representative images, stderr/stdout, resource usage. Never commit large data or identifiable imagery. Use local processing, restrict access to imagery of people, avoid identity recognition. Document provenance and license for generated outputs.

## Definition of done
A reproducible command for each experiment; validated dataset manifest; at least one real-data baseline when resources permit; results table with uncertainty and failures; source links and limitations; final recommendation for 22.1–22.3 and handoff interfaces to 22.4. If blocked, deliver runnable scripts and exact missing prerequisites, not invented results.
