# Existing evidence — reproduce before extending
Source: bao-cao-1711.pdf, pp.2–15. All numbers below are reported, not independently reproduced.

MSRS aligned RGB/thermal street images: 517 nighttime train, 30 dev, 152 test; clean test 98 after removing 54 near-duplicate frames. Obtain exact manifests, preprocessing, checkpoints and metric code from group if available. Do not reconstruct a split and call it identical. Report reconstructed split separately. ThermalGen trained on MSRS; audit overlap for all checkpoints.

TherA (reported CVPR 2026) + dark latent initialization (mean latent from ~10 training night images), LLaVA-1.5 per-image thermal description instead of fixed NIGHT palette, UNet attention LoRA rank 16, LR 2e-4, 4000 steps, batch 1×4, ~80 min RTX 5060 Ti 8 GB (reported). Image metric plateau ~2000 steps; select on dev, not test. Dark initialization hypothesis: residual signal at terminal training noise (~7% per report) causes train/inference mismatch; verify scheduler math and isolate from simple brightness calibration. Report notes 3.4–4× excessive brightness; not physical temperature.

| Metric | TherA | Final | ThermalGen |
|---|---:|---:|---:|
| Pearson | .07 | .50 | .55 |
| Hot region retention | .38 | .61 | .55 |
| False hot regions/image | 6.9 | 3.6 | 3.5 |
| DISTS | .365 | .226 | .201 |
| PSNR dB | 10.5 | 23.4 | 25.9 |
| Person recall (thermal region, not detector) | .27 | .67 | .49 |
| Vehicle recall | .44 | .54 | .62 |

Fusion previously tested: guided filtering and gating, small edge gains at expense of hot regions, no substantive improvement. Do not repeat blindly; only revisit with new hypothesis and control. Day-only training reduced Pearson by .147 in reported ablation; rank/LR changes often within seed variation. Vehicle sample count 34; uncertainty high. Report p.14 edge leakage .14/.15/.11, lost edges .48/.31/.42; RGB structural similarity .21/−.02/.02 is a different metric, not zero leakage. Report p.15 recommends fusion, detector evaluation, temporal consistency and LLVIP/KAIST/FLIR.
