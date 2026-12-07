# Phase 8 Paired Ablations (3 Seeds)

| Axis | Env | Variant A | Variant B | A Return | B Return | Paired Delta Return (B - A) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| (a) dense vs sparse reward | QuadHoverEnv | dense | sparse | -24.46 | +8.61 | +33.07 |
| (b) domain randomization on/off | QuadHoverEnv | dr_on | dr_off | -26.74 | -19.90 | +6.84 |
| (c) observation noise level | WalkerEnv | noise_0.0 | noise_0.03 | -0.02 | -0.02 | +0.00 |
| (d) action smoothness penalty | WalkerEnv | smooth_0.0 | smooth_0.05 | -0.02 | +0.28 | +0.30 |
| (e) frame-skip / control freq | QuadHoverEnv | skip_3 | skip_10 | -30.24 | -6.92 | +23.32 |
| (f) train vs OOD distribution | QuadHoverEnv | train_split | ood_split | -26.83 | -26.74 | +0.09 |
