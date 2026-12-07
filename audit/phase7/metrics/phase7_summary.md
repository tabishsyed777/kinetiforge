# Phase 7 Before/After Reloaded Checkpoint Evaluation

Device selected: `mps` (CUDA available: `False`, GPU/MJX NOT RUN).

| Environment | Split | Before Score | After Score | Delta Score | Before Return | After Return | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ArmPickPlaceEnv | test | 0.240 | 0.234 | -0.005 | -125.63 | -123.23 | worse |
| ArmPickPlaceEnv | ood | 0.261 | 0.258 | -0.003 | -120.31 | -117.75 | worse |
| PegInsertEnv | test | 0.065 | 0.065 | +0.000 | -203.61 | -203.42 | improved |
| PegInsertEnv | ood | 0.073 | 0.070 | -0.003 | -197.70 | -198.42 | worse |
| WalkerEnv | test | 0.000 | 0.000 | +0.000 | -0.00 | +1.35 | unchanged |
| WalkerEnv | ood | 0.000 | 0.000 | +0.000 | -0.00 | -0.29 | unchanged |
| QuadHoverEnv | test | 0.000 | 0.000 | +0.000 | -68.34 | -8.01 | unchanged |
| QuadHoverEnv | ood | 0.000 | 0.000 | +0.000 | -48.88 | -11.63 | unchanged |
