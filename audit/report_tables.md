# Audit-Generated Report Tables

## 1. Observation-Only Expert Sweep (500 Seeds x 5 Difficulties = 10,000 Episodes)

| Environment | Difficulty | Episodes | Success Rate | 95% Wilson CI | Mean Score | Mean Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ArmPickPlaceEnv | 1 | 500 | 1.000 | [0.992, 1.000] | 0.983 | 0.00 |
| ArmPickPlaceEnv | 2 | 500 | 1.000 | [0.992, 1.000] | 0.980 | 0.00 |
| ArmPickPlaceEnv | 3 | 500 | 0.962 | [0.941, 0.976] | 0.943 | 0.00 |
| ArmPickPlaceEnv | 4 | 500 | 0.842 | [0.807, 0.871] | 0.840 | 0.00 |
| ArmPickPlaceEnv | 5 | 500 | 0.738 | [0.698, 0.775] | 0.755 | 0.00 |
| PegInsertEnv | 1 | 500 | 1.000 | [0.992, 1.000] | 0.986 | 0.00 |
| PegInsertEnv | 2 | 500 | 0.888 | [0.857, 0.913] | 0.928 | 0.00 |
| PegInsertEnv | 3 | 500 | 0.504 | [0.460, 0.548] | 0.764 | 0.00 |
| PegInsertEnv | 4 | 500 | 0.174 | [0.143, 0.210] | 0.528 | 0.00 |
| PegInsertEnv | 5 | 500 | 0.000 | [0.000, 0.008] | 0.300 | 0.01 |
| WalkerEnv | 1 | 500 | 1.000 | [0.992, 1.000] | 0.776 | 0.00 |
| WalkerEnv | 2 | 500 | 0.996 | [0.986, 0.999] | 0.702 | 0.00 |
| WalkerEnv | 3 | 500 | 0.988 | [0.974, 0.994] | 0.629 | 0.00 |
| WalkerEnv | 4 | 500 | 0.918 | [0.891, 0.939] | 0.536 | 0.00 |
| WalkerEnv | 5 | 500 | 0.704 | [0.663, 0.742] | 0.443 | 0.01 |
| QuadHoverEnv | 1 | 500 | 1.000 | [0.992, 1.000] | 0.827 | 0.00 |
| QuadHoverEnv | 2 | 500 | 1.000 | [0.992, 1.000] | 0.760 | 0.00 |
| QuadHoverEnv | 3 | 500 | 0.984 | [0.969, 0.992] | 0.690 | 0.00 |
| QuadHoverEnv | 4 | 500 | 0.580 | [0.536, 0.622] | 0.557 | 0.00 |
| QuadHoverEnv | 5 | 500 | 0.192 | [0.160, 0.229] | 0.466 | 0.00 |

## 2. Phase 6 Baselines (TEST Split)
# Phase 6 Baseline Summary (TEST Split, Mean Across Difficulties 1-5)

| Environment | Policy | Privileged? | Success Rate | Score | Do-Nothing Score | Delta vs Do-Nothing | Violation Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ArmPickPlaceEnv | do_nothing | No | 0.000 | 0.243 | 0.243 | +0.000 | 0.000 |
| ArmPickPlaceEnv | random | No | 0.000 | 0.244 | 0.243 | +0.001 | 0.000 |
| ArmPickPlaceEnv | arm_scripted_expert | No | 0.850 | 0.856 | 0.243 | +0.613 | 0.000 |
| ArmPickPlaceEnv | ppo_baseline | No | 0.000 | 0.243 | 0.243 | -0.000 | 0.000 |
| ArmPickPlaceEnv | sac_baseline | No | 0.000 | 0.243 | 0.243 | +0.000 | 0.000 |
| PegInsertEnv | do_nothing | No | 0.000 | 0.067 | 0.067 | +0.000 | 0.000 |
| PegInsertEnv | random | No | 0.000 | 0.064 | 0.067 | -0.003 | 0.000 |
| PegInsertEnv | peg_compliant_expert | No | 0.500 | 0.662 | 0.067 | +0.594 | 0.000 |
| PegInsertEnv | ppo_baseline | No | 0.000 | 0.066 | 0.067 | -0.001 | 0.000 |
| PegInsertEnv | sac_baseline | No | 0.000 | 0.067 | 0.067 | +0.000 | 0.000 |
| WalkerEnv | do_nothing | No | 0.000 | 0.000 | 0.000 | +0.000 | 1.000 |
| WalkerEnv | random | No | 0.000 | 0.009 | 0.000 | +0.009 | 1.000 |
| WalkerEnv | walker_stand_baseline | No | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| WalkerEnv | walker_gait_expert | No | 0.900 | 0.618 | 0.000 | +0.618 | 0.000 |
| WalkerEnv | ppo_baseline | No | 0.000 | 0.000 | 0.000 | +0.000 | 1.000 |
| WalkerEnv | sac_baseline | No | 0.000 | 0.000 | 0.000 | +0.000 | 1.000 |
| QuadHoverEnv | do_nothing | No | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| QuadHoverEnv | random | No | 0.000 | 0.000 | 0.000 | +0.000 | 1.000 |
| QuadHoverEnv | quad_pid_expert | No | 0.850 | 0.674 | 0.000 | +0.674 | 0.000 |
| QuadHoverEnv | ppo_baseline | No | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| QuadHoverEnv | sac_baseline | No | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |


## 3. Phase 7 Curriculum Training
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


## 4. Phase 8 Paired Ablations (3 Seeds)
# Phase 8 Paired Ablations (3 Seeds)

| Axis | Env | Variant A | Variant B | A Return | B Return | Paired Delta Return (B - A) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| (a) dense vs sparse reward | QuadHoverEnv | dense | sparse | -24.46 | +8.61 | +33.07 |
| (b) domain randomization on/off | QuadHoverEnv | dr_on | dr_off | -26.74 | -19.90 | +6.84 |
| (c) observation noise level | WalkerEnv | noise_0.0 | noise_0.03 | -0.02 | -0.02 | +0.00 |
| (d) action smoothness penalty | WalkerEnv | smooth_0.0 | smooth_0.05 | -0.02 | +0.28 | +0.30 |
| (e) frame-skip / control freq | QuadHoverEnv | skip_3 | skip_10 | -30.24 | -6.92 | +23.32 |
| (f) train vs OOD distribution | QuadHoverEnv | train_split | ood_split | -26.83 | -26.74 | +0.09 |


## 5. Performance (10,000 Episodes) & Validation Summary
- **10,000-episode single-process throughput:** 787.5 steps/s (100000 steps in 126.99 s)
- **Step latency (mean / p95 / p99):** 901.2 / 1955.8 / 5179.4 us
- **Memory (RSS start -> end):** 76.4 MiB -> 76.4 MiB
- **20 randomized-order pytest runs:** all_passed=True (n=20)
- **Mutation testing (`classify_peg_state` + `PegInsertScorer`):** 238 killed / 23 survived (0 logic, 23 equivalent) of 261 checked mutants
- **Exploit audit counts on Phase 7 checkpoints:** {'joint_limit_violation': 3, 'contact_instability': 2}
