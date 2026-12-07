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
