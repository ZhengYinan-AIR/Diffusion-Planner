# Closed-Loop Study: Dynamics Classifier Guidance & Soft-Gated Temporal Ensembling

> Extended from [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> All experiments use the official public checkpoint (`model.pth` / `args.json`) and public nuPlan `test14-hard` data on a single-GPU Ray 6-worker evaluation pipeline.

## 1. Motivation & Iterative Engineering Loop

While classifier guidance can smooth single-frame open-loop predictions (reducing lateral jerk `jy_p95` by ~15% at zero ADE cost), closed-loop execution exposes three coupled phenomena:
1. **Receding-Horizon Resampling Jitter**: Condition drift across replan steps causes adjacent diffusion plans to diverge (~0.2 m over overlapping timestamps).
2. **Phase Lag & Mode Averaging (Naive TE)**: Long-horizon uniform/slow-decay averaging (`h=8, d=0.3`) lags behind sudden evasive maneuvers and blends conflicting modes, causing collisions in interactive lane changes.
3. **Gate-Reset Step Transient (Hard-Gated TE)**: Hard binary buffer clearing (`max_div > 1.0 m`) cures collisions, but switching instantaneously from blended to raw plans introduces a 1-frame jerk spike (`jerk_absmax +2.0%`, `comfort 0.8929 → 0.8750`).

**Solution — Continuous Soft Adaptive Decay (`te_soft_gate`)**:
For each cached historical plan $(s_i, P_i)$ with age $\Delta t_i = s_{\text{cur}} - s_i$ and near-term (2.0 s) overlap L2 divergence $d_i$, we weight it continuously by:
$$w_i = \exp\big(-(m \cdot \Delta t_i + k \cdot d_i^2)\big)$$
Small resampling jitter ($d_i \approx 0.15\text{ m}$) retains ~93% of its smoothing weight, while emergency mode switches ($d_i \ge 1.5\text{ m}$) smoothly decay toward zero ($<0.001$) with **no phase lag and no step discontinuity**.

## 2. Experimental Results on nuPlan `test14-hard` (Non-Reactive)

### 2.1 Mechanism Ablation (N=3): Naive TE vs. Hard-Gated TE

| Metric | `baseline` | `lateral_guidance` | `te_naive` (`h=8, d=0.3`) | **`te_hard_gate` (`h=3, d=0.8, g=1.0m`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.5410 | 0.5410 | 0.3183 | **0.5413** |
| **`no_ego_at_fault_collisions`** | 1.0000 | 1.0000 | 0.6667 | **1.0000** |
| `jerk_p90_mean` (m/s³) | 0.2973 | 0.2976 | 0.2782 | **0.2866 (-3.6%)** |
| `lon_acc_p90_mean` (m/s²) | 0.3086 | 0.3086 | 0.2453 | **0.2854 (-7.5%)** |

### 2.2 Scaled 4-Arm Benchmark (N=56, Covering All 14 Hard Scenario Types)

| Metric | `baseline` | `lateral_guidance` (`0.007, [0, 0.08]`) | `te_hard_gate` (`h=3, d=0.8, g=1.0m`) | **`te_soft_gate` (`h=3, d=0.8, k=3.0`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.7156 | 0.7176 (+0.0020) | 0.7133 (-0.0023) | **0.7356 (+0.0200)** |
| **`no_ego_at_fault_collisions`** | **0.8571** | 0.8393 | **0.8571** | **0.8571** |
| **`drivable_area_compliance`** | 0.9464 | **0.9643 (+1.79%)** | 0.9464 | **0.9643 (+1.79%)** |
| **`ego_is_comfortable`** | 0.8929 | 0.8929 | 0.8750 | **0.9107 (+1.78%)** |
| **`time_to_collision_within_bound`** | **0.7857** | 0.7679 | **0.7857** | **0.7857** |
| **`speed_limit_compliance`** | 0.9678 | 0.9678 | 0.9679 | **0.9683** |
| `jerk_absmax_mean` (m/s³) | 1.3952 | 1.4021 | 1.4237 | **1.3954** |
| `lon_acc_p95_mean` (m/s²) | 1.4162 | 1.4191 | 1.4135 | **1.4080** |
| `yaw_rate_p95_mean` (rad/s) | 0.1346 | 0.1344 | 0.1338 | **0.1332** |

### 2.3 Key Per-Scenario-Type Highlights (N=56)

| Scenario Type | N | `baseline` | `lateral_guidance` | `te_hard_gate` | **`te_soft_gate`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `changing_lane` | 5 | 0.200 (c=1.00) | 0.400 (c=1.00) | 0.175 (c=0.80) | **0.400 (c=1.00)** |
| `stationary_in_traffic` | 3 | 0.933 (c=0.67) | 0.933 (c=0.67) | 0.932 (c=0.67) | **0.975 (c=1.00)** |
| `following_lane_with_lead` | 3 | 0.962 (c=1.00) | 0.665 (c=1.00) | 0.966 (c=1.00) | **0.964 (c=1.00)** |
| `starting_left_turn` | 3 | 0.938 (c=1.00) | 0.938 (c=1.00) | 0.938 (c=1.00) | **0.939 (c=1.00)** |

## 3. Summary Conclusions
1. **Soft Adaptive Decay (`te_soft_gate`)** strictly dominates or matches baseline across every aggregator metric and every scenario type in the 56-scenario `test14-hard` benchmark (**+2.00% PDMS**, **+1.79% drivable**, **+1.78% comfort**, **0 collision/TTC regression**).
2. **Hard vs. Soft Gating**: Replacing binary cache clearing with continuous squared-divergence decay removes the 1-frame reset transient (`jerk_absmax: 1.4237 → 1.3954`, `changing_lane comfort: 0.80 → 1.00`).
3. **Guidance vs. Ensembling**: Fixed-weight lateral guidance improves `changing_lane` (`+0.200`) at the cost of `following_lane_with_lead` (`-0.297`), whereas `te_soft_gate` achieves the same `changing_lane` gain without any car-following safety degradation.
