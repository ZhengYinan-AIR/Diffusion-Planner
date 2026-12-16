# Closed-Loop Study: Dynamics Classifier Guidance & Soft-Gated Temporal Ensembling

> Extended from [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> All experiments use the official public checkpoint (`model.pth` / `args.json`) and public nuPlan `test14-hard` data on a single-GPU Ray evaluation pipeline.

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

### 2.2 Scaled 4-Arm Ablation (N=56, Covering All 14 Hard Scenario Types)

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

### 2.3 Full `test14-hard` Benchmark (N=272/272, 100% Coverage)

To eliminate small-sample variance and verify generalization across the complete `test14-hard` split (272 unique scenarios across all 14 hard scenario types), we evaluated `baseline` vs. `te_soft_gate (h=3, d=0.8, k=3.0)` via 4 disjoint 68-scenario batches aggregated with [`aggregate_chunked_272.py`](../aggregate_chunked_272.py).

#### Aggregator Metrics (Official nuPlan Macro-Average across 14 Types & Micro-Average across 272 Scenarios)

| Metric | `baseline` (Macro) | **`te_soft_gate` (Macro)** | `baseline` (Micro) | **`te_soft_gate` (Micro)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.7617 | **0.7628 (+0.11%)** | 0.7575 | **0.7582 (+0.07%)** |
| **`ego_is_comfortable`** | 0.9113 | **0.9268 (+1.55%)** | 0.9118 | **0.9265 (+1.47%)** |
| **`no_ego_at_fault_collisions`** | 0.8785 | **0.8839 (+0.54%)** | 0.8768 | **0.8824 (+0.56%)** |
| **`ego_is_making_progress`** | 0.9815 | **0.9851 (+0.36%)** | 0.9816 | **0.9853 (+0.37%)** |
| **`time_to_collision_within_bound`** | 0.7833 | **0.7839 (+0.06%)** | 0.7794 | **0.7794 (+0.00%)** |
| **`speed_limit_compliance`** | 0.9654 | **0.9658 (+0.04%)** | 0.9644 | **0.9648 (+0.04%)** |
| `driving_direction_compliance` | 0.9893 | 0.9893 | 0.9890 | 0.9890 |
| `ego_progress_along_expert_route` | 0.8987 | 0.8976 | 0.8975 | 0.8964 |
| `drivable_area_compliance` | 0.9571 | 0.9536 (-0.35%) | 0.9559 | 0.9522 (-0.37%) |

#### Continuous Dynamics Across All 272 Scenarios (Lower is Smoother)

| Dynamics Metric | `baseline` (N=272) | **`te_soft_gate` (N=272)** | Delta |
| :--- | :---: | :---: | :---: |
| `jerk_absmax_mean` (m/s³) | 1.3824 | **1.3776** | `-0.35%` |
| `lon_jerk_absmax_mean` (m/s³) | 1.6561 | **1.6461** | `-0.60%` |
| `lon_acc_absmax_mean` (m/s²) | 1.5665 | **1.5609** | `-0.36%` |
| `lon_acc_p95_mean` (m/s²) | 1.3285 | **1.3254** | `-0.23%` |
| `yaw_acc_absmax_mean` (rad/s²) | 0.1168 | **0.1163** | `-0.43%` |
| `yaw_acc_p95_mean` (rad/s²) | 0.0880 | **0.0868** | `-1.36%` |
| `yaw_rate_absmax_mean` (rad/s) | 0.1732 | **0.1721** | `-0.64%` |
| `yaw_rate_p95_mean` (rad/s) | 0.1632 | **0.1624** | `-0.49%` |

#### Full 14-Scenario-Type Breakdown (N=272, Format: `Score (Comfort)`)

| Scenario Type | N | `baseline` | **`te_soft_gate`** | Delta Score |
| :--- | :---: | :---: | :---: | :---: |
| `high_lateral_acceleration` | 20 | 0.578 (c=0.90) | **0.619 (c=0.95)** | **+0.041** |
| `behind_long_vehicle` | 17 | 0.911 (c=0.94) | **0.929 (c=0.94)** | **+0.018** |
| `low_magnitude_speed` | 20 | 0.507 (c=0.95) | **0.523 (c=0.95)** | **+0.016** |
| `following_lane_with_lead` | 15 | 0.903 (c=0.87) | **0.911 (c=0.93)** | **+0.008** |
| `high_magnitude_speed` | 20 | 0.875 (c=0.75) | **0.882 (c=0.80)** | **+0.007** |
| `near_multiple_vehicles` | 20 | 0.668 (c=0.95) | **0.673 (c=1.00)** | **+0.005** |
| `starting_straight_traffic_light_intersection_traversal` | 20 | 0.886 (c=0.90) | 0.886 (c=0.90) | 0.000 |
| `stationary_in_traffic` | 20 | 0.977 (c=0.95) | 0.977 (c=0.95) | 0.000 |
| `stopping_with_lead` | 20 | 0.991 (c=1.00) | 0.991 (c=1.00) | 0.000 |
| `starting_left_turn` | 20 | 0.657 (c=0.95) | 0.656 (c=0.95) | -0.001 |
| `waiting_for_pedestrian_to_cross` | 20 | 0.782 (c=0.95) | 0.781 (c=0.95) | -0.001 |
| `traversing_pickup_dropoff` | 20 | 0.594 (c=1.00) | 0.582 (c=1.00) | -0.012 |
| `starting_right_turn` | 20 | 0.688 (c=0.85) | 0.672 (c=0.85) | -0.016 |
| `changing_lane` | 20 | 0.648 (c=0.80) | 0.597 (c=0.80) | -0.051 |

## 3. Summary Conclusions & Failure-Mode Analysis

1. **Full-Split Validation (`N=272/272`)**: Across the complete `test14-hard` benchmark, `te_soft_gate` achieves **+1.55% comfort** (`0.9113 → 0.9268` Macro), **+0.54% collision avoidance** (`0.8785 → 0.8839` Macro), **+0.36% progress**, and **+0.11% overall PDMS** (`0.7617 → 0.7628` Macro), while **strictly reducing all 8 peak/p95 continuous dynamics metrics** (`jerk`, `lon_jerk`, `lon_acc`, `yaw_acc`, `yaw_rate`) at zero additional training cost.
2. **Where Soft Gating Wins Most**: Dynamics-intensive and multi-agent interactive types gain substantially — `high_lateral_acceleration` (`+4.1%` score, `+5.0%` comfort), `behind_long_vehicle` (`+1.8%`), `low_magnitude_speed` (`+1.6%`), `following_lane_with_lead` (`+6.0%` comfort), and `near_multiple_vehicles` (`100%` comfort).
3. **Identified Failure Mode & Future Work**: On the full 20-scenario `changing_lane` subset, a fixed spatial sensitivity $k=3.0$ shows a `-0.051` regression (contributing to 1 additional drivable-area violation out of 272 scenarios: `0.9571 → 0.9536`). During aggressive lane changes with multi-modal target lanes, small-divergence ($0.3\text{--}0.5\text{ m}$) historical plans straddling the lane boundary are still partially blended, slightly delaying lateral commitment. A natural next step is **maneuver-aware / lateral-velocity-conditioned gating** (scaling $k$ proportionally with predicted lateral velocity or steering rate).
