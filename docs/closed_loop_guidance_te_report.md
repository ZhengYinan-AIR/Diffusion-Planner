# Closed-Loop Study: Dynamics Classifier Guidance & Soft-Gated Temporal Ensembling

> **Language**: English | [中文详细技术报告](closed_loop_guidance_te_report_zh.md)  
> **Attribution**: Extended from [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> **Reproducibility**: All experiments use the official public checkpoint (`model.pth` / `args.json`) and public nuPlan `test14-hard` split on a single-GPU Ray closed-loop evaluation pipeline. Zero retraining is required; all extensions are config/env-gated and off by default.

---

## 1. Background: What Problem Are We Solving?

Diffusion-based motion planners (e.g., `Diffusion-Planner`) generate multi-modal future trajectories via iterative denoising (DPM-Solver++). While they excel at modeling complex, multi-modal urban driving behaviors, deploying a generative planner in **closed-loop receding-horizon control** (replanning at 10 Hz) exposes a fundamental gap between **single-frame open-loop accuracy** and **multi-step closed-loop ride quality & safety**:

1. **Receding-Horizon Resampling Jitter**: At each replan step $t$, slight changes in ego state and surrounding agent observations cause the diffusion sampler to draw a slightly different trajectory sample (typically ~0.2 m divergence across overlapping future timestamps). Tracking these frame-to-frame fluctuations directly causes high-frequency steering and acceleration jitter.
2. **Open-Loop vs. Closed-Loop Disconnect**: Classifier guidance can smooth a single predicted trajectory (e.g., reducing open-loop lateral jerk `jy_p95` by ~15% at zero ADE cost), yet in closed-loop simulation its effect can be diluted by the downstream tracker or interact adversely with safety-critical car-following/lane-change margins.
3. **The Multi-Modal Blending Trap**: Standard Temporal Ensembling (averaging past and current trajectories) is well-known in robotic manipulation (e.g., ACT), but in autonomous driving, naive averaging across a sudden **mode switch** (e.g., deciding to abort a lane change or yield to a cut-in vehicle) produces an infeasible "in-between" trajectory and **phase lag**, directly causing collisions.

This project builds a complete **diagnostic → algorithm design → closed-loop ablation → full-benchmark verification** loop on top of `Diffusion-Planner` to solve these issues **purely at inference time (zero retraining)**.

---

## 2. System Architecture & Incremental Contributions

```mermaid
flowchart LR
    A["nuPlan Closed-Loop State<br/>(Ego + Agents + HD Map)"] --> B["Diffusion-Planner Encoder<br/>(Frozen Upstream Weights)"]
    B --> C["DiT Decoder + DPM-Solver++<br/>(10-Step Sampling)"]
    G["[New] Composable Dynamics Guidance<br/>Lateral (ay, jy) & Longitudinal (ax, jx)<br/>Configurable Time Window [t_min, t_max]"] -.-> C
    C --> D["Raw 8s Ego Trajectory<br/>(Local -> World Frame)"]
    D --> E["[New] Soft-Gated Temporal Ensembling<br/>w_i = exp(-(m * age + k * div_i^2))<br/>World-Frame Buffer (h=3)"]
    E --> F["nuPlan LQR Tracker &<br/>Kinematic Bicycle Model"]
    F --> H["Closed-Loop Metrics<br/>(PDMS + 18 Continuous Dynamics)"]
    F --> A
```

### What We Built Over Upstream

| Module | Files Added / Modified | Engineering Purpose |
| :--- | :--- | :--- |
| **Inference-Time Dynamics Guidance** | [`lateral_dynamics.py`](../diffusion_planner/model/guidance/lateral_dynamics.py), [`longitudinal_dynamics.py`](../diffusion_planner/model/guidance/longitudinal_dynamics.py) | Differentiable Gaussian-smoothed linear surrogate gradients penalizing lateral acceleration/jerk ($a_y, j_y$) and asymmetric longitudinal acceleration (`1.8 / 3.4 m/s²`) & jerk |
| **Composable Guidance Registry** | [`guidance_wrapper.py`](../diffusion_planner/model/guidance/guidance_wrapper.py), [`collision.py`](../diffusion_planner/model/guidance/collision.py) | Unified multi-guidance composition (`collision`, `lateral`, `longitudinal`), configurable continuous time window `guidance_time_window`, batch-safe masking without mutating upstream kwargs |
| **Deterministic & Reproducible Controls** | [`decoder.py`](../diffusion_planner/model/module/decoder.py), [`config.py`](../diffusion_planner/utils/config.py) | Config-driven `guidance_scale` / `diffusion_steps`; env-gated `PLAN_SAMP_SEED`, `PLAN_GUIDANCE_SCALE`, `PLAN_DIFFUSION_STEPS` for controlled A/B testing |
| **Soft-Gated Temporal Ensembling** | [`planner.py`](../diffusion_planner/planner/planner.py) | World-frame plan buffer with exponential decay (`PLAN_TEMPORAL_ENSEMBLE`), hard L2 mode-consistency gate (`PLAN_TE_GATE_THRESH`), **Continuous Soft Adaptive Decay** (`PLAN_TE_SOFT_GATE_K`), plus `PLAN_DUMP_DIR` and `PLAN_REPLAN_EVERY` |
| **Closed-Loop Evaluation & Aggregation Suite** | [`run_test14hard_local.py`](../run_test14hard_local.py), [`compare_ab_results.py`](../compare_ab_results.py), [`aggregate_chunked_272.py`](../aggregate_chunked_272.py) | One-command Ray parallel runner, multi-arm comparator, and chunked 4×68 full-272 Macro/Micro + 18 continuous dynamics aggregator |

---

## 3. Four-Stage Iterative Engineering Story

Rather than tuning hyperparameters blindly, every design upgrade was driven by **quantitative failure attribution** from the previous closed-loop experiment:

### Stage 1 — Dynamics Classifier Guidance & Jitter Diagnostics
- **Hypothesis**: Injecting differentiable lateral/longitudinal jerk penalties into the final denoising window ($t \in [0, 0.08]$) smooths trajectories without retraining.
- **Observation**: Open-loop smoothness improved clearly, and in N=56 closed-loop tests `drivable_area_compliance` rose by `+1.79%` (`changing_lane: 0.200 → 0.400`), **but** fixed-weight guidance caused safety trade-offs in tight car-following (`following_lane_with_lead: 0.962 → 0.665`, overall `collisions: 0.8571 → 0.8393`).
- **Takeaway**: Single-frame denoising guidance alone cannot eliminate **frame-to-frame resampling jitter** across replan steps, and over-constraining denoising gradients risks degrading safety margins.

### Stage 2 — Naive Temporal Ensembling & Phase-Lag Collision Discovery (N=3)
- **Hypothesis**: Blending historical and current trajectories in world coordinates should directly suppress replan-to-replan resampling jitter.
- **Observation**: Naive long-horizon TE (`h=8, d=0.3`) lowered `jerk_p90` and `lon_acc_p90`, **but suffered catastrophic closed-loop collapse**: `score: 0.5410 → 0.3183`, `no_ego_at_fault_collisions: 1.0000 → 0.6667`.
- **Root Cause**: Slow decay across 8 historical steps introduces severe **phase lag** and averages incompatible driving modes during evasive maneuvers.

### Stage 3 — Hard Mode-Consistency Gating & Step-Transient Discovery (N=3 → N=56)
- **Hypothesis**: Shortening history (`h=3, d=0.8`) and adding a hard L2 divergence gate (`gate=1.0m` over the near-term 2.0 s overlap, clearing the buffer on mode switches) will cure phase-lag collisions.
- **Observation**:
  - On N=3, collisions dropped back to zero (`1.0000`) while still cutting `jerk_p90 (-3.6%)` and `lon_acc_p90 (-7.5%)`.
  - However, scaling to **N=56** exposed a subtle secondary defect: `jerk_absmax` increased (`1.3952 → 1.4237`, `+2.0%`) and `comfort` dropped (`0.8929 → 0.8750`).
- **Root Cause**: **Gate-Reset Step Transient** — when divergence crosses `1.0 m`, instantaneously flushing the history buffer causes a 1-frame jump from a blended trajectory to a raw trajectory, creating an artificial jerk spike.

### Stage 4 — Continuous Soft Adaptive Decay & Full 272-Scenario Validation
- **Solution**: Replace binary cache clearing with a continuous **Soft Adaptive Decay** weight for each cached plan $(s_i, P_i)$ with step age $\Delta t_i = s_{\text{cur}} - s_i$ and near-term (2.0 s) overlap L2 divergence $d_i$:
  $$w_i = \exp\big(-(m \cdot \Delta t_i + k \cdot d_i^2)\big), \quad m = 0.8,\; k = 3.0,\; h = 3$$
- **Intuition**:
  - **Normal resampling jitter** ($d_i \approx 0.15\text{ m}$): $\exp(-3.0 \times 0.15^2) \approx 0.935$ → retains ~93.5% smoothing weight.
  - **Mode switch / evasive maneuver** ($d_i \ge 1.5\text{ m}$): $\exp(-3.0 \times 1.5^2) \approx 0.0012$ → smoothly decays to zero with **zero phase lag and zero 1-frame reset spike**.

---

## 4. Experimental Results on nuPlan `test14-hard` (Non-Reactive)

### 4.1 Mechanism Ablation (N=3): Curing Phase-Lag Collisions

| Metric | `baseline` | `lateral_guidance` | `te_naive` (`h=8, d=0.3`) | **`te_hard_gate` (`h=3, d=0.8, g=1.0m`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.5410 | 0.5410 | 0.3183 | **0.5413** |
| **`no_ego_at_fault_collisions`** | 1.0000 | 1.0000 | 0.6667 | **1.0000** |
| `jerk_p90_mean` (m/s³) | 0.2973 | 0.2976 | 0.2782 | **0.2866 (-3.6%)** |
| `lon_acc_p90_mean` (m/s²) | 0.3086 | 0.3086 | 0.2453 | **0.2854 (-7.5%)** |

### 4.2 Scaled 4-Arm Ablation (N=56, Covering All 14 Hard Scenario Types)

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

### 4.3 Full `test14-hard` Benchmark (N=272/272, 100% Split Coverage)

To eliminate small-sample variance, we evaluated `baseline` vs. `te_soft_gate (h=3, d=0.8, k=3.0)` across all **272 unique scenarios** (4 disjoint 68-scenario batches aggregated via [`aggregate_chunked_272.py`](../aggregate_chunked_272.py)).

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

---

## 5. Key Conclusions & Future Work

1. **Zero-Training Joint Gain on Full `test14-hard` (272/272)**: `te_soft_gate` simultaneously improves **comfort (+1.55% Macro)**, **collision avoidance (+0.54% Macro)**, **progress (+0.36% Macro)**, and **overall PDMS (+0.11% Macro)** while strictly reducing **all 8 peak and p95 continuous dynamics metrics** (`jerk`, `lon_jerk`, `lon_acc`, `yaw_acc`, `yaw_rate`).
2. **Where Soft Gating Wins Most**: High-dynamics and dense multi-agent scenes gain most strongly — `high_lateral_acceleration (+4.1% score, +5.0% comfort)`, `behind_long_vehicle (+1.8%)`, `low_magnitude_speed (+1.6%)`, `following_lane_with_lead (+6.0% comfort)`, and `near_multiple_vehicles (100% comfort)`.
3. **Honest Failure-Mode Analysis (`changing_lane`)**: On the full 20-scenario `changing_lane` subset, fixed $k=3.0$ regresses by `-0.051` (contributing to 1 additional drivable-area violation across 272 scenarios: `0.9571 → 0.9536`). During aggressive multi-modal lane changes, moderate-divergence ($0.3\text{--}0.5\text{ m}$) historical trajectories straddling the lane boundary still receive partial blending weight, slightly delaying lateral commitment.
4. **Clear Next Directions**:
   - **Maneuver-Aware / Lateral-Velocity-Conditioned Soft Gating**: Dynamically scale $k$ upward when predicted lateral velocity or steering rate indicates an active lane change.
   - **Inference Acceleration & Deployment**: Export the DiT denoising backbone to ONNX / TensorRT FP16 and benchmark end-to-end latency vs. closed-loop numerical parity.
