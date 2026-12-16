# Closed-Loop Study: From Open-Loop Dynamics Guidance & Layered Diagnostics to Continuous Soft-Gated Temporal Ensembling

> **Language**: English | [中文完整技术报告](closed_loop_guidance_te_report_zh.md)  
> **Attribution**: Extended from [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> **Reproducibility**: All experiments use the official public checkpoint (`model.pth` / `args.json`) and public nuPlan datasets (`mini` diagnostic phase + full 272-scenario `test14-hard` validation phase). Zero retraining is required; all extensions are config/env-gated and off by default.

---

## 1. Background & End-to-End 6-Phase Engineering Loop

Deploying a diffusion-based motion planner in **10 Hz closed-loop receding-horizon control** exposes a fundamental disconnect between **single-frame open-loop smoothness** and **multi-step closed-loop ride quality & safety**. Rather than blind hyperparameter tuning, every algorithmic upgrade in this repository was directly motivated by quantitative failure attribution from the previous stage:

```mermaid
flowchart TD
    S1["Phase 1: Open-Loop Dynamics Guidance Scan<br/>Gaussian-Smoothed Linear Surrogate Gradient<br/>last1 @ 0.007: jy_p95 -15.0%, ADE +0.09%"] --> S2
    S2["Phase 2: Closed-Loop Transfer Failure & 5-Way Diagnostics<br/>Strong Probe + Longitudinal Control + PLAN_DUMP_DIR<br/>+ PerfectTracking + Fixed Seed + Reduced Replan<br/>Root Cause: ~0.206m Plan-to-Plan Resampling Jitter"] --> S3
    S3["Phase 3: test14-hard Mechanism Ablation (N=3)<br/>Naive Temporal Ensembling (h=8, d=0.3)<br/>Fatal Flaw: Phase-Lag Collisions (1.0 -> 0.6667)"] --> S4
    S4["Phase 4: Hard Mode-Consistency Gate (N=3 -> N=56)<br/>Hard Gate (h=3, d=0.8, g=1.0m) cures collisions<br/>Secondary Flaw: 1-Frame Reset Spike (jerk_absmax +2.0%)"] --> S5
    S5["Phase 5: Continuous Soft Adaptive Decay (N=56 -> Full 272/272)<br/>w_i = exp(-(m*age + k*div_i^2)), k=3.0<br/>Full 272: Comfort +1.55%, Collisions +0.54%, 8/8 Dynamics Improved"] --> S6
    S6["Phase 6: Honest Failure-Mode Attribution & Future Work<br/>changing_lane (-0.051) -> Maneuver-Aware Gating + ONNX/TRT FP16"]
```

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

| Module | Files Added / Modified | Engineering Purpose |
| :--- | :--- | :--- |
| **Inference-Time Dynamics Guidance** | [`lateral_dynamics.py`](../diffusion_planner/model/guidance/lateral_dynamics.py), [`longitudinal_dynamics.py`](../diffusion_planner/model/guidance/longitudinal_dynamics.py) | Gaussian-smoothed linear surrogate gradient for lateral ($a_y, j_y$) and asymmetric longitudinal comfort penalties (`1.8 / 3.4 m/s²`) |
| **Composable Guidance Registry** | [`guidance_wrapper.py`](../diffusion_planner/model/guidance/guidance_wrapper.py), [`collision.py`](../diffusion_planner/model/guidance/collision.py) | Multi-guidance composition (`collision`, `lateral`, `longitudinal`), configurable continuous `guidance_time_window`, batch-safe masking |
| **Deterministic Inference Controls** | [`decoder.py`](../diffusion_planner/model/module/decoder.py), [`config.py`](../diffusion_planner/utils/config.py) | Config-driven `guidance_scale` / `diffusion_steps`; env-gated `PLAN_SAMP_SEED`, `PLAN_GUIDANCE_SCALE`, `PLAN_DIFFUSION_STEPS` |
| **Diagnostics & Soft-Gated TE** | [`planner.py`](../diffusion_planner/planner/planner.py) | `PLAN_DUMP_DIR`, `PLAN_REPLAN_EVERY`, world-frame exponential-decay TE, hard L2 gate (`PLAN_TE_GATE_THRESH`), and **Continuous Soft Adaptive Decay** (`PLAN_TE_SOFT_GATE_K`) |
| **Closed-Loop Eval & Chunked Aggregator** | [`run_test14hard_local.py`](../run_test14hard_local.py), [`compare_ab_results.py`](../compare_ab_results.py), [`aggregate_chunked_272.py`](../aggregate_chunked_272.py) | Ray parallel closed-loop runner, multi-arm comparator, and chunked 4×68 full-272 Macro/Micro + 18 continuous dynamics aggregator |

---

## 3. Detailed 6-Phase Iterative Investigation

### Phase 1 — Open-Loop Lateral Guidance & Scale × Time-Window Scan
Raw jerk backpropagation through the denoising network's Jacobian amplifies high-frequency noise (blowing jerk from 18 to 100+). We therefore compute the gradient of $\overline{a_y^2} + 2\overline{j_y^2}$, apply temporal Gaussian smoothing ($\sigma=1.5$, radius=4), and inject a detached linear surrogate energy $E = -s \sum (\text{detach}(g_s) \cdot y)$.

Open-loop scan on 10 nuPlan `mini` scenarios (baseline: `ADE@8s=1.4389, FDE@8s=2.8655, ay_p95=1.6487, jy_p95=18.2459`):

| Time Window | `scale` | `ADE@8s` | `FDE@8s` | `ay_p95` | `jy_p95` | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `last1 [0, 0.08]` | 0.003 | 1.4395 | 2.8651 | 1.5840 | 15.7689 | ADE +0.04%, `jy_p95` **-13.6%** |
| **`last1 [0, 0.08]`** | **0.007** | **1.4402** | **2.8642** | **1.6609** | **15.5006** | **Pareto optimum: ADE +0.09%, `jy_p95` -15.0% (9/10 win)** |
| `last1 [0, 0.08]` | 0.010 | 1.4408 | 2.8634 | 1.7578 | 17.4691 | Past knee; jerk rebounds |
| `last1 [0, 0.08]` | 0.030 | 1.4433 | 2.8530 | 3.3446 | 45.9099 | Over-guidance collapse |
| `full` | 0.010 | 1.2644 | 1.9877 | 1.6540 | 19.9263 | ADE -12.1%, but `jy_p95` +9.2% (tracking vs. comfort trade-off) |
| `full` | 0.030 | 35.1374 | 42.8756 | 5.7335 | 101.7644 | Complete divergence |

### Phase 2 — Closed-Loop Transfer Failure & 5-Way Controlled Diagnostics
Deploying the open-loop optimum (`last1 @ 0.007`) to nuPlan `mini` closed-loop produced **zero comfort improvement** (`easy N=5` saturated at 1.0; `high_lateral_acceleration N=10` had identical PDMS `0.971`, comfort `0.9`, and execution `jerk_p90` slightly worsened by `+0.39%`). Five controlled experiments isolated the root cause:

1. **Strong Guidance Probe (`scale=0.1, full`)**: Confirmed the guidance hook was active (`yaw_rate_max -86%`, `yaw_acc_max -64%`), yet triggered longitudinal instability (`lon_acc_max 1.14 → 10.87`, `PDMS 0.996 → 0.000`) while `lat_acc_max` stayed identical (`2.326`) because road curvature dictates the lateral peak.
2. **Longitudinal Comfort Guidance (`longitudinal_dynamics.py`)**: The sole failing comfort case (`5c84a4d0e70d5a76`) violated longitudinal acceleration (`2.907 > 2.40`). Asymmetric longitudinal guidance (`1.8 / 3.4 m/s²`) was inert at low scale (`2.907 → 3.086`) and catastrophic at high scale (`0.03`: `lon_acc 6.325`, `progress 0.217`).
3. **Plan-Layer Isolation (`PLAN_DUMP_DIR`)**: Dumping 149 raw 8s feedforward plans revealed that **each individual plan was already comfortable** (mid-horizon median `lat ~1.05`, `lon ~0.32 m/s²`), whereas LQR execution amplified longitudinal peaks 7–9× (`2.89–3.03 m/s²`).
4. **Controller Removal (`PerfectTrackingController`) & Jitter Measurement**: Removing LQR caused **catastrophic collapse** (`lon_acc_max 15.49`, `lon_jerk_max 17.86`, collision). Aligning 11,544 overlapping timestamps in world coordinates exposed **~0.206 m median (0.872 m p90) plan-to-plan world-position divergence** (= ~2.06 m/s velocity jitter) between adjacent replans. **Conclusion**: LQR acts as a *noise filter*, not an amplifier; single-frame guidance cannot remove frame-to-frame resampling jitter.
5. **Fixed Noise Seed (`PLAN_SAMP_SEED`) vs. Reduced Replan Frequency (`PLAN_REPLAN_EVERY`)**:
   - Fixing the initial noise seed (`12345`) had **zero effect** (`lon_acc_max 15.49 → 15.45`), proving jitter stems from **receding-horizon condition drift**, not random noise.
   - Replanning every 1.0 s (`N=10`) reduced catastrophic acceleration 4–12× and eliminated collisions (`lon_acc 15.45 → 4.04`, `lon_jerk 17.87 → 1.50`), but `N=20` rebounded (`5.00`) due to stale-plan drift.
   - **Architectural Takeaway**: Move to **world-frame temporal ensembling** (fresh receding horizon at every step + weighted overlap blending) evaluated on **`test14-hard`** with **continuous dynamics metrics**.

### Phase 3 — Mechanism Ablation on `test14-hard` (N=3): Curing Phase-Lag Collisions

| Metric | `baseline` | `lateral_guidance` | `te_naive` (`h=8, d=0.3`) | **`te_hard_gate` (`h=3, d=0.8, g=1.0m`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.5410 | 0.5410 | 0.3183 | **0.5413** |
| **`no_ego_at_fault_collisions`** | 1.0000 | 1.0000 | 0.6667 | **1.0000** |
| `jerk_p90_mean` (m/s³) | 0.2973 | 0.2976 | 0.2782 | **0.2866 (-3.6%)** |
| `lon_acc_p90_mean` (m/s²) | 0.3086 | 0.3086 | 0.2453 | **0.2854 (-7.5%)** |

Naive long-horizon TE (`h=8, d=0.3`) suffers severe **phase lag and multi-modal averaging**, causing collisions (`1.0000 → 0.6667`). Adding a hard L2 divergence gate (`h=3, d=0.8, g=1.0m`) cures collisions immediately.

### Phase 4 & Phase 5 — From Hard-Gate Reset Spikes to Continuous Soft Adaptive Decay (N=56 → Full 272/272)

Scaling `te_hard_gate` to **N=56** exposed a secondary defect: binary buffer clearing creates a 1-frame step transient (`jerk_absmax: 1.3952 → 1.4237`, `comfort: 0.8929 → 0.8750`). Replacing binary clearing with **Continuous Soft Adaptive Decay**:
$$w_i = \exp\big(-(m \cdot \Delta t_i + k \cdot d_i^2)\big), \quad m = 0.8,\; k = 3.0,\; h = 3$$
retains ~93.5% smoothing weight under normal jitter ($d_i \approx 0.15\text{ m}$) while smoothly decaying to $<0.0012$ under emergency mode switches ($d_i \ge 1.5\text{ m}$).

#### 4-Arm Ablation (N=56, All 14 Hard Scenario Types)

![Soft Adaptive Decay Mechanism and 4-Arm Ablation](../assets/img/soft_gate_mechanism_ablation.png)

| Metric | `baseline` | `lateral_guidance` (`0.007, [0, 0.08]`) | `te_hard_gate` (`h=3, d=0.8, g=1.0m`) | **`te_soft_gate` (`h=3, d=0.8, k=3.0`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.7156 | 0.7176 (+0.0020) | 0.7133 (-0.0023) | **0.7356 (+0.0200)** |
| **`no_ego_at_fault_collisions`** | **0.8571** | 0.8393 | **0.8571** | **0.8571** |
| **`drivable_area_compliance`** | 0.9464 | **0.9643 (+1.79%)** | 0.9464 | **0.9643 (+1.79%)** |
| **`ego_is_comfortable`** | 0.8929 | 0.8929 | 0.8750 | **0.9107 (+1.78%)** |
| **`time_to_collision_within_bound`** | **0.7857** | 0.7679 | **0.7857** | **0.7857** |
| `jerk_absmax_mean` (m/s³) | 1.3952 | 1.4021 | 1.4237 | **1.3954** |
| `lon_acc_p95_mean` (m/s²) | 1.4162 | 1.4191 | 1.4135 | **1.4080** |
| `yaw_rate_p95_mean` (rad/s) | 0.1346 | 0.1344 | 0.1338 | **0.1332** |

#### Full `test14-hard` Benchmark (N=272/272, 100% Coverage via 4×68 Chunked Aggregation)

![Full 272-Scenario test14-hard Results](../assets/img/test14hard_272_results.png)

| Metric | `baseline` (Macro) | **`te_soft_gate` (Macro)** | `baseline` (Micro) | **`te_soft_gate` (Micro)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.7617 | **0.7628 (+0.11%)** | 0.7575 | **0.7582 (+0.07%)** |
| **`ego_is_comfortable`** | 0.9113 | **0.9268 (+1.55%)** | 0.9118 | **0.9265 (+1.47%)** |
| **`no_ego_at_fault_collisions`** | 0.8785 | **0.8839 (+0.54%)** | 0.8768 | **0.8824 (+0.56%)** |
| **`ego_is_making_progress`** | 0.9815 | **0.9851 (+0.36%)** | 0.9816 | **0.9853 (+0.37%)** |
| **`time_to_collision_within_bound`** | 0.7833 | **0.7839 (+0.06%)** | 0.7794 | **0.7794 (+0.00%)** |
| **`speed_limit_compliance`** | 0.9654 | **0.9658 (+0.04%)** | 0.9644 | **0.9648 (+0.04%)** |
| `drivable_area_compliance` | 0.9571 | 0.9536 (-0.35%) | 0.9559 | 0.9522 (-0.37%) |

#### Continuous Dynamics Across All 272 Scenarios (All 8 Metrics Strictly Improved)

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

## 4. Phase 6: Conclusions, Failure-Mode Analysis & Future Work

1. **Zero-Training Joint Gain on Full `test14-hard` (272/272)**: `te_soft_gate` simultaneously improves **comfort (+1.55% Macro)**, **collision avoidance (+0.54% Macro)**, **progress (+0.36% Macro)**, and **overall PDMS (+0.11% Macro)** while strictly reducing **all 8 peak and p95 continuous dynamics metrics**.
2. **Honest Failure-Mode Analysis (`changing_lane`)**: On the full 20-scenario `changing_lane` subset, fixed $k=3.0$ regresses by `-0.051` (contributing to 1 additional drivable-area violation across 272 scenarios: `0.9571 → 0.9536`). During aggressive multi-modal lane changes, moderate-divergence ($0.3\text{--}0.5\text{ m}$) historical trajectories straddling the lane boundary retain partial blending weight, slightly delaying lateral commitment.
3. **Clear Next Directions**:
   - **Maneuver-Aware Soft Gating**: Scale $k$ dynamically with predicted lateral velocity / yaw rate during active lane changes.
   - **Inference Acceleration**: Export the DiT denoising backbone to ONNX / TensorRT FP16 and benchmark latency vs. closed-loop numerical parity.
   - **Lightweight Offline Post-Training**: Construct Chosen/Rejected trajectory pairs from closed-loop rollouts for single-GPU LoRA + Diffusion-DPO / RWR fine-tuning.
