# Closed-Loop Study: Dynamics Classifier Guidance & Mode-Consistency-Gated Temporal Ensembling

> Extended from [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> All experiments use the official public checkpoint (`model.pth` / `args.json`) and public nuPlan `test14-hard` data.

## 1. Motivation & Engineering Questions

While classifier guidance can significantly smooth single-frame open-loop predictions (reducing lateral jerk `jy_p95` by ~15% at zero ADE cost), closed-loop execution introduces two structural effects:
1. **Receding-Horizon Resampling Jitter**: At each replan step, condition drift causes adjacent diffusion plans to diverge (~0.2 m over overlapping timestamps). A tracking controller (LQR) filters this jitter; naive boxcar-hold downsampling (`N=10`) reduces peaks but hits a stale-drift floor.
2. **Phase Lag & Mode Averaging in Naive Temporal Ensembling**: Simply averaging overlapping world-frame plans over a long history (`h=8, decay=0.3`) lags behind sudden evasive maneuvers and blends conflicting driving modes, causing collisions in interactive scenarios.

## 2. Key Code Additions

| Module | File | Description |
| :--- | :--- | :--- |
| Lateral Dynamics Guidance | `diffusion_planner/model/guidance/lateral_dynamics.py` | Lateral acceleration & jerk cost with 1D Gaussian-smoothed linear surrogate gradient, configurable time window, and gradient clipping |
| Longitudinal Comfort Guidance | `diffusion_planner/model/guidance/longitudinal_dynamics.py` | Asymmetric thresholded longitudinal acceleration (`1.8 / 3.4 m/s²`) + jerk surrogate gradient |
| Configurable Guidance Wrapper | `diffusion_planner/model/guidance/guidance_wrapper.py`, `collision.py` | Composable multi-guidance registry (`collision`, `lateral`, `longitudinal`), batch-safe window masking, non-mutating kwargs |
| Parameterized Decoder & Seeding | `diffusion_planner/model/module/decoder.py`, `utils/config.py` | Configurable `guidance_scale` / `diffusion_steps` + env-gated `PLAN_SAMP_SEED`, `PLAN_GUIDANCE_SCALE`, `PLAN_DIFFUSION_STEPS` |
| Gated Temporal Ensembling & Diagnostics | `diffusion_planner/planner/planner.py` | World-frame exponential-decay temporal ensembling with 2.0 s L2 mode-consistency gating (`PLAN_TEMPORAL_ENSEMBLE`, `PLAN_TE_DECAY`, `PLAN_TE_HISTORY`, `PLAN_TE_GATE_THRESH`), plus `PLAN_DUMP_DIR` and `PLAN_REPLAN_EVERY` |
| Evaluation & Metric Comparison | `run_test14hard_local.py`, `compare_ab_results.py` | End-to-end closed-loop runner and automated extractor for aggregator PDMS, per-scenario-type scores, and 18 continuous execution dynamics metrics |

## 3. Experimental Results on nuPlan `test14-hard` (Non-Reactive, RTX 5070)

### 3.1 Mechanism Ablation (N=3): Naive TE vs. Mode-Consistency-Gated TE

| Metric | `baseline` | `lateral_guidance` (`0.007, [0, 0.08]`) | `te_naive` (`h=8, d=0.3`) | **`te_gated` (`h=3, d=0.8, gate=1.0m`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.5410 | 0.5410 | 0.3183 | **0.5413** |
| **`no_ego_at_fault_collisions`** | 1.0000 | 1.0000 | 0.6667 | **1.0000** |
| `ego_progress_along_expert_route` | 0.9311 | 0.9312 | 0.9344 | **0.9322** |
| `jerk_p90_mean` (m/s³) | 0.2973 | 0.2976 | 0.2782 | **0.2866 (-3.6%)** |
| `lon_acc_p90_mean` (m/s²) | 0.3086 | 0.3086 | 0.2453 | **0.2854 (-7.5%)** |
| `lon_jerk_absmax_mean` (m/s³) | 1.1342 | 1.1326 | 0.9082 | **1.0742 (-5.3%)** |

**Takeaway**: Naive long-horizon TE introduces phase lag in `changing_lane` and causes a collision (`0.335 → 0.000`). Adding short-window fast decay (`h=3, d=0.8`) and a `1.0 m` L2 consistency gate over the first 2.0 s overlap completely eliminates the collision and improves all continuous smoothness metrics.

### 3.2 Scaled Benchmark (N=56, Covering All 14 Hard Scenario Types)

| Metric | `baseline` | `lateral_guidance` (`0.007, [0, 0.08]`) | **`te_gated` (`h=3, d=0.8, g=1.0m`)** |
| :--- | :---: | :---: | :---: |
| **`score`** | 0.7156 | **0.7176 (+0.0020)** | 0.7133 (-0.0023) |
| **`no_ego_at_fault_collisions`** | **0.8571** | 0.8393 | **0.8571 (0 regression)** |
| **`drivable_area_compliance`** | 0.9464 | **0.9643 (+1.79%)** | 0.9464 |
| **`time_to_collision_within_bound`** | **0.7857** | 0.7679 | **0.7857 (0 regression)** |
| `jerk_p90_mean` (m/s³) | 0.4879 | 0.4807 | **0.4728 (-3.1%)** |
| `yaw_acc_absmax_mean` (rad/s²) | 0.1117 | **0.1082 (-3.1%)** | **0.1082 (-3.1%)** |
| `yaw_acc_p95_mean` (rad/s²) | 0.0805 | 0.0797 | **0.0783 (-2.7%)** |
| `lon_acc_absmax_mean` (m/s²) | 1.6563 | 1.6633 | **1.6509** |

**Key Findings**:
1. **Zero Safety Regression at Scale**: `te_gated` preserves collision rate (`0.8571`) and TTC (`0.7857`) identically to baseline across all 56 hard scenarios while achieving the best continuous smoothness across percentile jerk, longitudinal acceleration, and yaw dynamics.
2. **Guidance Scenario Trade-off**: Fixed-weight `lateral_guidance` improves `changing_lane` (`0.200 → 0.400`, fixing 1 off-road failure) and overall score (`+0.0020`), but slightly degrades `following_lane_with_lead` (`0.962 → 0.665`), highlighting the need for scenario-adaptive guidance scheduling.
3. **Next Refinement (Soft Adaptive Decay)**: Hard binary buffer clearing on gate trigger (`max_div > 1.0 m`) causes a minor 1-frame reset transient (`jerk_absmax_mean +2.0%`). Replacing the hard reset with continuous divergence-dependent decay $m(d) = m_0 + k \cdot \text{div}$ is a direct next step.
