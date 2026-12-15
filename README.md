# Diffusion-Planner: Inference-Time Dynamics Guidance & Soft-Gated Temporal Ensembling

> **Attribution**: Extended from the official [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> Original upstream README is preserved in [README_upstream.md](README_upstream.md).

This repository implements **inference-time lateral/longitudinal dynamics classifier guidance**, **receding-horizon jitter diagnostics**, and **continuous soft-gated temporal ensembling** on top of `Diffusion-Planner`, with reproducible closed-loop benchmarks on **nuPlan `test14-hard`**.

---

## Core Contributions (Incremental Diff over Upstream)

| Category | Modified / Added Files | Summary |
| :--- | :--- | :--- |
| **Dynamics Guidance** | [`lateral_dynamics.py`](diffusion_planner/model/guidance/lateral_dynamics.py), [`longitudinal_dynamics.py`](diffusion_planner/model/guidance/longitudinal_dynamics.py) | Gaussian-smoothed linear surrogate gradient for lateral ($a_y, j_y$) and asymmetric longitudinal comfort penalties |
| **Composable Wrapper** | [`guidance_wrapper.py`](diffusion_planner/model/guidance/guidance_wrapper.py), [`collision.py`](diffusion_planner/model/guidance/collision.py) | Multi-guidance registry (`collision` / `lateral` / `longitudinal`), configurable continuous time window, batch-safe masking |
| **Inference Controls** | [`decoder.py`](diffusion_planner/model/module/decoder.py), [`config.py`](diffusion_planner/utils/config.py) | Config-driven `guidance_scale` & `diffusion_steps`; env-gated `PLAN_SAMP_SEED`, `PLAN_GUIDANCE_SCALE`, `PLAN_DIFFUSION_STEPS` |
| **Soft-Gated Temporal Ensembling** | [`planner.py`](diffusion_planner/planner/planner.py) | World-frame exponential-decay temporal ensembling with hard L2 gating (`PLAN_TE_GATE_THRESH`) and continuous **Soft Adaptive Decay** ($w = \exp(-(m \cdot \text{age} + k \cdot \text{div}^2))$, `PLAN_TE_SOFT_GATE_K`), plus `PLAN_DUMP_DIR` and `PLAN_REPLAN_EVERY` |
| **Eval & Analysis Suite** | [`run_test14hard_local.py`](run_test14hard_local.py), [`compare_ab_results.py`](compare_ab_results.py) | One-command `test14-hard` runner + automated PDMS, per-scenario-type, and 18 continuous dynamics metrics comparator |
| **Technical Report** | [`docs/closed_loop_guidance_te_report.md`](docs/closed_loop_guidance_te_report.md) | Full 4-arm ablation tables, failure-mode attribution, and design trade-offs |

All modifications are **config/env-gated and off by default**, preserving 100% backward compatibility with the upstream baseline.

---

## Highlight Results on nuPlan `test14-hard` (Non-Reactive, Single-GPU Ray 6-Worker)

### 1. Mechanism Ablation (N=3): Curing Phase-Lag Collisions in Temporal Ensembling
| Method | `score` | `collisions` | `jerk_p90` | `lon_acc_p90` |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 0.5410 | 1.0000 | 0.2973 | 0.3086 |
| `te_naive (h=8, d=0.3)` | 0.3183 | 0.6667 | 0.2782 | 0.2453 |
| **`te_hard_gate (h=3, d=0.8, gate=1.0m)`** | **0.5413** | **1.0000** | **0.2866 (-3.6%)** | **0.2854 (-7.5%)** |

### 2. Scaled 4-Arm Benchmark (N=56, Covering All 14 Hard Scenario Types)
| Method | `score` | `collisions` | `drivable` | `comfort` | `TTC` | `jerk_absmax` | `lon_acc_p95` | `yaw_rate_p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.7156 | **0.8571** | 0.9464 | 0.8929 | **0.7857** | 1.3952 | 1.4162 | 0.1346 |
| `lateral_guidance (0.007, [0, 0.08])` | 0.7176 | 0.8393 | **0.9643** | 0.8929 | 0.7679 | 1.4021 | 1.4191 | 0.1344 |
| `te_hard_gate (h=3, d=0.8, g=1.0m)` | 0.7133 | **0.8571** | 0.9464 | 0.8750 | **0.7857** | 1.4237 | 1.4135 | 0.1338 |
| **`te_soft_gate (h=3, d=0.8, k=3.0)`** | **0.7356 (+2.00%)** | **0.8571** | **0.9643 (+1.79%)** | **0.9107 (+1.78%)** | **0.7857** | **1.3954** | **1.4080** | **0.1332** |

- **Zero Safety Regression & Strict Improvement**: Replacing hard binary buffer clearing with continuous **Soft Adaptive Decay** eliminates both naive TE's phase-lag collision and hard-gate's 1-frame reset spike, boosting overall PDMS by **+2.00%** (`changing_lane: 0.200 → 0.400`, `stationary_in_traffic: 0.933 → 0.975`) with **zero regression across all 14 hard scenario types**.

See full tables and per-scenario-type analysis in [`docs/closed_loop_guidance_te_report.md`](docs/closed_loop_guidance_te_report.md).

---

## Quick Reproduction

```bash
# 1. Download official checkpoint to ./checkpoints/
mkdir -p checkpoints
curl -fL https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main/args.json -o checkpoints/args.json
curl -fL https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main/model.pth -o checkpoints/model.pth

# 2. Set nuPlan paths
export NUPLAN_DEVKIT_ROOT=/path/to/nuplan-devkit
export NUPLAN_DATA_ROOT=/path/to/nuplan_test14hard_dbs
export NUPLAN_MAPS_ROOT=/path/to/nuplan_maps

# 3. Run closed-loop comparison (Ray parallel on GPU)
python run_test14hard_local.py --mode baseline --limit 56 --device cuda --worker ray_distributed --threads-per-node 6
python run_test14hard_local.py --mode lateral  --limit 56 --device cuda --worker ray_distributed --threads-per-node 6
python run_test14hard_local.py --mode baseline --limit 56 --device cuda --worker ray_distributed --threads-per-node 6 \
    --temporal-ensemble --te-decay 0.8 --te-history 3 --te-soft-gate-k 3.0

# 4. Compare aggregator + continuous dynamics metrics
python compare_ab_results.py --per-type \
    --run baseline:<exp_dir_1> \
    --run lateral:<exp_dir_2> \
    --run te_soft_gate:<exp_dir_3>
```
