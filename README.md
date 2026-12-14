# Diffusion-Planner: Inference-Time Dynamics Guidance & Gated Temporal Ensembling

> **Attribution**: Extended from the official [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (ICLR 2025 Oral).  
> Original upstream README is preserved in [README_upstream.md](README_upstream.md).

This repository implements **inference-time lateral/longitudinal dynamics classifier guidance**, **receding-horizon jitter diagnostics**, and **mode-consistency-gated temporal ensembling** on top of `Diffusion-Planner`, with reproducible closed-loop benchmarks on **nuPlan `test14-hard`**.

---

## Core Contributions (Incremental Diff over Upstream)

| Category | Modified / Added Files | Summary |
| :--- | :--- | :--- |
| **Dynamics Guidance** | [`lateral_dynamics.py`](diffusion_planner/model/guidance/lateral_dynamics.py), [`longitudinal_dynamics.py`](diffusion_planner/model/guidance/longitudinal_dynamics.py) | Gaussian-smoothed linear surrogate gradient for lateral ($a_y, j_y$) and asymmetric longitudinal comfort penalties |
| **Composable Wrapper** | [`guidance_wrapper.py`](diffusion_planner/model/guidance/guidance_wrapper.py), [`collision.py`](diffusion_planner/model/guidance/collision.py) | Multi-guidance registry (`collision` / `lateral` / `longitudinal`), configurable continuous time window, batch-safe masking |
| **Inference Controls** | [`decoder.py`](diffusion_planner/model/module/decoder.py), [`config.py`](diffusion_planner/utils/config.py) | Config-driven `guidance_scale` & `diffusion_steps`; env-gated `PLAN_SAMP_SEED`, `PLAN_GUIDANCE_SCALE`, `PLAN_DIFFUSION_STEPS` |
| **Gated Temporal Ensembling** | [`planner.py`](diffusion_planner/planner/planner.py) | World-frame exponential-decay temporal ensembling with 2.0 s L2 mode-consistency gating (`PLAN_TEMPORAL_ENSEMBLE`, `PLAN_TE_GATE_THRESH`), plus `PLAN_DUMP_DIR` and `PLAN_REPLAN_EVERY` |
| **Eval & Analysis Suite** | [`run_test14hard_local.py`](run_test14hard_local.py), [`compare_ab_results.py`](compare_ab_results.py) | One-command `test14-hard` runner + automated PDMS, per-scenario-type, and 18 continuous dynamics metrics comparator |
| **Technical Report** | [`docs/closed_loop_guidance_te_report.md`](docs/closed_loop_guidance_te_report.md) | Full ablation tables, failure-mode attribution, and design trade-offs |

All modifications are **config/env-gated and off by default**, preserving 100% backward compatibility with the upstream baseline.

---

## Highlight Results on nuPlan `test14-hard` (Non-Reactive)

### 1. Mechanism Ablation (N=3): Curing Phase-Lag Collisions in Temporal Ensembling
| Method | `score` | `collisions` | `jerk_p90` | `lon_acc_p90` |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 0.5410 | 1.0000 | 0.2973 | 0.3086 |
| `te_naive (h=8, d=0.3)` | 0.3183 | 0.6667 | 0.2782 | 0.2453 |
| **`te_gated (h=3, d=0.8, gate=1.0m)`** | **0.5413** | **1.0000** | **0.2866 (-3.6%)** | **0.2854 (-7.5%)** |

### 2. Scaled 3-Arm Benchmark (N=56, All 14 Hard Scenario Types, RTX 5070)
| Method | `score` | `collisions` | `drivable` | `TTC` | `jerk_p90` | `yaw_acc_max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.7156 | **0.8571** | 0.9464 | **0.7857** | 0.4879 | 0.1117 |
| `lateral_guidance (0.007, [0, 0.08])` | **0.7176** | 0.8393 | **0.9643** | 0.7679 | 0.4807 | **0.1082** |
| **`te_gated (h=3, d=0.8, gate=1.0m)`** | 0.7133 | **0.8571** | 0.9464 | **0.7857** | **0.4728 (-3.1%)** | **0.1082 (-3.1%)** |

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
    --temporal-ensemble --te-decay 0.8 --te-history 3 --te-gate-thresh 1.0

# 4. Compare aggregator + continuous dynamics metrics
python compare_ab_results.py --per-type \
    --run baseline:<exp_dir_1> \
    --run lateral:<exp_dir_2> \
    --run te_gated:<exp_dir_3>
```
