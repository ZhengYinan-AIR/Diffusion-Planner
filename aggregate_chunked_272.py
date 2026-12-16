"""
Aggregate multi-batch (e.g. 4 x 68 = 272) nuPlan closed-loop simulation outputs
and compare multiple arms with exact nuPlan macro-averaged final_score + continuous dynamics.

Usage:
  python aggregate_chunked_272.py \
      --arm baseline:dir1,dir2,dir3,dir4 \
      --arm te_soft_gate:dir5,dir6,dir7,dir8
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd

KEY_AGG_COLS = [
    "score",
    "no_ego_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_is_making_progress",
    "ego_is_comfortable",
    "ego_progress_along_expert_route",
    "time_to_collision_within_bound",
    "speed_limit_compliance",
]

DYNAMICS_METRICS = [
    ("ego_lon_acceleration", "lon_acc"),
    ("ego_lat_acceleration", "lat_acc"),
    ("ego_jerk", "jerk"),
    ("ego_lon_jerk", "lon_jerk"),
    ("ego_yaw_rate", "yaw_rate"),
    ("ego_yaw_acceleration", "yaw_acc"),
]


def load_arm_chunks(exp_dirs):
    scen_dfs = []
    for d in exp_dirs:
        agg_files = glob.glob(os.path.join(d, "aggregator_metric", "*.parquet"))
        if not agg_files:
            raise FileNotFoundError(f"No aggregator_metric parquet in {d}")
        df = pd.read_parquet(agg_files[0])
        # Keep only individual scenario rows (exclude 'final_score' and per-type summary rows)
        valid = df[~df["scenario"].isin(["final_score"]) & df["scenario_type"].notna()].copy()
        valid = valid[valid["scenario"] != valid["scenario_type"]]
        scen_dfs.append(valid)

    all_scens = pd.concat(scen_dfs, ignore_index=True)
    all_scens = all_scens.drop_duplicates(subset=["scenario"], keep="last")
    n_total = len(all_scens)

    # Official nuPlan macro-average: mean across scenario_types (each type = mean of its scenarios)
    macro_summary = {}
    micro_summary = {}
    type_means = all_scens.groupby("scenario_type")
    for col in KEY_AGG_COLS:
        if col in all_scens.columns:
            micro_summary[col] = float(all_scens[col].mean())
            macro_summary[col] = float(type_means[col].mean().mean())
        else:
            micro_summary[col] = float("nan")
            macro_summary[col] = float("nan")

    per_type = {}
    for stype, grp in type_means:
        per_type[stype] = (
            len(grp),
            float(grp["score"].mean()),
            float(grp["ego_is_comfortable"].mean()) if "ego_is_comfortable" in grp.columns else float("nan"),
        )

    # Continuous dynamics metrics across all chunks
    cont_stats = {}
    for mname, short in DYNAMICS_METRICS:
        mdfs = []
        for d in exp_dirs:
            p = os.path.join(d, "metrics", f"{mname}.parquet")
            if os.path.exists(p):
                mdfs.append(pd.read_parquet(p))
        if not mdfs:
            continue
        mdf = pd.concat(mdfs, ignore_index=True)
        if "scenario_name" in mdf.columns:
            mdf = mdf.drop_duplicates(subset=["scenario_name"], keep="last")

        max_col = f"max_{mname}_stat_value"
        min_col = f"min_{mname}_stat_value"
        p90_col = f"p90_{mname}_stat_value"

        if max_col in mdf.columns and min_col in mdf.columns:
            abs_max = np.maximum(mdf[max_col].abs().to_numpy(dtype=float), mdf[min_col].abs().to_numpy(dtype=float))
            cont_stats[f"{short}_absmax_mean"] = float(np.nanmean(abs_max))
        if p90_col in mdf.columns:
            cont_stats[f"{short}_p90_mean"] = float(np.nanmean(mdf[p90_col].abs().to_numpy(dtype=float)))
        if "time_series_values" in mdf.columns:
            p95_list = []
            for ts in mdf["time_series_values"].dropna():
                arr = np.abs(np.asarray(ts, dtype=float))
                if arr.size > 0:
                    p95_list.append(float(np.percentile(arr, 95)))
            if p95_list:
                cont_stats[f"{short}_p95_mean"] = float(np.mean(p95_list))

    return n_total, macro_summary, micro_summary, cont_stats, per_type


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True, help="label:dir1,dir2,dir3,dir4")
    args = parser.parse_args()

    arms = {}
    for spec in args.arm:
        label, dirs_str = spec.split(":", 1)
        dirs = [d.strip() for d in dirs_str.split(",") if d.strip()]
        arms[label] = load_arm_chunks(dirs)

    labels = list(arms.keys())
    print("\n### Scenario Counts Verified\n")
    for l in labels:
        print(f"- `{l}`: **{arms[l][0]}** unique scenarios")

    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(labels)) + " |"

    print("\n### Closed-Loop Aggregator Metrics (Micro-Average across all scenarios)\n")
    print(header)
    print(sep)
    for col in KEY_AGG_COLS:
        vals = [f"{arms[l][2].get(col, float('nan')):.4f}" for l in labels]
        print(f"| `{col}` | " + " | ".join(vals) + " |")

    print("\n### Closed-Loop Aggregator Metrics (Macro-Average across 14 scenario types)\n")
    print(header)
    print(sep)
    for col in KEY_AGG_COLS:
        vals = [f"{arms[l][1].get(col, float('nan')):.4f}" for l in labels]
        print(f"| `{col}` | " + " | ".join(vals) + " |")

    all_cont = sorted({k for l in labels for k in arms[l][3].keys()})
    if all_cont:
        print("\n### Continuous Dynamics Stats (Mean across all scenarios)\n")
        print(header)
        print(sep)
        for col in all_cont:
            vals = [f"{arms[l][3].get(col, float('nan')):.4f}" for l in labels]
            print(f"| `{col}` | " + " | ".join(vals) + " |")

    all_types = sorted({k for l in labels for k in arms[l][4].keys()})
    if all_types:
        print("\n### Per-Scenario-Type Breakdown (N | Score | Comfort)\n")
        print("| Scenario Type | N | " + " | ".join(labels) + " |")
        print("| :--- | :---: | " + " | ".join([":---:"] * len(labels)) + " |")
        for stype in all_types:
            cnt = next((arms[l][4][stype][0] for l in labels if stype in arms[l][4]), 0)
            vals = []
            for l in labels:
                if stype in arms[l][4]:
                    _, sc, cf = arms[l][4][stype]
                    vals.append(f"{sc:.3f} (c={cf:.2f})")
                else:
                    vals.append("-")
            print(f"| `{stype}` | {cnt} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
