"""
Compare closed-loop nuPlan evaluation results across multiple experiment runs.
Extracts both aggregator PDMS metrics (overall & per-scenario-type) and
continuous low-level dynamics metrics (lon_acc, lat_acc, jerk, yaw_rate, yaw_acc).

Usage:
  python compare_ab_results.py \
      --run baseline:/path/to/baseline_exp_dir \
      --run lateral:/path/to/lateral_exp_dir \
      --run te_gated:/path/to/te_gated_exp_dir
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


def load_run_summary(exp_dir: str):
    agg_files = glob.glob(os.path.join(exp_dir, "aggregator_metric", "*.parquet"))
    if not agg_files:
        raise FileNotFoundError(f"No aggregator_metric parquet found in {exp_dir}")
    df = pd.read_parquet(agg_files[0])

    if "scenario" in df.columns and (df["scenario"] == "final_score").any():
        row = df[df["scenario"] == "final_score"].iloc[0]
    else:
        row = df.mean(numeric_only=True)

    summary = {}
    for col in KEY_AGG_COLS:
        if col in row.index:
            val = row[col]
            summary[col] = float(val) if pd.notna(val) else float("nan")
        else:
            summary[col] = float("nan")

    # Per-scenario-type score breakdown
    per_type = {}
    if "scenario" in df.columns and "scenario_type" in df.columns:
        valid_rows = df[~df["scenario"].isin(["final_score"]) & df["scenario_type"].notna()]
        # Exclude type-summary rows if scenario == scenario_type
        scen_only = valid_rows[valid_rows["scenario"] != valid_rows["scenario_type"]]
        if len(scen_only) == 0:
            scen_only = valid_rows
        for stype, grp in scen_only.groupby("scenario_type"):
            per_type[stype] = (len(grp), float(grp["score"].mean()), float(grp["ego_is_comfortable"].mean()) if "ego_is_comfortable" in grp.columns else float("nan"))

    # Continuous low-level dynamics metrics from metrics/*.parquet
    metrics_dir = os.path.join(exp_dir, "metrics")
    cont_stats = {}
    for mname, short in DYNAMICS_METRICS:
        p = os.path.join(metrics_dir, f"{mname}.parquet")
        if not os.path.exists(p):
            continue
        mdf = pd.read_parquet(p)
        if len(mdf) == 0:
            continue

        max_col = f"max_{mname}_stat_value"
        min_col = f"min_{mname}_stat_value"
        p90_col = f"p90_{mname}_stat_value"

        if max_col in mdf.columns and min_col in mdf.columns:
            abs_max = np.maximum(mdf[max_col].abs().to_numpy(dtype=float), mdf[min_col].abs().to_numpy(dtype=float))
            cont_stats[f"{short}_absmax_mean"] = float(np.nanmean(abs_max))
        elif max_col in mdf.columns:
            cont_stats[f"{short}_max_mean"] = float(np.nanmean(mdf[max_col].abs().to_numpy(dtype=float)))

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

    return summary, cont_stats, per_type


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="label:/path/to/exp_dir")
    parser.add_argument("--per-type", action="store_true", help="Also print per-scenario-type score breakdown")
    args = parser.parse_args()

    results = {}
    cont_results = {}
    per_type_results = {}
    for item in args.run:
        label, path = item.split(":", 1)
        summary, cont_stats, per_type = load_run_summary(path)
        results[label] = summary
        cont_results[label] = cont_stats
        per_type_results[label] = per_type

    labels = list(results.keys())
    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(labels)) + " |"

    print("\n### Closed-Loop Aggregator Metrics\n")
    print(header)
    print(sep)
    for col in KEY_AGG_COLS:
        vals = [f"{results[l].get(col, float('nan')):.4f}" for l in labels]
        print(f"| `{col}` | " + " | ".join(vals) + " |")

    all_cont = sorted({k for d in cont_results.values() for k in d.keys()})
    if all_cont:
        print("\n### Continuous Dynamics Stats (Mean across scenarios)\n")
        print(header)
        print(sep)
        for col in all_cont:
            vals = [f"{cont_results[l].get(col, float('nan')):.4f}" for l in labels]
            print(f"| `{col}` | " + " | ".join(vals) + " |")

    if args.per_type:
        all_types = sorted({k for d in per_type_results.values() for k in d.keys()})
        if all_types:
            print("\n### Per-Scenario-Type Score (Count | Score | Comfort)\n")
            print("| Scenario Type | N | " + " | ".join(labels) + " |")
            print("| :--- | :---: | " + " | ".join([":---:"] * len(labels)) + " |")
            for stype in all_types:
                cnt = next((per_type_results[l][stype][0] for l in labels if stype in per_type_results[l]), 0)
                vals = []
                for l in labels:
                    if stype in per_type_results[l]:
                        _, sc, cf = per_type_results[l][stype]
                        vals.append(f"{sc:.3f} (c={cf:.2f})")
                    else:
                        vals.append("-")
                print(f"| `{stype}` | {cnt} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
