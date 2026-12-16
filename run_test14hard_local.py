"""
Local runner for Diffusion-Planner closed-loop evaluation on test14-hard.
Supports Baseline, Lateral/Comfort/Collision Guidance, Plan Dump, Replan Downsampling,
Fixed Noise Seed, and Weighted Temporal Ensembling.

Example usage:
  # 5-scenario smoke test (baseline, CPU)
  python run_test14hard_local.py --mode baseline --limit 5 --device cpu

  # 5-scenario lateral guidance test
  python run_test14hard_local.py --mode lateral --limit 5 --device cpu

  # 5-scenario baseline + Temporal Ensembling
  python run_test14hard_local.py --mode baseline --limit 5 --device cpu --temporal-ensemble

  # Full 272-scenario test14-hard on RTX 5070 (after installing PyTorch cu128)
  python run_test14hard_local.py --mode baseline --limit 0 --device cuda
"""

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path


PLANNER_CONFIG_MAP = {
    "baseline": "diffusion_planner",
    "collision": "diffusion_planner_guidance",
    "lateral": "diffusion_planner_guidance_lateral_tuned",
    "comfort": "diffusion_planner_guidance_comfort_tuned",
}


def parse_args():
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run Diffusion-Planner test14-hard closed-loop evaluation locally.")
    parser.add_argument("--mode", choices=list(PLANNER_CONFIG_MAP.keys()), default="baseline")
    parser.add_argument("--challenge", choices=["closed_loop_nonreactive_agents", "closed_loop_reactive_agents"], default="closed_loop_nonreactive_agents")
    parser.add_argument("--scenario-filter", type=str, default="test14-hard", help="Hydra scenario_filter name (e.g. test14-hard or test14-hard-part1)")
    parser.add_argument("--limit", type=int, default=5, help="Limit total scenarios (0 = all scenarios in filter)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--worker", choices=["sequential", "ray_distributed"], default="sequential")
    parser.add_argument("--threads-per-node", type=int, default=4, help="Ray worker threads_per_node when using ray_distributed")
    parser.add_argument("--gpus-per-sim", type=float, default=0.2, help="GPUs allocated per simulation for ray_distributed")
    parser.add_argument("--tag", type=str, default="", help="Optional experiment tag suffix")

    # Paths (read from standard nuPlan env vars, with OS-aware fallbacks)
    is_win = sys.platform.startswith("win")
    default_devkit = os.environ.get("NUPLAN_DEVKIT_ROOT", r"D:\Code\nuplan-devkit" if is_win else "/mnt/d/Code/nuplan-devkit")
    default_data = os.environ.get("NUPLAN_DATA_ROOT", r"E:\nuplan_work\hit_db_test14hard\dbs" if is_win else "/mnt/e/nuplan_work/hit_db_test14hard/dbs")
    default_map = os.environ.get("NUPLAN_MAPS_ROOT", r"E:\nuplan_work\maps" if is_win else "/mnt/e/nuplan_work/maps")
    default_exp = os.environ.get("NUPLAN_EXP_ROOT", str(repo_root / "exp"))

    parser.add_argument("--devkit-root", type=str, default=default_devkit)
    parser.add_argument("--data-root", type=str, default=default_data)
    parser.add_argument("--map-root", type=str, default=default_map)
    parser.add_argument("--exp-root", type=str, default=default_exp)
    parser.add_argument("--args-file", type=str, default=str(repo_root / "checkpoints" / "args.json"))
    parser.add_argument("--ckpt-path", type=str, default=str(repo_root / "checkpoints" / "model.pth"))

    # Inference & De-jittering knobs (env-gated)
    parser.add_argument("--temporal-ensemble", action="store_true", help="Enable world-frame weighted temporal ensembling")
    parser.add_argument("--te-decay", type=float, default=0.3, help="Exponential decay m for temporal ensembling")
    parser.add_argument("--te-history", type=int, default=8, help="History window length for temporal ensembling")
    parser.add_argument("--te-gate-thresh", type=float, default=0.0, help="Hard mode-consistency L2 gate threshold in meters (0 = off)")
    parser.add_argument("--te-soft-gate-k", type=float, default=0.0, help="Soft adaptive decay coefficient k in exp(-(m*age + k*div^2)) (0 = off)")
    parser.add_argument("--te-gate-horizon", type=int, default=20, help="Overlap steps for consistency gate (20 = 2.0s)")
    parser.add_argument("--replan-every", type=int, default=1, help="Replan every N steps (1 = every step)")
    parser.add_argument("--samp-seed", type=str, default="", help="Fixed initial noise seed (empty = random)")
    parser.add_argument("--diffusion-steps", type=int, default=10, help="DPM-Solver++ steps")
    parser.add_argument("--guidance-scale", type=float, default=None, help="Optional override for guidance_scale")
    parser.add_argument("--dump-plan", action="store_true", help="Dump feedforward 8s plans to npz")
    parser.add_argument("--dry-run", action="store_true", help="Only print command without executing")
    return parser.parse_args()


def main():
    args = parse_args()

    for label, path_str in [
        ("nuplan-devkit", args.devkit_root),
        ("test14-hard dbs", args.data_root),
        ("maps", args.map_root),
        ("args.json", args.args_file),
        ("model.pth", args.ckpt_path),
    ]:
        if not os.path.exists(path_str):
            print(f"[ERROR] Missing {label}: {path_str}", file=sys.stderr)
            sys.exit(1)

    if not args.dry_run:
        os.makedirs(args.exp_root, exist_ok=True)

    run_sim_script = os.path.join(args.devkit_root, "nuplan", "planning", "script", "run_simulation.py")
    planner_cfg = PLANNER_CONFIG_MAP[args.mode]

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix_parts = [args.mode]
    if args.temporal_ensemble:
        suffix_parts.append(f"te_d{args.te_decay}_h{args.te_history}")
        if args.te_gate_thresh > 0.0:
            suffix_parts.append(f"g{args.te_gate_thresh}")
        if args.te_soft_gate_k > 0.0:
            suffix_parts.append(f"sk{args.te_soft_gate_k}")
    if args.replan_every > 1:
        suffix_parts.append(f"replan{args.replan_every}")
    if args.samp_seed:
        suffix_parts.append(f"seed{args.samp_seed}")
    if args.limit > 0:
        suffix_parts.append(f"n{args.limit}")
    else:
        suffix_parts.append("full272")
    if args.tag:
        suffix_parts.append(args.tag)

    exp_uid = f"test14hard/{'_'.join(suffix_parts)}_{ts}"

    env = os.environ.copy()
    env["HYDRA_FULL_ERROR"] = "1"
    env["NUPLAN_DEVKIT_ROOT"] = args.devkit_root
    env["NUPLAN_DATA_ROOT"] = args.data_root
    env["NUPLAN_MAPS_ROOT"] = args.map_root
    env["NUPLAN_EXP_ROOT"] = args.exp_root
    env["PLAN_DIFFUSION_STEPS"] = str(args.diffusion_steps)
    env["PLAN_REPLAN_EVERY"] = str(args.replan_every)
    if args.samp_seed:
        env["PLAN_SAMP_SEED"] = str(args.samp_seed)
    if args.guidance_scale is not None:
        env["PLAN_GUIDANCE_SCALE"] = str(args.guidance_scale)
    if args.temporal_ensemble:
        env["PLAN_TEMPORAL_ENSEMBLE"] = "1"
        env["PLAN_TE_DECAY"] = str(args.te_decay)
        env["PLAN_TE_HISTORY"] = str(args.te_history)
        env["PLAN_TE_GATE_THRESH"] = str(args.te_gate_thresh)
        env["PLAN_TE_SOFT_GATE_K"] = str(args.te_soft_gate_k)
        env["PLAN_TE_GATE_HORIZON"] = str(args.te_gate_horizon)
    if args.dump_plan:
        dump_dir = os.path.join(args.exp_root, "plan_dump", f"{'_'.join(suffix_parts)}_{ts}")
        env["PLAN_DUMP_DIR"] = dump_dir
        print(f"[INFO] PLAN_DUMP_DIR={dump_dir}")

    # Use forward slashes for Hydra path arguments on Windows
    data_root_h = args.data_root.replace("\\", "/")
    map_root_h = args.map_root.replace("\\", "/")
    args_file_h = args.args_file.replace("\\", "/")
    ckpt_path_h = args.ckpt_path.replace("\\", "/")

    cmd = [
        sys.executable,
        run_sim_script,
        f"+simulation={args.challenge}",
        f"planner={planner_cfg}",
        f"planner.diffusion_planner.config.args_file={args_file_h}",
        f"planner.diffusion_planner.ckpt_path={ckpt_path_h}",
        f"planner.diffusion_planner.device={args.device}",
        "scenario_builder=nuplan_challenge",
        f"scenario_builder.data_root={data_root_h}",
        f"scenario_builder.map_root={map_root_h}",
        f"scenario_filter={args.scenario_filter}",
        f"experiment_uid={exp_uid}",
        f"worker={args.worker}",
        "verbose=true",
        "enable_simulation_progress_bar=true",
        "hydra.searchpath=[pkg://diffusion_planner.config.scenario_filter,pkg://diffusion_planner.config,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.experiments]",
    ]

    if args.worker == "ray_distributed":
        cmd.append(f"worker.threads_per_node={args.threads_per_node}")
        cmd.append("distributed_mode=SINGLE_NODE")
        if args.device == "cuda":
            cmd.append(f"number_of_gpus_allocated_per_simulation={args.gpus_per_sim}")

    if args.limit > 0:
        cmd.append(f"scenario_filter.limit_total_scenarios={args.limit}")

    print("=" * 72)
    print("Running command:")
    print(" ".join(cmd))
    print("=" * 72)

    if args.dry_run:
        return

    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
