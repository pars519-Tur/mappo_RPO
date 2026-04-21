"""analyze_eval.py


Typical usage:
    python scripts/analyze_eval.py --exp_name mappo_rpo_v11_run1

Outputs:
    outputs/<exp_name>/eval/summary_stats.csv
    outputs/<exp_name>/eval/summary_stats.json
    outputs/<exp_name>/eval/analysis_report.md


"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from marl_rpo.stats import wilson_ci, fisher_exact_two_sided, bootstrap_ci_mean_diff, describe
from marl_rpo.utils import ensure_dir, load_json, save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--exp_name", type=str, required=True)
    p.add_argument("--metrics", type=str, default=None, help="Override metrics.csv path")
    p.add_argument("--trajectories", type=str, default=None, help="Override trajectories dir")
    p.add_argument("--n_boot", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ci", type=float, default=0.95)
    return p.parse_args()




def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (paired binary outcomes).
    """
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    tail = 0.0
    for i in range(0, k + 1):
        tail += math.comb(n, i) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))

def _compute_minsep_details(traj_dir: Path) -> pd.DataFrame:

    if not traj_dir.exists():
        return pd.DataFrame()

    rows = []
    for npz in sorted(traj_dir.glob("traj_*_ep*.npz")):
        name = npz.stem  # traj_mappo_ep000
        parts = name.split("_")
        if len(parts) < 3:
            continue
        ctrl_tag = parts[1]
        controller = "MAPPO" if ctrl_tag.lower() == "mappo" else "LQR_APF"
        ep_str = parts[-1].replace("ep", "")
        try:
            ep = int(ep_str)
        except Exception:
            continue

        data = np.load(npz, allow_pickle=True)
        pos = data["pos"]  # (T,N,3) after each step
        minsep = data["minsep"].astype(float)

        # Logged worst-case separation and step (post-step indexing).
        minsep_val = float(np.min(minsep))
        minsep_step = int(np.argmin(minsep))

        # This is computed from the stored positions at the argmin step.
        p = pos[minsep_step]
        n = p.shape[0]
        best_d = 1e9
        best_pair = (0, 0)
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(p[i] - p[j]))
                if d < best_d:
                    best_d = d
                    best_pair = (i, j)

        rows.append(
            {
                "controller": controller,
                "episode": ep,
                "min_separation": minsep_val,
                "min_sep_step": minsep_step,
                "min_sep_pair": str(best_pair),
                "traj_steps": int(pos.shape[0]),
            }
        )

    if len(rows) == 0:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    out_dir = base_dir / "outputs" / args.exp_name
    eval_dir = out_dir / "eval"

    metrics_csv = Path(args.metrics) if args.metrics is not None else (eval_dir / "metrics.csv")
    traj_dir = Path(args.trajectories) if args.trajectories is not None else (eval_dir / "trajectories")

    if not metrics_csv.exists():
        raise FileNotFoundError(f"metrics.csv not found: {metrics_csv}")

    df = pd.read_csv(metrics_csv)

    # Optional augmentation from trajectories
    df_traj = _compute_minsep_details(traj_dir)
    if not df_traj.empty:
        df = df.merge(df_traj, on=["controller", "episode"], how="left", suffixes=("", "_traj"))

    controllers = sorted(df["controller"].unique().tolist())

    # --- Per-controller summary ---
    summary_rows = []
    for c in controllers:
        d = df[df["controller"] == c].copy()
        n = d.shape[0]
        k = int(d["success"].sum())
        ci = wilson_ci(k, n)

        row = {
            "controller": c,
            "n": n,
            "successes": k,
            "success_rate": ci.p,
            "success_ci_lo": ci.lo,
            "success_ci_hi": ci.hi,
        }

        for m in ["final_pos_err_mean", "dv_proxy", "steps", "min_separation"]:
            if m in d.columns:
                stats = describe(d[m].to_numpy())
                row.update({f"{m}_{k}": v for k, v in stats.items()})

        # Worst-case min separation details
        if "min_sep_step" in d.columns:
            idx = int(d["min_separation"].idxmin())
            row["min_sep_worst_episode"] = int(df.loc[idx, "episode"])
            row["min_sep_worst_step"] = int(df.loc[idx, "min_sep_step"]) if not pd.isna(df.loc[idx, "min_sep_step"]) else None
            row["min_sep_worst_pair"] = str(df.loc[idx, "min_sep_pair"]) if "min_sep_pair" in df.columns else None

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # --- Pairwise comparisons (MAPPO vs LQR_APF) ---
    comparisons: Dict[str, Dict] = {}
    if set(["MAPPO", "LQR_APF"]).issubset(set(controllers)):
        a = df[df.controller == "MAPPO"]
        b = df[df.controller == "LQR_APF"]


        # Success comparison: paired (McNemar) and unpaired (Fisher) 
        a_succ = int(a["success"].sum()); a_fail = int(a.shape[0] - a_succ)
        b_succ = int(b["success"].sum()); b_fail = int(b.shape[0] - b_succ)
        p_fisher, p_obs = fisher_exact_two_sided(a_succ, a_fail, b_succ, b_fail)

        # Paired McNemar test: pair by episode ID (same initial condition)
        paired = a[["episode", "success"]].merge(
        b[["episode", "success"]], on="episode", how="inner", suffixes=("__mappo", "__lqr")
        )
        b_lqr_wins = int(((paired["success__lqr"] == 1) & (paired["success__mappo"] == 0)).sum())
        c_mappo_wins = int(((paired["success__lqr"] == 0) & (paired["success__mappo"] == 1)).sum())
        p_mcnemar = mcnemar_exact_pvalue(b_lqr_wins, c_mappo_wins)

        comp = {
        "success_rate_diff": float(a["success"].mean() - b["success"].mean()),
        "mcnemar_b_lqr_wins": b_lqr_wins,
        "mcnemar_c_mappo_wins": c_mappo_wins,
        "mcnemar_p_value": float(p_mcnemar),
        # Fisher is kept only as a reference 
        "fisher_p_value": float(p_fisher),
        "fisher_p_observed": float(p_obs),
        }

        # Bootstrap CIs for mean differences on continuous metrics
        for m in ["dv_proxy", "final_pos_err_mean", "steps", "min_separation"]:
            if m in df.columns:
                lo, hi, mean_diff = bootstrap_ci_mean_diff(
                    a[m].to_numpy(), b[m].to_numpy(), n_boot=args.n_boot, ci=args.ci, seed=args.seed
                )
                comp[f"{m}_mean_diff"] = float(mean_diff)
                comp[f"{m}_diff_ci_lo"] = float(lo)
                comp[f"{m}_diff_ci_hi"] = float(hi)

        comparisons["MAPPO_minus_LQR_APF"] = comp

    # --- Write outputs ---
    ensure_dir(eval_dir)

    summary_df.to_csv(eval_dir / "summary_stats.csv", index=False)

    out_json = {
        "per_controller": summary_rows,
        "comparisons": comparisons,
        "notes": {
            "ci_method_success": "Wilson score interval",
            "ci_method_continuous": f"bootstrap mean difference ({args.n_boot} resamples)",
        },
    }
    save_json(eval_dir / "summary_stats.json", out_json)

    lines = []
    lines.append("# Evaluation Statistics Report\n")
    lines.append(f"Experiment: `{args.exp_name}`\n")

    # Load config snippets 
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cfg = load_json(cfg_path)
        env_t = cfg.get("env_target", {})
        lines.append("## Target scenario (evaluation configuration)\n")
        keys = ["n_deputies", "dt", "max_steps", "u_max", "formation_radius", "init_offset_max", "goal_pos_tol", "goal_vel_tol", "safe_radius", "collision_radius", "keep_out_radius", "n_random_frac"]
        for k in keys:
            if k in env_t:
                lines.append(f"- **{k}**: {env_t[k]}\n")
        lines.append("\n")

    lines.append("## Per-controller summary (mean ± std, plus 95% CI for success rate)\n")
    for row in summary_rows:
        c = row["controller"]
        n = row["n"]
        k = row["successes"]
        p = row["success_rate"]
        lo = row["success_ci_lo"]
        hi = row["success_ci_hi"]
        lines.append(f"### {c}\n")
        lines.append(f"- Success: {k}/{n} = {p:.3f} (Wilson 95% CI [{lo:.3f}, {hi:.3f}])\n")
        if "dv_proxy_mean" in row:
            lines.append(f"- Δv proxy mean: {row['dv_proxy_mean']:.3f} m/s (std {row['dv_proxy_std']:.3f})\n")
        if "final_pos_err_mean_mean" in row:
            lines.append(f"- Final mean position error: {row['final_pos_err_mean_mean']:.3f} m (std {row['final_pos_err_mean_std']:.3f})\n")
        if "min_separation_mean" in row:
            lines.append(f"- Min separation (per-episode min): mean {row['min_separation_mean']:.2f} m, worst {row['min_separation_min']:.2f} m\n")
        if "min_sep_worst_episode" in row:
            lines.append(
                f"- Worst-case min separation occurred in episode {row['min_sep_worst_episode']} at step {row.get('min_sep_worst_step')} with pair {row.get('min_sep_worst_pair')}\n"
            )
        lines.append("\n")

    if comparisons:
        comp = comparisons["MAPPO_minus_LQR_APF"]
        lines.append("## MAPPO vs LQR_APF (paired evaluation set)\n")
        lines.append(
            f"- Success-rate difference: {comp['success_rate_diff']:+.3f}. McNemar exact p = {comp['mcnemar_p_value']:.3f} (paired). Fisher p = {comp['fisher_p_value']:.3f} (reference).\n"
        )
        for m in ["dv_proxy", "final_pos_err_mean", "steps", "min_separation"]:
            key = f"{m}_mean_diff"
            if key in comp:
                lo = comp[f"{m}_diff_ci_lo"]
                hi = comp[f"{m}_diff_ci_hi"]
                lines.append(f"- Mean difference in {m}: {comp[key]:+.4f} (bootstrap {args.ci:.0%} CI [{lo:+.4f}, {hi:+.4f}])\n")
        lines.append("\n")

        lines.append("## Interpretation notes\n")
        lines.append(
            "- With 200 Monte Carlo episodes, the observed success-rate difference may or may not be statistically distinguishable at this sample size; for paired evaluations, McNemar's exact test is the appropriate reference.\n"
        )
        lines.append(
            "- The Δv proxy is the discrete-time approximation of the time integral of commanded acceleration magnitude: `Σ_i Σ_t ||u_i(t)|| Δt`. It is a control-effort / impulse metric (units of m/s), often used as a fuel proxy under constant-mass assumptions.\n"
        )
        lines.append(
            "- Identical worst-case minimum separation values (to 0.01 m) can occur when the worst-case episode is dominated by the same initial geometry; the trajectory diagnostics above report the episode index, step, and deputy pair responsible for the minimum.\n"
        )

    report_path = eval_dir / "analysis_report.md"
    report_path.write_text("".join(lines), encoding="utf-8")

    print("Wrote:")
    print(" -", eval_dir / "summary_stats.csv")
    print(" -", eval_dir / "summary_stats.json")
    print(" -", eval_dir / "analysis_report.md")


if __name__ == "__main__":
    main()
