
"""

Usage examples
--------------
# Aggregate multiple runs by prefix+seed list:
python scripts/aggregate_results.py --exp_prefix mappo_rpo_v11 --seeds "0 1 2 3 4"

# Aggregate explicit experiment names:
python scripts/aggregate_results.py --exp_names "mappo_rpo_v11_seed0 mappo_rpo_v11_seed1"

Outputs
-------
outputs/_aggregate/<tag>/
  - aggregate_table.csv
  - aggregate_report.md
  - aggregate_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np


# ------------------------------ Stats --------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1.0 + (z**2) / n
    center = (phat + (z**2) / (2*n)) / denom
    half = (z / denom) * math.sqrt((phat*(1-phat) + (z**2)/(4*n)) / n)
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (lo, hi)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """
    Exact two-sided McNemar p-value using the binomial distribution.

    Discordant pairs: b = (LQR=1, MAPPO=0), c = (LQR=0, MAPPO=1)
    Under H0, c ~ Binomial(n=b+c, p=0.5)
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)

    # Compute 2*P[X <= k] where X ~ Bin(n, 0.5)
    # Use exact tail; clamp to 1.0.
    tail = 0.0
    for i in range(0, k + 1):
        tail += math.comb(n, i) * (0.5**n)
    p = min(1.0, 2.0 * tail)
    return p


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 123,
) -> Tuple[float, float, float]:
    """
    Paired bootstrap CI for mean(a - b).
    Returns (mean_diff, lo, hi).
    """
    rng = np.random.default_rng(seed)
    assert a.shape == b.shape
    d = a - b
    mean_diff = float(d.mean())
    n = d.shape[0]
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(d[idx].mean())
    alpha = (1 - ci) / 2
    lo = float(np.quantile(boots, alpha))
    hi = float(np.quantile(boots, 1 - alpha))
    return mean_diff, lo, hi


# ------------------------------ Data loading ---------------------------------

EPISODE_KEY_CANDIDATES = [
    "episode_seed",
    "ep_seed",
    "episode_id",
    "episode",
    "ep",
    "trial",
    "idx",
]

def detect_episode_key(df: pd.DataFrame) -> Optional[str]:
    for k in EPISODE_KEY_CANDIDATES:
        if k in df.columns:
            return k
    return None


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # success
    if "success" not in df.columns:
        for cand in ["success_mean", "is_success", "done_success"]:
            if cand in df.columns:
                df["success"] = df[cand]
                break

    # final position error
    if "final_pos_err" not in df.columns:
        for cand in ["final_pos_err_mean", "final_error", "terminal_pos_err", "final_pos_error"]:
            if cand in df.columns:
                df["final_pos_err"] = df[cand]
                break

    # steps
    if "steps" not in df.columns:
        for cand in ["ep_len", "episode_len", "len", "length"]:
            if cand in df.columns:
                df["steps"] = df[cand]
                break

    # dv proxy
    if "dv_proxy" not in df.columns:
        for cand in ["dv", "dv_effort", "delta_v_proxy", "control_effort"]:
            if cand in df.columns:
                df["dv_proxy"] = df[cand]
                break

    # min separation
    if "min_separation" not in df.columns:
        for cand in ["min_sep", "min_sep_m", "min_dist", "min_distance"]:
            if cand in df.columns:
                df["min_separation"] = df[cand]
                break

    return df


def load_metrics(exp_name: str, outputs_root: Path) -> pd.DataFrame:
    metrics_path = outputs_root / exp_name / "eval" / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.csv for {exp_name}: {metrics_path}")
    df = pd.read_csv(metrics_path)
    df = standardize_columns(df)

    required = ["controller", "success", "final_pos_err", "dv_proxy", "steps", "min_separation"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{exp_name} metrics.csv missing columns: {missing}\nColumns: {list(df.columns)}")

    df["controller"] = df["controller"].astype(str)
    return df


def pair_by_episode(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Create a paired dataframe with one row per episode and columns for each controller.

    """
    episode_key = detect_episode_key(df)

    if episode_key is not None:
        key = episode_key
        pairing_method = f"by '{key}' column"
        # pivot to wide format by controller
        w = df.pivot_table(index=key, columns="controller", values=["success","final_pos_err","dv_proxy","steps","min_separation"], aggfunc="first")
        # flatten columns
        w.columns = [f"{metric}__{ctrl}" for metric, ctrl in w.columns]
        w = w.reset_index().rename(columns={key: "pair_id"})
        return w, pairing_method

    # pair by within-controller order
    pairing_method = "by within-controller row order (fallback)"
    # sort by controller then keep original order
    df2 = df.copy().reset_index(drop=False).rename(columns={"index":"row_index"})
    df2["pair_id"] = df2.groupby("controller").cumcount()
    w = df2.pivot_table(index="pair_id", columns="controller", values=["success","final_pos_err","dv_proxy","steps","min_separation"], aggfunc="first")
    w.columns = [f"{metric}__{ctrl}" for metric, ctrl in w.columns]
    w = w.reset_index()
    return w, pairing_method


# ------------------------------ Aggregation ----------------------------------

@dataclass
class ControllerStats:
    controller: str
    n: int
    success_rate: float
    success_ci_lo: float
    success_ci_hi: float
    final_pos_err_mean: float
    dv_proxy_mean: float
    steps_mean: float
    min_sep_mean: float
    min_sep_min: float


def compute_controller_stats(df: pd.DataFrame) -> List[ControllerStats]:
    out: List[ControllerStats] = []
    for ctrl, g in df.groupby("controller"):
        n = int(len(g))
        k = int(g["success"].sum())
        sr = float(k / n) if n else float("nan")
        lo, hi = wilson_ci(k, n)
        out.append(
            ControllerStats(
                controller=str(ctrl),
                n=n,
                success_rate=sr,
                success_ci_lo=lo,
                success_ci_hi=hi,
                final_pos_err_mean=float(g["final_pos_err"].mean()),
                dv_proxy_mean=float(g["dv_proxy"].mean()),
                steps_mean=float(g["steps"].mean()),
                min_sep_mean=float(g["min_separation"].mean()),
                min_sep_min=float(g["min_separation"].min()),
            )
        )
    return out


def compute_paired_success_tests(paired: pd.DataFrame, ctrl_a: str, ctrl_b: str) -> Dict[str, float]:
    """
    McNemar test on paired success (0/1).
    """
    a = paired[f"success__{ctrl_a}"].astype(int).to_numpy()
    b = paired[f"success__{ctrl_b}"].astype(int).to_numpy()
    # discordant counts
    # b_count: a=1,b=0 ; c_count: a=0,b=1
    b_count = int(((a == 1) & (b == 0)).sum())
    c_count = int(((a == 0) & (b == 1)).sum())
    p = mcnemar_exact_pvalue(b_count, c_count)
    return {"b_LQRwins": b_count, "c_MAPPOwins": c_count, "p_mcnemar_exact": float(p)}


def find_controller_names(df: pd.DataFrame) -> Tuple[str, str]:
    """
    Heuristic to pick two controllers: one LQR-like and one MAPPO-like.
    """
    ctrls = sorted(df["controller"].unique().tolist())
    # find mapppo
    mappo = None
    lqr = None
    for c in ctrls:
        if "MAPPO" in c.upper():
            mappo = c
        if "LQR" in c.upper():
            lqr = c
    if lqr is None or mappo is None:
        if len(ctrls) != 2:
            raise ValueError(f"Expected two controllers (LQR, MAPPO). Found: {ctrls}")
        return ctrls[0], ctrls[1]
    return lqr, mappo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_root", default="outputs", help="Outputs directory (default: outputs)")
    ap.add_argument("--exp_prefix", default=None, help="Experiment prefix, e.g., mappo_rpo_v11")
    ap.add_argument("--seeds", default=None, help='Space-separated list of training seeds, e.g., "0 1 2 3 4"')
    ap.add_argument("--exp_names", default=None, help='Space-separated explicit exp names')
    ap.add_argument("--tag", default=None, help="Tag name for aggregate output folder")
    ap.add_argument("--paired_test", default="mc_nemar", choices=["mc_nemar", "none"])
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--bootstrap_seed", type=int, default=123)
    args = ap.parse_args()

    outputs_root = Path(args.outputs_root)

    # Build experiment list
    exp_names: List[str] = []
    if args.exp_names:
        exp_names = args.exp_names.strip().split()
    elif args.exp_prefix and args.seeds:
        seeds = args.seeds.strip().split()
        exp_names = [f"{args.exp_prefix}_seed{s}" for s in seeds]
    elif args.exp_prefix:
        # attempt to auto-discover
        exp_names = sorted([p.name for p in outputs_root.iterdir() if p.is_dir() and p.name.startswith(args.exp_prefix)])
    else:
        raise SystemExit("Provide --exp_names or (--exp_prefix and --seeds)")

    if not exp_names:
        raise SystemExit("No experiments found to aggregate.")

    tag = args.tag or (args.exp_prefix or "custom")
    out_dir = outputs_root / "_aggregate" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    per_run_rows = []
    paired_reports = []
    pairing_methods = {}

    for exp in exp_names:
        df = load_metrics(exp, outputs_root)
        ctrls_stats = compute_controller_stats(df)
        # store per controller
        for st in ctrls_stats:
            per_run_rows.append({
                "exp_name": exp,
                "controller": st.controller,
                "n": st.n,
                "success_rate": st.success_rate,
                "success_ci_lo": st.success_ci_lo,
                "success_ci_hi": st.success_ci_hi,
                "final_pos_err_mean": st.final_pos_err_mean,
                "dv_proxy_mean": st.dv_proxy_mean,
                "steps_mean": st.steps_mean,
                "min_sep_mean": st.min_sep_mean,
                "min_sep_min": st.min_sep_min,
            })

        # paired tests 
        paired, method = pair_by_episode(df)
        pairing_methods[exp] = method

        # determine controller names for paired compare
        lqr, mappo = find_controller_names(df)
        needed_cols = [f"success__{lqr}", f"success__{mappo}"]
        if all(c in paired.columns for c in needed_cols):
            if args.paired_test == "mc_nemar":
                rep = compute_paired_success_tests(paired, lqr, mappo)
            else:
                rep = {}
            # paired bootstrap for diffs
            # success diff
            a = paired[f"success__{mappo}"].astype(float).to_numpy()
            b = paired[f"success__{lqr}"].astype(float).to_numpy()
            d_sr, lo_sr, hi_sr = paired_bootstrap_diff(a, b, n_boot=args.bootstrap, seed=args.bootstrap_seed)

            # dv diff
            d_dv, lo_dv, hi_dv = paired_bootstrap_diff(
                paired[f"dv_proxy__{mappo}"].astype(float).to_numpy(),
                paired[f"dv_proxy__{lqr}"].astype(float).to_numpy(),
                n_boot=args.bootstrap,
                seed=args.bootstrap_seed + 1,
            )

            # final err diff
            d_fe, lo_fe, hi_fe = paired_bootstrap_diff(
                paired[f"final_pos_err__{mappo}"].astype(float).to_numpy(),
                paired[f"final_pos_err__{lqr}"].astype(float).to_numpy(),
                n_boot=args.bootstrap,
                seed=args.bootstrap_seed + 2,
            )

            paired_reports.append({
                "exp_name": exp,
                "pairing_method": method,
                "controller_lqr": lqr,
                "controller_mappo": mappo,
                **rep,
                "diff_success_mappo_minus_lqr": d_sr,
                "diff_success_ci_lo": lo_sr,
                "diff_success_ci_hi": hi_sr,
                "diff_dvproxy_mappo_minus_lqr": d_dv,
                "diff_dvproxy_ci_lo": lo_dv,
                "diff_dvproxy_ci_hi": hi_dv,
                "diff_finalerr_mappo_minus_lqr": d_fe,
                "diff_finalerr_ci_lo": lo_fe,
                "diff_finalerr_ci_hi": hi_fe,
            })

    per_run = pd.DataFrame(per_run_rows)
    per_run.to_csv(out_dir / "aggregate_table_per_run.csv", index=False)

    paired_df = pd.DataFrame(paired_reports)
    paired_df.to_csv(out_dir / "paired_tests_per_run.csv", index=False)

    # Aggregate across seeds (mean±std per controller)
    agg = per_run.groupby("controller").agg(
        n_runs=("exp_name", "nunique"),
        success_rate_mean=("success_rate", "mean"),
        success_rate_std=("success_rate", "std"),
        final_pos_err_mean=("final_pos_err_mean", "mean"),
        final_pos_err_std=("final_pos_err_mean", "std"),
        dv_proxy_mean=("dv_proxy_mean", "mean"),
        dv_proxy_std=("dv_proxy_mean", "std"),
        steps_mean=("steps_mean", "mean"),
        steps_std=("steps_mean", "std"),
        min_sep_mean=("min_sep_mean", "mean"),
        min_sep_std=("min_sep_mean", "std"),
        min_sep_min_mean=("min_sep_min", "mean"),
        min_sep_min_std=("min_sep_min", "std"),
    ).reset_index()
    agg.to_csv(out_dir / "aggregate_table_across_seeds.csv", index=False)

    # Create a short markdown report
    md_lines = []
    md_lines.append(f"# Multi-seed Aggregate Report ({tag})\n")
    md_lines.append("## What was aggregated?\n")
    md_lines.append(f"- Experiments: {', '.join(exp_names)}\n")
    md_lines.append("- For each experiment, we read `outputs/<exp>/eval/metrics.csv`.\n")
    md_lines.append("- We report per-controller metrics and paired tests (MAPPO vs LQR) per run.\n\n")

    md_lines.append("## Aggregate across training seeds (mean ± std)\n")
    md_lines.append(agg.to_markdown(index=False))
    md_lines.append("\n\n")

    if not paired_df.empty:
        md_lines.append("## Paired success comparison (per run)\n")
        md_lines.append("Because LQR and MAPPO are evaluated on the same initial conditions, success outcomes are paired.\n")
        md_lines.append("We use McNemar's exact test on discordant pairs and paired bootstrap CIs for metric differences.\n\n")
        md_lines.append(paired_df.to_markdown(index=False))
        md_lines.append("\n\n")

    md_lines.append("## Notes for write-up\n")
    md_lines.append("- If McNemar p-values are large, report that the SR difference is not statistically significant at this sample size.\n")
    md_lines.append("- Use the paired bootstrap CI as an effect-size estimate for SR difference.\n")
    md_lines.append("- If `min_sep_min` values look identical after rounding, check `paired_tests_per_run.csv` and consider reporting more decimals or adding 'min_sep_step'.\n")

    (out_dir / "aggregate_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    summary = {
        "tag": tag,
        "exp_names": exp_names,
        "pairing_methods": pairing_methods,
        "aggregate_across_seeds": agg.to_dict(orient="records"),
    }
    (out_dir / "aggregate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[OK] Wrote aggregate outputs to: {out_dir}")


if __name__ == "__main__":
    main()
