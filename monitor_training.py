"""monitor_training.py

Read a training CSV file and print a concise summary.

Usage:
    python monitor_training.py --exp_name mappo_rpo_v20_run13
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--exp_name", type=str, required=True)
    p.add_argument(
        "--tail",
        type=int,
        default=10,
        help="Number of evaluation rows to display (0 = show all).",
    )
    return p.parse_args()


def fmt(v, fmt_str: str = ".3f") -> str:
    try:
        f = float(v)
        if math.isnan(f):
            return "  —  "
        return format(f, fmt_str)
    except Exception:
        return str(v)


def main() -> None:
    args = parse_args()
    csv_path = Path("outputs") / args.exp_name / "train.csv"
    if not csv_path.exists():
        print(f"[ERROR] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    total = len(df)
    last = df.iloc[-1]

    print("=" * 72)
    print(f"  EXP: {args.exp_name}   ({total} updates completed)")
    print("=" * 72)

    # Infer the critic-only phase from rows with zero actor loss.
    critic_only_rows = df[df["actor_loss"] == 0.0]
    ppo_start = int(critic_only_rows["update"].max()) + 1 if len(critic_only_rows) > 0 else 1

    current_update = int(last["update"])
    in_critic_phase = current_update < ppo_start
    phase = "CRITIC-ONLY (actor frozen)" if in_critic_phase else "PPO (actor active)"
    print(f"\n  Current phase: {phase}")
    if not in_critic_phase:
        print(f"  PPO started  : update {ppo_start}")

    print(f"\n  Critic loss  : {fmt(last['critic_loss'])}  (initial: {fmt(df['critic_loss'].iloc[0])})")
    print(f"  Actor loss   : {fmt(last['actor_loss'])}")
    print(f"  Entropy      : {fmt(last['entropy'])}")
    print(f"  Approx KL    : {fmt(last['approx_kl'])}")
    print(f"  BC coef      : {fmt(last['bc_coef'])}")
    print(f"  Curr alpha   : {fmt(last['curr_alpha'])}")
    print(f"  ep_len       : {fmt(last['ep_len'], '.1f')}  (timeout=300)")
    print(f"  ep_return    : {fmt(last['ep_return'], '.1f')}")

    alphas = df["curr_alpha"].dropna()
    max_alpha = float(alphas.max())
    min_alpha = float(alphas.min())
    print(f"\n  Curriculum   : alpha {min_alpha:.3f} -> {max_alpha:.3f}  (target: 1.0)")

    eval_df = df[df["eval_curr_sr"].notna() & (df["eval_curr_sr"] != "nan")].copy()
    try:
        eval_df["eval_curr_sr"] = eval_df["eval_curr_sr"].astype(float)
        eval_df = eval_df[eval_df["eval_curr_sr"].notna()]
    except Exception:
        eval_df = pd.DataFrame()

    if len(eval_df) > 0:
        print(f"\n  {'Update':>6}  {'eval_curr_sr':>12}  {'eval_target_sr':>14}  {'ep_len':>7}  {'critic_loss':>11}  {'bc_coef':>8}")
        print("  " + "-" * 68)
        rows_to_show = eval_df if args.tail == 0 else eval_df.tail(args.tail)
        for _, row in rows_to_show.iterrows():
            sr_curr = fmt(row.get("eval_curr_sr", float("nan")), ".2f")
            sr_tgt = fmt(row.get("eval_target_sr", float("nan")), ".2f")
            ep_l = fmt(row.get("ep_len", float("nan")), ".0f")
            c_loss = fmt(row.get("critic_loss", float("nan")), ".4f")
            bc = fmt(row.get("bc_coef", float("nan")), ".4f")
            upd = int(row["update"])
            print(f"  {upd:>6}  {sr_curr:>12}  {sr_tgt:>14}  {ep_l:>7}  {c_loss:>11}  {bc:>8}")

    print("\n  HEALTH CHECKS:")
    issues = []
    warnings = []

    critic_last = float(last["critic_loss"])
    if critic_last > 1.0:
        issues.append(f"Critic loss is still high: {critic_last:.3f}  (expected convergence is < 0.5)")
    else:
        print(f"  ✓  Critic converged: loss={critic_last:.4f}")

    ep_len_last = float(last["ep_len"])
    if ep_len_last >= 299:
        issues.append(f"ep_len={ep_len_last:.0f}: all episodes hit the time limit. The policy is not finishing the task.")
    elif ep_len_last > 200:
        warnings.append(f"ep_len={ep_len_last:.0f}: most episodes end close to the time limit.")
    else:
        print(f"  ✓  Episodes are finishing: ep_len={ep_len_last:.0f}")

    entropy_vals = df["entropy"].dropna().unique()
    if len(entropy_vals) == 1:
        print(f"  ✓  Entropy is fixed: {float(entropy_vals[0]):.6f} (freeze_log_std=True)")
    else:
        entropy_std = float(df["entropy"].std())
        if entropy_std < 0.001:
            print(f"  ✓  Entropy is stable: std={entropy_std:.6f}")
        else:
            warnings.append(f"Entropy varies noticeably (std={entropy_std:.4f}); check freeze_log_std if this is unexpected.")

    if max_alpha <= min_alpha + 0.01 and total > 200:
        issues.append(f"Curriculum is not advancing: alpha={max_alpha:.3f} (did eval_curr_sr ever exceed 0.85?)")
    else:
        print(f"  ✓  Curriculum advanced: {min_alpha:.2f} -> {max_alpha:.2f}")

    if len(eval_df) >= 5:
        last5_sr = eval_df["eval_curr_sr"].tail(5).astype(float).values
        mean_sr = float(np.nanmean(last5_sr))
        if mean_sr < 0.05:
            issues.append(f"Mean of the last five eval_curr_sr values is {mean_sr:.2f}; the policy is not learning reliably.")
        elif mean_sr < 0.5:
            warnings.append(f"Mean of the last five eval_curr_sr values is low: {mean_sr:.2f}")
        else:
            print(f"  ✓  Mean of last five eval_curr_sr values: {mean_sr:.2f}")

    if issues:
        print()
        for iss in issues:
            print(f"  ✗  ISSUE: {iss}")
    if warnings:
        print()
        for w in warnings:
            print(f"  !  WARNING: {w}")

    if not issues and not warnings:
        print("\n  Overall status: HEALTHY — training is progressing normally.")
    elif not issues:
        print("\n  Overall status: WARNINGS PRESENT — training is usable but should be watched.")
    else:
        print("\n  Overall status: CRITICAL ISSUE — stop and inspect the run.")

    print("=" * 72)

    print("\nEVALUATION COMMANDS:")
    ckpt_best = f"outputs/{args.exp_name}/checkpoints/policy_best.pt"
    ckpt_last = f"outputs/{args.exp_name}/checkpoints/policy_latest.pt"
    print(f"\n  # Full evaluation with the best checkpoint (MAPPO vs LQR):")
    print(f"  python eval_policy.py --exp_name {args.exp_name} --checkpoint {ckpt_best} --n_episodes 50 --deterministic")
    print(f"\n  # Evaluation with the latest checkpoint:")
    print(f"  python eval_policy.py --exp_name {args.exp_name} --checkpoint {ckpt_last} --n_episodes 50 --deterministic")
    print(f"\n  # Trajectory plots (episode 0):")
    print(f"  python plot_results.py --exp_name {args.exp_name} --episode 0")
    print()


if __name__ == "__main__":
    main()
