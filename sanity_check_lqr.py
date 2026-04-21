"""sanity_check_lqr.py

Quick feasibility / baseline check for the multi-spacecraft RPO environment.

Example:
    python sanity_check_lqr.py --episodes 100 --seed 7

"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from marl_rpo.env import EnvConfig, MultiSpacecraftRPOEnv
from marl_rpo.controllers import LQRConfig, LQRWithPotentialFieldController
from marl_rpo.utils import set_seed, ensure_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_csv", action="store_true", help="Save per-episode metrics to outputs/sanity_lqr/")
    return p.parse_args()


def rollout_lqr(env: MultiSpacecraftRPOEnv, reset_seed: int) -> dict:
    obs, _ = env.reset(seed=reset_seed)
    model = env.get_discrete_model()
    goals = env.get_goals()

    ctrl_cfg = LQRConfig(
        safe_radius=env.cfg.safe_radius,
        keep_out_radius=env.cfg.keep_out_radius,
        u_max=env.cfg.u_max,
    )
    ctrl = LQRWithPotentialFieldController(model=model, cfg=ctrl_cfg)

    terminated = False
    truncated = False
    term_reason = "IN_PROGRESS"

    traj_minsep = []
    traj_u = []
    traj_pos = []

    while not (terminated or truncated):
        x = env.get_state()
        u = ctrl.act(x, goals)  # (N,3) m/s^2
        a = np.clip(u / env.cfg.u_max, -1.0, 1.0).astype(np.float32)

        obs, r, terminated, truncated, info = env.step(a)

        traj_minsep.append(info.get("min_separation", np.nan))
        traj_u.append(u.astype(np.float32))
        traj_pos.append(env.get_state()[:, 0:3].astype(np.float32))
        term_reason = info.get("term_reason", term_reason)

    pos = np.array(traj_pos)
    goals = env.get_goals()[None, :, :]
    final_err = float(np.mean(np.linalg.norm(pos[-1] - goals[0], axis=1)))

    dv_proxy = float(np.sum(np.linalg.norm(np.array(traj_u), axis=2)) * env.cfg.dt)
    minsep = float(np.min(traj_minsep)) if len(traj_minsep) else np.nan
    success = 1.0 if term_reason == "SUCCESS" else 0.0

    return {
        "success": success,
        "term_reason": term_reason,
        "final_pos_err_mean": final_err,
        "min_separation": minsep,
        "dv_proxy": dv_proxy,
        "steps": float(pos.shape[0]),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    env_cfg = EnvConfig()  # default scenario
    env = MultiSpacecraftRPOEnv(env_cfg, seed=args.seed)

    rows = []
    for ep in range(args.episodes):
        rows.append(rollout_lqr(env, reset_seed=args.seed + ep))

    df = pd.DataFrame(rows)
    sr = float(df["success"].mean())
    mean_err = float(df["final_pos_err_mean"].mean())
    mean_steps = float(df["steps"].mean())
    min_minsep = float(df["min_separation"].min())

    print("\nLQR+APF Sanity Check Summary")
    print("----------------------------")
    print(f"Episodes        : {args.episodes}")
    print(f"Success rate    : {sr:.3f}")
    print(f"Final pos err   : {mean_err:.3f} m (mean)")
    print(f"Steps           : {mean_steps:.1f} (mean)")
    print(f"Min separation  : {min_minsep:.3f} m (min)")

    if args.save_csv:
        out_dir = ensure_dir(Path(__file__).resolve().parent / "outputs" / "sanity_lqr")
        df.to_csv(out_dir / "metrics_lqr.csv", index=False)
        print(f"Saved per-episode metrics to: {out_dir}")


if __name__ == "__main__":
    main()



