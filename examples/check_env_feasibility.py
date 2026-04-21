"""examples/check_env_feasibility.py

Quick diagnostic for *reachability* and *task scaling* in the multi-spacecraft RPO environment.


Run:
    python examples/check_env_feasibility.py --n_samples 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from marl_rpo.env import EnvConfig, MultiSpacecraftRPOEnv
from marl_rpo.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n_samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="outputs/feasibility_demo")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = ensure_dir(_ROOT / args.out)

    cfg = EnvConfig()
    env = MultiSpacecraftRPOEnv(cfg, seed=args.seed)

    d_slot_all = []
    d_chief_min = []
    min_sep = []

    for _ in range(args.n_samples):
        env.reset()
        x0 = env.get_state()[:, 0:3]
        g = env.get_goals()

        d_slot = np.linalg.norm(x0 - g, axis=1)
        d_slot_all.append(d_slot)

        d_chief = np.linalg.norm(x0, axis=1)
        d_chief_min.append(float(np.min(d_chief)))

        # Pairwise separation
        diff = x0[:, None, :] - x0[None, :, :]
        D = np.linalg.norm(diff, axis=2) + np.eye(cfg.n_deputies) * 1e9
        min_sep.append(float(np.min(D)))

    d_slot_all = np.concatenate(d_slot_all, axis=0)
    d_chief_min = np.asarray(d_chief_min)
    min_sep = np.asarray(min_sep)

    T = cfg.max_steps * cfg.dt
    # Two simple 1D kinematic upper bounds:
    #   (1) No-stop bound (accelerate for all T):      d_max = 0.5 * u_max * T^2
    #   (2) Stop-at-end bound (bang-bang, v(T)=0):      d_max = 0.25 * u_max * T^2
    # The second bound is more relevant when the success condition requires small terminal speed.
    d_max_no_stop = 0.5 * cfg.u_max * T * T
    d_max_stop = 0.25 * cfg.u_max * T * T

    # Intermediate bound when the terminal speed is allowed to be <= goal_vel_tol.
    # (Derivation: bang-bang with v_f = v_tol yields d = 0.25*a*T^2 + 0.5*v_tol*T - v_tol^2/(4a)).
    v_tol = float(cfg.goal_vel_tol)
    a = float(cfg.u_max)
    v_tol_eff = min(v_tol, a * T)
    d_max_vtol = 0.25 * a * T * T + 0.5 * v_tol_eff * T - (v_tol_eff * v_tol_eff) / (4.0 * a + 1e-12)

    print("--- Environment feasibility quick-check ---")
    print(f"n_deputies        : {cfg.n_deputies}")
    print(f"dt, max_steps     : {cfg.dt:.3f} s, {cfg.max_steps}  (T = {T:.1f} s)")
    print(f"u_max             : {cfg.u_max:.4g} m/s^2")
    print(f"init_offset range : [{cfg.init_offset_min:.1f}, {cfg.init_offset_max:.1f}] m")
    print(f"goal tolerance    : {cfg.goal_pos_tol:.2f} m, {cfg.goal_vel_tol:.2f} m/s")
    print()
    print("Initial distance-to-slot (aggregated over deputies):")
    print(f"  mean ± std : {np.mean(d_slot_all):.2f} ± {np.std(d_slot_all):.2f} m")
    print(f"  min / max  : {np.min(d_slot_all):.2f} / {np.max(d_slot_all):.2f} m")
    print()
    print("t=0 safety statistics:")
    print(f"  min chief distance (mean): {np.mean(d_chief_min):.2f} m")
    print(f"  min separation    (mean): {np.mean(min_sep):.2f} m")
    print()
    print("Order-of-magnitude 1D kinematic bounds (sanity checks):")
    print(f"  no-stop bound        : 0.5*u_max*T^2 = {d_max_no_stop:.1f} m")
    print(f"  stop-at-end bound    : 0.25*u_max*T^2 = {d_max_stop:.1f} m")
    print(f"  v(T)<=v_tol bound    : {d_max_vtol:.1f} m  (v_tol={v_tol:.2f} m/s)")
    print("  (These ignore HCW coupling; they are meant only as reachability sanity bounds.)")

    # Histogram for reporting
    fig = plt.figure()
    plt.hist(d_slot_all, bins=40)
    plt.axvline(d_max_stop, linestyle="--", linewidth=1.5, label=r"$0.25\,u_{max}T^2$ (stop-at-end)")
    plt.axvline(d_max_vtol, linestyle=":", linewidth=1.5, label=r"$d_{max}(v_{tol})$")
    plt.xlabel("Initial distance to assigned slot [m]")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "init_distance_hist.pdf")
    plt.close(fig)

    print("Saved figure:", out_dir / "init_distance_hist.pdf")


if __name__ == "__main__":
    main()


