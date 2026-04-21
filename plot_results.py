"""plot_results.py

Run:
     python3 plot_results.py --exp_name mappo_rpo_v20_run13 --episode 0

Outputs:
    outputs/<exp_name>/figures/*.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from marl_rpo.utils import ensure_dir, load_json
from marl_rpo.stats import wilson_ci



# ------------------------- Plot styling -------------------------

def set_ieee_style() -> None:

    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "font.size": 9,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.5,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,  
            "ps.fonttype": 42,
        }
    )


# ------------------------- CLI -------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--exp_name", type=str, default="mappo_rpo")
    p.add_argument("--episode", type=int, default=0, help="Episode index to plot trajectories")
    return p.parse_args()


# ------------------------- Helpers -------------------------

def _rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    """Simple rolling mean with NaN handling."""

    s = pd.Series(y)
    return s.rolling(window=window, min_periods=max(1, window // 5)).mean().to_numpy()


def _controller_order(controllers: Sequence[str]) -> list[str]:
    """Prefer a stable ordering for plots."""

    preferred = ["LQR_APF", "MAPPO"]
    ordered = [c for c in preferred if c in controllers]
    # append any others deterministically
    ordered += sorted([c for c in controllers if c not in ordered])
    return ordered


# ------------------------- Training plots -------------------------


def plot_training(train_csv: Path, out_fig_dir: Path) -> None:

    if not train_csv.exists():
        return

    df = pd.read_csv(train_csv)

    # Prefer explicit update index if available.
    x = df["update"].to_numpy() if "update" in df.columns else np.arange(len(df))

    guard_updates = []
    if "guard_event" in df.columns:
        # Only draw vertical markers for actual rollback/stop actions, not for
        # passive logger events (best_saved, collapse_detected) which otherwise
        # clutter the plot with lines that did not correspond to any weight change.
        rollback_tags = {"guard_rollback", "guard_rollback_lr_decay", "guard_stop"}
        mask = df["guard_event"].astype(str).isin(rollback_tags)
        guard_updates = x[mask].tolist() if "update" in df.columns else df.index[mask].tolist()

    def add_guard_lines(ax: plt.Axes) -> None:
        for u in guard_updates:
            ax.axvline(u, linestyle=":", linewidth=0.8)

    def smooth(y: np.ndarray, window: int = 25) -> np.ndarray:
        return pd.Series(y).rolling(window=window, min_periods=1).mean().to_numpy()

    # ---------------- Return ----------------
    if "ep_return" in df.columns:
        y = df["ep_return"].to_numpy(dtype=float)
        y_s = smooth(y, window=25)

        fig, ax = plt.subplots(figsize=(6.8, 2.6))
        ax.plot(x, y_s, label="Return (smoothed)")
        add_guard_lines(ax)

        # Mark the best target-eval checkpoint update 
        if "eval_target_sr" in df.columns:
            sr_t = df["eval_target_sr"].to_numpy(dtype=float)
            mask = ~np.isnan(sr_t)
            if bool(mask.any()):
                best_u = x[mask][int(np.argmax(sr_t[mask]))]
                ax.axvline(best_u, linestyle="--", linewidth=1.0, label="Best target SR")

        ax.set_xlabel("PPO update")
        ax.set_ylabel("Episodic return")
        ax.grid(True)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_fig_dir / "training_return.pdf")
        plt.close(fig)

    # ---------------- Success rate ----------------
    sr_train = None
    if "sr_train" in df.columns:
        sr_train = df["sr_train"].to_numpy(dtype=float)
    elif "success_rate" in df.columns:
        sr_train = df["success_rate"].to_numpy(dtype=float)

    sr_target = None
    if "eval_target_sr" in df.columns:
        sr_target = df["eval_target_sr"].to_numpy(dtype=float)
    elif "sr_target_eval" in df.columns:
        sr_target = df["sr_target_eval"].to_numpy(dtype=float)

    best_sr = df["best_target_sr"].to_numpy(dtype=float) if "best_target_sr" in df.columns else None

    if sr_train is not None:
        fig, ax = plt.subplots(figsize=(6.8, 2.6))
        ax.plot(x, smooth(sr_train, window=25), label="Success rate (train cfg)")
        add_guard_lines(ax)

        if sr_target is not None:
            mask = ~np.isnan(sr_target)
            if bool(mask.any()):
                ax.plot(
                    x[mask],
                    sr_target[mask],
                    marker="o",
                    linestyle="None",
                    markersize=3.0,
                    label="Success rate (target eval cfg)",
                )

                best_u = x[mask][int(np.argmax(sr_target[mask]))]
                ax.axvline(best_u, linestyle="--", linewidth=1.0)

        if best_sr is not None:
            ax.plot(x, best_sr, label="Best target SR (so far)")

        ax.set_xlabel("PPO update")
        ax.set_ylabel("Success rate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True)
        ax.legend(loc="best", ncols=2)
        fig.tight_layout()
        fig.savefig(out_fig_dir / "training_success_rate.pdf")
        plt.close(fig)

    # ---------------- Target-eval efficiency diagnostics ----------------
    if "eval_target_return" in df.columns:
        y = df["eval_target_return"].to_numpy(dtype=float)
        mask = ~np.isnan(y)
        if bool(mask.any()):
            fig, ax = plt.subplots(figsize=(6.8, 2.6))
            ax.plot(x[mask], y[mask], marker="o", linestyle="None", markersize=3.0, label="Target eval mean return")
            add_guard_lines(ax)

            if "best_target_return" in df.columns:
                yb = df["best_target_return"].to_numpy(dtype=float)
                ax.plot(x, yb, label="Best mean return (so far)")

            ax.set_xlabel("PPO update")
            ax.set_ylabel("Mean episodic return")
            ax.grid(True)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(out_fig_dir / "training_eval_target_return.pdf")
            plt.close(fig)

    if "eval_target_dv_proxy" in df.columns:
        y = df["eval_target_dv_proxy"].to_numpy(dtype=float)
        mask = ~np.isnan(y)
        if bool(mask.any()):
            fig, ax = plt.subplots(figsize=(6.8, 2.6))
            ax.plot(x[mask], y[mask], marker="o", linestyle="None", markersize=3.0, label="Target eval Δv proxy")
            add_guard_lines(ax)

            if "best_target_dv_proxy" in df.columns:
                yb = df["best_target_dv_proxy"].to_numpy(dtype=float)
                ax.plot(x, yb, label="Best Δv proxy (so far)")

            ax.set_xlabel("PPO update")
            ax.set_ylabel("Δv proxy")
            ax.grid(True)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(out_fig_dir / "training_eval_target_dv_proxy.pdf")
            plt.close(fig)

    # ---------------- Losses / imitation ----------------
    loss_cols = [c for c in ["actor_loss", "critic_loss", "bc_loss"] if c in df.columns]
    if len(loss_cols) > 0:
        fig, axes = plt.subplots(len(loss_cols), 1, figsize=(6.8, 1.6 * len(loss_cols)), sharex=True)
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])

        for ax, col in zip(axes, loss_cols):
            ax.plot(x, df[col].to_numpy(dtype=float))
            ax.set_ylabel(col.replace("_", " "))
            ax.grid(True)

        axes[-1].set_xlabel("PPO update")
        fig.tight_layout()
        fig.savefig(out_fig_dir / "training_losses.pdf")
        plt.close(fig)

    # ---------------- Stability diagnostics ----------------
    
    stab_cols = [
        c
        for c in ["approx_kl", "approx_kl_signed", "actor_early_stop", "entropy", "bc_coef"]
        if c in df.columns
    ]
    if len(stab_cols) > 0:
        fig, axes = plt.subplots(len(stab_cols), 1, figsize=(6.8, 1.6 * len(stab_cols)), sharex=True)
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])

        for ax, col in zip(axes, stab_cols):
            y = df[col].to_numpy(dtype=float)
            ax.plot(x, y)
            ax.set_ylabel(col.replace("_", " "))
            ax.grid(True)

            # KL can span several orders of magnitude; log scale is clearer.
            if col == "approx_kl":
                # Avoid log(0) warnings by clipping very small values.
                y_pos = np.clip(y, 1e-12, None)
                ax.lines[-1].set_ydata(y_pos)
                ax.set_yscale("log")

        axes[-1].set_xlabel("PPO update")
        fig.tight_layout()
        fig.savefig(out_fig_dir / "training_stability.pdf")
        plt.close(fig)

    # ---------------- Curriculum ----------------
    cur_cols = [c for c in ["init_offset_max", "goal_pos_tol", "goal_vel_tol", "n_random_frac", "curr_alpha"] if c in df.columns]
    if len(cur_cols) > 0:
        fig, axes = plt.subplots(len(cur_cols), 1, figsize=(6.8, 1.5 * len(cur_cols)), sharex=True)
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])

        for ax, col in zip(axes, cur_cols):
            ax.plot(x, df[col].to_numpy(dtype=float))
            ax.set_ylabel(col)
            ax.grid(True)

        axes[-1].set_xlabel("PPO update")
        fig.tight_layout()
        fig.savefig(out_fig_dir / "training_curriculum.pdf")
        plt.close(fig)


# ------------------------- Evaluation plots -------------------------

def plot_3d_trajectory(traj: Dict, out_path: Path, title: str) -> None:
    pos = traj["pos"]  # (T,N,3)
    goals = traj["goals"]  # (N,3)
    T, N, _ = pos.shape

    fig = plt.figure(figsize=(6.8, 4.5))
    ax = fig.add_subplot(111, projection="3d")

    for i in range(N):
        ax.plot(pos[:, i, 0], pos[:, i, 1], pos[:, i, 2], label=f"Deputy {i+1}")
        # Mark start and goal
        ax.scatter(pos[0, i, 0], pos[0, i, 1], pos[0, i, 2], marker="o", s=18)
        ax.scatter(goals[i, 0], goals[i, 1], goals[i, 2], marker="x", s=40)

    # Equal-ish aspect ratio 
    try:
        xyz = pos.reshape(-1, 3)
        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        spans = np.maximum(maxs - mins, 1e-6)
        ax.set_box_aspect(spans)
    except Exception:
        pass

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_timeseries(
    traj: Dict,
    out_path: Path,
    label: str,
    dt: float,
    u_max: float,
    normalized_action: bool,
    goal_pos_tol: Optional[float] = None,
    goal_vel_tol: Optional[float] = None,
    safe_radius: Optional[float] = None,
    collision_radius: Optional[float] = None,
) -> None:
    #Plot episode time histories in a unit-consistent way.
    pos = traj["pos"]
    goals = traj["goals"][None, :, :]
    vel = traj["vel"]
    minsep = traj["minsep"]
    reward = traj["reward"]

    T = pos.shape[0]
    t = np.arange(T) * dt

    pos_err_i = np.linalg.norm(pos - goals, axis=2)  # (T,N)
    vel_mag_i = np.linalg.norm(vel, axis=2)  # (T,N)

    pos_err_mean = pos_err_i.mean(axis=1)
    pos_err_max = pos_err_i.max(axis=1)

    vel_mean = vel_mag_i.mean(axis=1)
    vel_max = vel_mag_i.max(axis=1)

    if normalized_action:
        u = u_max * traj["act"]
    else:
        u = traj["u"]

    u_mag_i = np.linalg.norm(u, axis=2)  # (T,N)
    u_mean = u_mag_i.mean(axis=1)
    u_peak = u_mag_i.max(axis=1)

    # Convert acceleration to mm/s^2 
    u_mean_mm = 1.0e3 * u_mean
    u_peak_mm = 1.0e3 * u_peak
    u_max_mm = 1.0e3 * u_max

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 4.2), sharex=True)
    axs = axs.reshape(2, 2)

    # (a) Position error
    ax = axs[0, 0]
    ax.plot(t, pos_err_mean, label="mean")
    ax.plot(t, pos_err_max, label="max")
    if goal_pos_tol is not None:
        ax.axhline(goal_pos_tol, linestyle=":", linewidth=1.0, color="k", label="pos tol")
    ax.set_ylabel("Position error [m]")
    ax.set_title(f"{label}: tracking")
    ax.grid(True)
    ax.legend(loc="best")

    # (b) Speed
    ax = axs[0, 1]
    ax.plot(t, vel_mean, label="mean")
    ax.plot(t, vel_max, label="max")
    if goal_vel_tol is not None:
        ax.axhline(goal_vel_tol, linestyle=":", linewidth=1.0, color="k", label="vel tol")
    ax.set_ylabel("Speed [m/s]")
    ax.set_title(f"{label}: relative speed")
    ax.grid(True)
    ax.legend(loc="best")

    # (c) Minimum separation
    ax = axs[1, 0]
    ax.plot(t, minsep, label="min sep")
    if safe_radius is not None:
        ax.axhline(safe_radius, linestyle=":", linewidth=1.0, color="k", label="safe radius")
    if collision_radius is not None:
        ax.axhline(collision_radius, linestyle="--", linewidth=1.0, color="k", label="collision radius")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Distance [m]")
    ax.set_title(f"{label}: deputy-deputy separation")
    ax.grid(True)
    ax.legend(loc="best")

    # (d) Control magnitude
    ax = axs[1, 1]
    ax.plot(t, u_mean_mm, label="mean")
    ax.plot(t, u_peak_mm, label="max")
    # The environment clips each acceleration component to +/- u_max.
    # Therefore the *vector* norm ||u||_2 can reach sqrt(3) * u_max (3 axes).
    # I plot that limit to avoid the misleading impression that actions violate
    # the saturation.
    u_max_vec_mm = float(np.sqrt(3.0) * u_max_mm)
    ax.axhline(u_max_vec_mm, linestyle=":", linewidth=1.0, color="k", label=r"$\|u\|_2$ limit")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("|u| [mm/s²]")
    ax.set_title(f"{label}: control effort")
    ax.grid(True)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    # Reward timeseries 
    fig2, ax2 = plt.subplots(figsize=(6.8, 2.6))
    ax2.plot(t, reward)
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Reward")
    ax2.set_title(label + " (reward)")
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(out_path.with_name(out_path.stem + "_reward.pdf"))
    plt.close(fig2)



def _boxplot_metric(
    df: pd.DataFrame,
    metric: str,
    order: list[str],
    out_path: Path,
    ylabel: str,
    hline: Optional[float] = None,
    hline_label: Optional[str] = None,
) -> None:
    """Helper for consistent boxplots across Matplotlib versions."""

    import inspect

    data = [df.loc[df["controller"] == c, metric].to_numpy() for c in order]

    fig, ax = plt.subplots(figsize=(3.5, 2.6))


    sig = inspect.signature(ax.boxplot)
    kwargs = dict(showmeans=True, meanline=True, showfliers=False)
    if "tick_labels" in sig.parameters:
        kwargs["tick_labels"] = order
    else:
        kwargs["labels"] = order

    ax.boxplot(data, **kwargs)

    if hline is not None:
        ax.axhline(hline, linestyle=":", linewidth=1.0, color="k", label=hline_label)
        if hline_label is not None:
            ax.legend(loc="best")

    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)




def plot_eval_summary(metrics_csv: Path, out_fig_dir: Path, safe_radius: Optional[float] = None) -> None:
    #Generate evaluation summary figures from metrics.csv.

    if not metrics_csv.exists():
        return

    df = pd.read_csv(metrics_csv)
    controllers = sorted(df["controller"].unique().tolist())
    order = _controller_order(controllers)

    # --- Success rate (with Wilson CI) and separation ---
    grp = df.groupby("controller")["success"].agg(["sum", "count"]).loc[order]
    success_p = []
    err_lo = []
    err_hi = []
    for c in order:
        ci = wilson_ci(int(grp.loc[c, "sum"]), int(grp.loc[c, "count"]))
        success_p.append(ci.p)
        err_lo.append(ci.p - ci.lo)
        err_hi.append(ci.hi - ci.p)

    success_p = np.asarray(success_p, dtype=float)
    yerr = np.vstack([np.asarray(err_lo), np.asarray(err_hi)])

    sep_summary = df.groupby("controller").agg(
        minsep_mean=("min_separation", "mean"),
        minsep_worst=("min_separation", "min"),
    ).loc[order]

    x = np.arange(len(order))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.1, 4.6), sharex=True)

    ax1.bar(x, success_p)
    ax1.errorbar(x, success_p, yerr=yerr, fmt="none", capsize=3)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel("Success rate")
    ax1.set_title("Evaluation: success and safety")
    ax1.grid(True, axis="y")

    for i, c in enumerate(order):
        lo = success_p[i] - yerr[0, i]
        hi = success_p[i] + yerr[1, i]
        ax1.text(i, min(1.0, success_p[i] + 0.04), f"{success_p[i]:.2f}\n[{lo:.2f},{hi:.2f}]", ha="center", va="bottom", fontsize=8)

    w = 0.35
    ax2.bar(x - w / 2, sep_summary["minsep_mean"].to_numpy(), width=w, label="Mean (per-episode min)")
    ax2.bar(x + w / 2, sep_summary["minsep_worst"].to_numpy(), width=w, label="Worst case (min)")
    if safe_radius is not None:
        ax2.axhline(safe_radius, linestyle=":", linewidth=1.0, color="k", label=f"Safe radius ({safe_radius:.1f} m)")
    ax2.set_ylabel("Separation [m]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(order)
    ax2.grid(True, axis="y")
    ax2.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_fig_dir / "eval_success_and_separation.pdf")
    plt.close(fig)

    # --- Other metrics ---
    if "dv_proxy" in df.columns:
        _boxplot_metric(
            df,
            metric="dv_proxy",
            order=order,
            out_path=out_fig_dir / "eval_dv_proxy.pdf",
            ylabel=r"Δv proxy $\left(\sum_i\sum_t \|u_i\|\,\Delta t\right)$ [m/s]",
        )

    if "final_pos_err_mean" in df.columns:
        _boxplot_metric(
            df,
            metric="final_pos_err_mean",
            order=order,
            out_path=out_fig_dir / "eval_final_error.pdf",
            ylabel="Final mean position error [m]",
        )

    if "min_separation" in df.columns:
        _boxplot_metric(
            df,
            metric="min_separation",
            order=order,
            out_path=out_fig_dir / "eval_min_separation.pdf",
            ylabel="Minimum separation [m]",
            hline=safe_radius,
            hline_label=(f"Safe radius ({safe_radius:.1f} m)" if safe_radius is not None else None),
        )

    # --- Minimum-separation timing diagnostic  ---
    traj_dir = metrics_csv.parent / "trajectories"
    if traj_dir.exists():
        steps_by_ctrl = {c: [] for c in order}
        for c in order:
            tag = "mappo" if c == "MAPPO" else "lqr"
            for npz in sorted(traj_dir.glob(f"traj_{tag}_ep*.npz")):
                data = np.load(npz, allow_pickle=True)
                minsep = data["minsep"].astype(float)
                steps_by_ctrl[c].append(int(np.argmin(minsep)))

        fig2, ax = plt.subplots(figsize=(3.5, 2.6))
        data = [np.asarray(steps_by_ctrl[c], dtype=float) for c in order]
        import inspect
        sig = inspect.signature(ax.boxplot)
        kwargs = dict(showmeans=True, meanline=True, showfliers=False)
        if "tick_labels" in sig.parameters:
            kwargs["tick_labels"] = order
        else:
            kwargs["labels"] = order
        ax.boxplot(data, **kwargs)
        ax.set_ylabel("Step index of minimum separation")
        ax.grid(True, axis="y")
        fig2.tight_layout()
        fig2.savefig(out_fig_dir / "eval_minsep_step.pdf")
        plt.close(fig2)

    # --- Trade-off scatter: Δv proxy vs final error ---
    if set(["dv_proxy", "final_pos_err_mean", "success"]).issubset(set(df.columns)):
        fig3, ax = plt.subplots(figsize=(3.8, 2.8))
        for c in order:
            d = df[df.controller == c]
            ax.scatter(d["dv_proxy"].to_numpy(), d["final_pos_err_mean"].to_numpy(), s=12, label=c, alpha=0.8)
        ax.set_xlabel(r"Δv proxy [m/s]")
        ax.set_ylabel("Final mean position error [m]")
        ax.grid(True)
        ax.legend(loc="best")
        fig3.tight_layout()
        fig3.savefig(out_fig_dir / "eval_tradeoff_scatter.pdf")
        plt.close(fig3)



# ------------------------- Main -------------------------

def main() -> None:
    set_ieee_style()
    args = parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "outputs" / args.exp_name
    fig_dir = ensure_dir(out_dir / "figures")

    # Training plots
    plot_training(out_dir / "train.csv", fig_dir)

    # Eval plots
    eval_dir = out_dir / "eval"

    # Pull useful constants from config 
    dt = 1.0
    u_max = 2.0e-3
    goal_pos_tol = None
    goal_vel_tol = None
    safe_radius = None
    collision_radius = None

    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cfg = load_json(cfg_path)
        env_dict = cfg.get("env_target") or cfg.get("env") or {}

        dt = float(env_dict.get("dt", dt))
        u_max = float(env_dict.get("u_max", u_max))

        if "goal_pos_tol" in env_dict:
            goal_pos_tol = float(env_dict["goal_pos_tol"])
        if "goal_vel_tol" in env_dict:
            goal_vel_tol = float(env_dict["goal_vel_tol"])
        if "safe_radius" in env_dict:
            safe_radius = float(env_dict["safe_radius"])
        if "collision_radius" in env_dict:
            collision_radius = float(env_dict["collision_radius"])

    plot_eval_summary(eval_dir / "metrics.csv", fig_dir, safe_radius=safe_radius)

    # Trajectory plots for selected episode 
    traj_dir = eval_dir / "trajectories"
    traj_rl_path = traj_dir / f"traj_mappo_ep{args.episode:03d}.npz"
    traj_lqr_path = traj_dir / f"traj_lqr_ep{args.episode:03d}.npz"

    if traj_rl_path.exists() and traj_lqr_path.exists():
        traj_rl = dict(np.load(traj_rl_path, allow_pickle=True))
        traj_lqr = dict(np.load(traj_lqr_path, allow_pickle=True))

        plot_3d_trajectory(traj_rl, fig_dir / f"traj3d_mappo_ep{args.episode:03d}.pdf", "MAPPO trajectory")
        plot_3d_trajectory(traj_lqr, fig_dir / f"traj3d_lqr_ep{args.episode:03d}.pdf", "LQR+APF trajectory")

        plot_timeseries(
            traj_rl,
            fig_dir / f"timeseries_mappo_ep{args.episode:03d}.pdf",
            "MAPPO",
            dt,
            u_max,
            normalized_action=True,
            goal_pos_tol=goal_pos_tol,
            goal_vel_tol=goal_vel_tol,
            safe_radius=safe_radius,
            collision_radius=collision_radius,
        )

        plot_timeseries(
            traj_lqr,
            fig_dir / f"timeseries_lqr_ep{args.episode:03d}.pdf",
            "LQR+APF",
            dt,
            u_max,
            normalized_action=False,
            goal_pos_tol=goal_pos_tol,
            goal_vel_tol=goal_vel_tol,
            safe_radius=safe_radius,
            collision_radius=collision_radius,
        )

    print("Figures saved to:", fig_dir)


if __name__ == "__main__":
    main()



