"""eval_policy.py

Evaluate a trained MAPPO policy and compare against an LQR+APF baseline.

Run:
     python3 eval_policy.py --exp_name mappo_rpo_v20_run13 --which latest --n_episodes 200 --seed 123 --deterministic
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import trange

from marl_rpo.env import EnvConfig, MultiSpacecraftRPOEnv
from marl_rpo.mappo import MAPPO, PPOHyperParams
from marl_rpo.controllers import LQRConfig, LQRWithPotentialFieldController
from marl_rpo.utils import ensure_dir, load_json, save_json, set_global_seeds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--exp_name", type=str, default="mappo_rpo")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Optional explicit checkpoint path. If omitted, uses outputs/<exp_name>/checkpoints/<which>.pt.")
    p.add_argument("--which", type=str, default="latest", choices=["latest", "best", "bc"],
                   help="Which checkpoint to evaluate when --checkpoint is not provided.")
    p.add_argument("--seed", type=int, default=123)
    # Accept both "--n_episodes" (preferred) and a shorter "--episodes" alias.
    p.add_argument("--n_episodes", "--episodes", dest="n_episodes", type=int, default=50)
    p.add_argument("--deterministic", action="store_true", help="Use tanh(mu) instead of sampling")
    return p.parse_args()


@torch.no_grad()
def act_deterministic(agent: MAPPO, local_obs: np.ndarray) -> np.ndarray:
    """Deterministic policy: a = tanh(mu(o))."""
    obs_t = torch.as_tensor(local_obs, dtype=torch.float32, device=agent.device)
    flat = obs_t.reshape(-1, agent.obs_dim)
    mu, _ = agent.actor(flat)
    a = torch.tanh(mu)
    a = a.reshape(*obs_t.shape[:-1], agent.act_dim)
    return a.cpu().numpy()


def rollout_policy(env: MultiSpacecraftRPOEnv, agent: MAPPO, deterministic: bool, reset_seed: int | None = None) -> Dict[str, Any]:
    #Execute one episode with the MAPPO policy and return a trajectory dictionary.
    obs, info0 = env.reset(seed=reset_seed)

    # Save the initial geometry (before any control) for safety diagnostics
    x0 = env.get_state()
    pos0 = x0[:, 0:3].copy()

    traj_pos = []
    traj_vel = []
    traj_act = []
    traj_reward = []
    traj_minsep = []

    terminated = False
    truncated = False
    term_reason = "IN_PROGRESS"

    while not (terminated or truncated):
        local = obs["local_obs"][None, ...]  # (1,N,obs)
        if deterministic:
            a = act_deterministic(agent, local)[0]
        else:
            a, _logp = agent.act(local)
            a = a[0]

        obs, r, terminated, truncated, info = env.step(a)

        x = env.get_state()
        pos = x[:, 0:3]
        vel = x[:, 3:6]

        traj_pos.append(pos)
        traj_vel.append(vel)
        traj_act.append(a)
        traj_reward.append(r)
        traj_minsep.append(info.get("min_separation", np.nan))

        term_reason = info.get("term_reason", term_reason)

    traj = {
        "pos0": pos0.astype(np.float32),
        "pos": np.array(traj_pos, dtype=np.float32),
        "vel": np.array(traj_vel, dtype=np.float32),
        "act": np.array(traj_act, dtype=np.float32),
        "reward": np.array(traj_reward, dtype=np.float32),
        "minsep": np.array(traj_minsep, dtype=np.float32),
        "goals": env.get_goals().astype(np.float32),
        "term_reason": term_reason,
    }
    return traj


def rollout_lqr(env: MultiSpacecraftRPOEnv, reset_seed: int | None = None) -> Dict[str, Any]:
    #Execute one episode with the LQR+APF baseline and return a trajectory dictionary.
    obs, _ = env.reset(seed=reset_seed)
    x0 = env.get_state()
    pos0 = x0[:, 0:3].copy()
    model = env.get_discrete_model()
    goals = env.get_goals()

    lqr_cfg = LQRConfig(
        safe_radius=env.cfg.safe_radius,
        keep_out_radius=env.cfg.keep_out_radius,
        u_max=env.cfg.u_max,
    )
    ctrl = LQRWithPotentialFieldController(model=model, cfg=lqr_cfg)

    traj_pos = []
    traj_vel = []
    traj_u = []
    traj_reward = []
    traj_minsep = []

    terminated = False
    truncated = False
    term_reason = "IN_PROGRESS"

    while not (terminated or truncated):
        x = env.get_state()
        u = ctrl.act(x, goals)  # (N,3) in m/s^2
        # Convert to normalized action in [-1,1]
        a = np.clip(u / env.cfg.u_max, -1.0, 1.0).astype(np.float32)

        obs, r, terminated, truncated, info = env.step(a)

        x2 = env.get_state()
        traj_pos.append(x2[:, 0:3])
        traj_vel.append(x2[:, 3:6])
        traj_u.append(u.astype(np.float32))
        traj_reward.append(r)
        traj_minsep.append(info.get("min_separation", np.nan))

        term_reason = info.get("term_reason", term_reason)

    traj = {
        "pos0": pos0.astype(np.float32),
        "pos": np.array(traj_pos, dtype=np.float32),
        "vel": np.array(traj_vel, dtype=np.float32),
        "u": np.array(traj_u, dtype=np.float32),
        "reward": np.array(traj_reward, dtype=np.float32),
        "minsep": np.array(traj_minsep, dtype=np.float32),
        "goals": env.get_goals().astype(np.float32),
        "term_reason": term_reason,
    }
    return traj


def summarize_episode(traj: Dict[str, Any], dt: float, u_max: float, uses_normalized_action: bool = True) -> Dict[str, float]:
    #Compute scalar summary metrics from a single episode trajectory.
    term = traj["term_reason"]
    success = 1.0 if term == "SUCCESS" else 0.0

    pos = traj["pos"]  # (T,N,3)
    goals = traj["goals"][None, :, :]  # (1,N,3)

    final_err = float(np.mean(np.linalg.norm(pos[-1] - goals[0], axis=1)))
    minsep = float(np.min(traj["minsep"])) if len(traj["minsep"]) > 0 else np.nan

    # Δv proxy: integral of acceleration norm
    if uses_normalized_action:
        u = u_max * traj["act"]  # (T,N,3)
    else:
        u = traj["u"]  #  m/s^2

    dv = float(np.sum(np.linalg.norm(u, axis=2)) * dt)
    ret = float(np.sum(traj["reward"]))

    return {
        "success": success,
        "term_reason": term,
        "final_pos_err_mean": final_err,
        "min_separation": minsep,
        "dv_proxy": dv,
        "episode_return": ret,
        "steps": float(pos.shape[0]),
    }


def main() -> None:
    #Entry point: evaluate a trained MAPPO checkpoint against the LQR+APF baseline.
    args = parse_args()
    set_global_seeds(args.seed)

    base_dir = Path(__file__).resolve().parent
    out_dir = ensure_dir(base_dir / "outputs" / args.exp_name / "eval")
    ensure_dir(out_dir / "trajectories")

    cfg_path = base_dir / "outputs" / args.exp_name / "config.json"
    if cfg_path.exists():
        cfg = load_json(cfg_path)
        env_dict = cfg.get("env_target") or cfg.get("env")
        if env_dict is None:
            raise KeyError(f"config.json missing env specification: {cfg_path}")

        env_cfg = EnvConfig(**env_dict)
        hp = PPOHyperParams(**cfg["ppo"])
    else:
        env_cfg = EnvConfig()
        hp = PPOHyperParams()

    env_rl = MultiSpacecraftRPOEnv(env_cfg, seed=args.seed)
    env_lqr = MultiSpacecraftRPOEnv(env_cfg, seed=args.seed)

    # Build agent
    obs0, _ = env_rl.reset(seed=args.seed)
    obs_dim = obs0["local_obs"].shape[-1]
    state_dim = obs0["global_state"].shape[-1]
    act_dim = env_rl.action_space.shape[-1]

    agent = MAPPO(obs_dim=obs_dim, act_dim=act_dim, state_dim=state_dim, hparams=hp, device="cpu")

    # Resolve checkpoint path. 
    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
    else:
        name_map = {
            "latest": "policy_latest.pt",
            "best": "policy_best.pt",
            "bc": "policy_bc.pt",
        }
        ckpt_path = base_dir / "outputs" / args.exp_name / "checkpoints" / name_map[args.which]

    if not ckpt_path.exists():
        ckpt_dir = base_dir / "outputs" / args.exp_name / "checkpoints"
        available = sorted([x.name for x in ckpt_dir.glob("policy_*.pt")]) if ckpt_dir.exists() else []
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Available checkpoints: {available if available else 'none'}"
        )

    agent.load(str(ckpt_path))
    agent.actor.eval()
    agent.critic.eval()

    rows = []
    for ep in trange(args.n_episodes, desc="Evaluating"):
        ep_seed = int(args.seed + ep)
        traj_rl = rollout_policy(env_rl, agent, deterministic=args.deterministic, reset_seed=ep_seed)
        metrics_rl = summarize_episode(traj_rl, dt=env_cfg.dt, u_max=env_cfg.u_max, uses_normalized_action=True)
        metrics_rl["controller"] = "MAPPO"
        metrics_rl["episode"] = ep
        rows.append(metrics_rl)

        # Save trajectory
        np.savez_compressed(out_dir / "trajectories" / f"traj_mappo_ep{ep:03d}.npz", **traj_rl)

        traj_lqr = rollout_lqr(env_lqr, reset_seed=ep_seed)
        metrics_lqr = summarize_episode(traj_lqr, dt=env_cfg.dt, u_max=env_cfg.u_max, uses_normalized_action=False)
        metrics_lqr["controller"] = "LQR_APF"
        metrics_lqr["episode"] = ep
        rows.append(metrics_lqr)

        np.savez_compressed(out_dir / "trajectories" / f"traj_lqr_ep{ep:03d}.npz", **traj_lqr)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)

    summary = df.groupby("controller").agg({
        "success": ["mean"],
        "final_pos_err_mean": ["mean"],
        "min_separation": ["mean", "min"],
        "dv_proxy": ["mean"],
        "steps": ["mean"],
    })
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path)

    save_json(out_dir / "eval_config.json", {"env": asdict(env_cfg), "checkpoint": str(ckpt_path), "args": vars(args)})

    print("Saved metrics to:", out_dir)
    print("Summary:\n", summary)


if __name__ == "__main__":
    main()



