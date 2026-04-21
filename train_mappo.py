"""train_mappo.py

Train a shared-policy MAPPO agent for cooperative multi-spacecraft proximity operations.


"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# TensorBoard 
try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except Exception:  # pragma: no cover
    SummaryWriter = None

from marl_rpo.env import EnvConfig, MultiSpacecraftRPOEnv
from marl_rpo.mappo import MAPPO, PPOHyperParams, RolloutBatch
from marl_rpo.utils import ensure_dir, save_json, set_seed


# ------------------------------ Logging helpers ------------------------------


class NullWriter:

    def add_scalar(self, *_args, **_kwargs):
        return None

    def flush(self):
        return None

    def close(self):
        return None


def make_writer(path: Path):
    """Return a TensorBoard SummaryWriter at *path*, or a :class:`NullWriter` ."""
    if SummaryWriter is None:
        return NullWriter()
    return SummaryWriter(path)


class EpisodeTracker:
    """Track per-environment episodic returns and a rolling success rate."""

    def __init__(self, n_envs: int):
        self.n_envs = int(n_envs)
        self.reset()

    def reset(self):
        self.ep_returns = [0.0 for _ in range(self.n_envs)]
        self.ep_lens = [0 for _ in range(self.n_envs)]
        self.completed_returns = []
        self.completed_lens = []
        self.completed_success = []

    def step(self, env_idx: int, reward: float):
        self.ep_returns[env_idx] += float(reward)
        self.ep_lens[env_idx] += 1

    def done(self, env_idx: int, term_reason: str):
        self.completed_returns.append(self.ep_returns[env_idx])
        self.completed_lens.append(self.ep_lens[env_idx])
        self.completed_success.append(1.0 if term_reason == "SUCCESS" else 0.0)
        self.ep_returns[env_idx] = 0.0
        self.ep_lens[env_idx] = 0

    def summary(self, window: int = 50) -> Dict[str, float]:
        if len(self.completed_returns) == 0:
            return {"ep_return": np.nan, "ep_len": np.nan, "success_rate": np.nan}

        w = min(int(window), len(self.completed_returns))
        return {
            "ep_return": float(np.mean(self.completed_returns[-w:])),
            "ep_len": float(np.mean(self.completed_lens[-w:])),
            "success_rate": float(np.mean(self.completed_success[-w:])),
        }


# ------------------------------ CLI / configs ------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Experiment bookkeeping
    p.add_argument("--exp_name", type=str, default="mappo_rpo_v14")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")

    # PPO/MAPPO sampling
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument("--total_updates", type=int, default=3000)

    # Scenario (target) parameters
    p.add_argument("--n_deputies", type=int, default=3)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--u_max", type=float, default=2.0e-3)
    p.add_argument("--formation_radius", type=float, default=40.0)
    p.add_argument("--init_offset_min", type=float, default=5.0)
    p.add_argument("--init_offset_max", type=float, default=35.0)
    p.add_argument("--goal_pos_tol", type=float, default=1.0)
    p.add_argument("--goal_vel_tol", type=float, default=0.05)
    p.add_argument("--n_random_frac", type=float, default=0.05)

    # Reward formulation
    p.add_argument("--reward_mode", type=str, default="fereoli", choices=["potential", "fereoli"],
                   help="Reward function variant. 'potential' uses potential-based shaping; 'fereoli' uses log/exp shaping with large terminal rewards.")
    p.add_argument("--fereoli_alpha", type=float, default=None, help="Override EnvConfig.fereoli_alpha (only if reward_mode=fereoli).")
    p.add_argument("--fereoli_lambda_u", type=float, default=None, help="Override EnvConfig.fereoli_lambda_u (only if reward_mode=fereoli).")
    p.add_argument("--fereoli_r_success", type=float, default=None, help="Override EnvConfig.fereoli_r_success (only if reward_mode=fereoli).")

    # Curriculum
    p.add_argument("--curriculum_mode", type=str, default="adaptive", choices=["none", "linear", "adaptive"])
    # Linear curriculum
    p.add_argument("--curriculum_updates", type=int, default=1200)
    p.add_argument("--curr_start_offset_max", type=float, default=12.0)
    p.add_argument("--curr_start_goal_pos_tol", type=float, default=3.0)
    p.add_argument("--curr_start_goal_vel_tol", type=float, default=0.15)
    p.add_argument("--curr_start_n_random_frac", type=float, default=0.0)
    # Adaptive curriculum (performance-gated)
    p.add_argument("--curr_sr_threshold", type=float, default=0.85)
    p.add_argument("--curr_alpha_step", type=float, default=0.02)
    p.add_argument("--curr_check_every", type=int, default=25)
    p.add_argument("--curr_eval_episodes", type=int, default=20)

    # LQR-guided behavior cloning warm start
    p.add_argument("--bc_episodes", type=int, default=80)
    p.add_argument("--bc_epochs", type=int, default=25)
    p.add_argument("--bc_batch_size", type=int, default=1024)
    p.add_argument("--bc_lr", type=float, default=1.0e-3)
    p.add_argument(
        "--bc_loss_mode",
        type=str,
        default="action",
        choices=["action", "atanh"],
        help="BC loss definition: 'action' uses MSE in tanh-squashed action space (recommended); "
             "'atanh' uses MSE in pre-tanh (mu) space.",
    )
    p.add_argument(
        "--bc_include_failures",
        action="store_true",
        help="Include non-SUCCESS expert episodes in the BC dataset (default: success-only)",
    )
    p.add_argument("--no_bc", action="store_true")
    p.add_argument("--bc_eval_episodes", type=int, default=20, help="Evaluate BC policy before PPO")

    # BC-regularized PPO (imitation term during early updates)
    p.add_argument("--bc_reg_coef", type=float, default=0.10)
    p.add_argument(
        "--bc_reg_min_coef",
        type=float,
        default=0.005,
        help="Minimum BC regularization weight after annealing. A small non-zero value (e.g. 0.005) "
             "acts as a permanent soft anchor to the expert behavior, preventing catastrophic "
             "forgetting of the BC warm-start. Set to 0.0 to fully turn off BC after annealing.",
    )
    p.add_argument("--bc_reg_updates", type=int, default=800)
    p.add_argument("--bc_reg_batch_size", type=int, default=1024)
    # Critic pre-training phase: the actor is frozen for the first N updates so that
    # the critic can converge on the stationary BC policy's value function before PPO
    # provides any gradient to the actor.  
    p.add_argument("--critic_pretrain_updates", type=int, default=200,
                   help="Number of updates to train critic only (actor frozen). "
                        "Lets critic converge before PPO gradient touches the actor.")
    p.add_argument("--warm_up_actor_updates", type=int, default=50,
                   help="Number of PPO updates to run at warm-up LR (lr_actor * warm_up_lr_factor) "
                        "before restoring full lr_actor. Set > total_updates to never restore.")
    p.add_argument("--warm_up_lr_factor", type=float, default=0.1,
                   help="Fraction of lr_actor used during actor warm-up window after critic pretraining.")

    # Exploration control .
    # With a BC-initialized actor, a trainable log_std can collapse toward the floor
    # (near-deterministic) or inflate toward the ceiling depending on the entropy
    # coefficient and curriculum phase.  Freezing log_std at a fixed value after BC
    # provides a stable stochastic/deterministic performance gap throughout PPO training.
    p.add_argument("--freeze_log_std", action="store_true", default=True)
    p.add_argument("--no_freeze_log_std", action="store_false", dest="freeze_log_std",
                   help="Allow log_std to train during PPO (not recommended; see DIAGNOSTIC_REPORT.md)")
    p.add_argument("--log_std_value", type=float, default=-2.0)

    # Evaluation + checkpointing
    p.add_argument("--eval_every", type=int, default=25)
    p.add_argument("--eval_episodes", type=int, default=50)


    # Training-collapse guard (prevents "late training crash")
    p.add_argument("--collapse_guard", type=str, default="rollback", choices=["none", "rollback", "stop"],
                   help="Action when target-eval SR collapses: do nothing, rollback to best, or stop training.")
    p.add_argument("--collapse_drop_tol", type=float, default=0.15,
                   help="Trigger collapse guard if eval_target_sr < best_target_sr - drop_tol. Set <=0 to disable.")
    p.add_argument("--collapse_patience", type=int, default=3,
                   help="Number of consecutive bad evals required before guard triggers.")
    p.add_argument("--collapse_lr_decay", type=float, default=0.7,
                   help="If rollback is used, multiply actor/critic LR by this factor after rollback.")
    p.add_argument("--collapse_min_lr_actor", type=float, default=5.0e-5)
    p.add_argument("--collapse_min_lr_critic", type=float, default=1.0e-4)

    # PPO hyperparameter overrides 
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--gae_lambda", type=float, default=None)
    p.add_argument("--clip_eps", type=float, default=None)
    p.add_argument("--lr_actor", type=float, default=None)
    p.add_argument("--lr_critic", type=float, default=None)
    p.add_argument("--ent_coef", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--minibatch_size", type=int, default=None)
    p.add_argument("--target_kl", type=float, default=None)
    p.add_argument("--use_value_clip", action="store_true", default=False,
                   help="Enable PPO-style critic value clipping (disabled by default; "
                        "causes critic_loss spikes when curriculum difficulty shifts rapidly).")

    return p.parse_args()


def build_target_env_config(args: argparse.Namespace) -> EnvConfig:
    """Build the target (final-difficulty) environment configuration from parsed CLI arguments.

    This configuration defines the task that both the learned policy and the LQR baseline
    are evaluated on.  Curriculum scheduling starts from a potentially easier configuration
    and converges toward this target.  The shaping-potential discount ``gamma`` is kept
    consistent with the RL algorithm's discount factor when provided.
    """

    # Keep env shaping discount consistent .
    env_gamma = float(args.gamma) if args.gamma is not None else float(PPOHyperParams().gamma)

    cfg = EnvConfig(
        n_deputies=args.n_deputies,
        dt=args.dt,
        max_steps=args.max_steps,
        gamma=env_gamma,
        u_max=args.u_max,
        formation_radius=args.formation_radius,
        init_offset_min=args.init_offset_min,
        init_offset_max=args.init_offset_max,
        goal_pos_tol=args.goal_pos_tol,
        goal_vel_tol=args.goal_vel_tol,
        target_goal_pos_tol=args.goal_pos_tol,
        target_goal_vel_tol=args.goal_vel_tol,
        n_random_frac=args.n_random_frac,
        include_n_in_obs=True,
        reward_mode=str(args.reward_mode),
    )

    if args.fereoli_alpha is not None:
        cfg.fereoli_alpha = float(args.fereoli_alpha)
    if args.fereoli_lambda_u is not None:
        cfg.fereoli_lambda_u = float(args.fereoli_lambda_u)
    if args.fereoli_r_success is not None:
        cfg.fereoli_r_success = float(args.fereoli_r_success)

    return cfg


def make_start_cfg(args: argparse.Namespace, target_cfg: EnvConfig) -> EnvConfig:
    #Build the curriculum start configuration by overriding difficulty parameters in *target_cfg*.
    cfg = EnvConfig(**asdict(target_cfg))
    cfg.init_offset_max = float(args.curr_start_offset_max)
    cfg.goal_pos_tol = float(args.curr_start_goal_pos_tol)
    cfg.goal_vel_tol = float(args.curr_start_goal_vel_tol)
    cfg.n_random_frac = float(args.curr_start_n_random_frac)
    return cfg


def schedule_params_from_alpha(dst_cfg: EnvConfig, start_cfg: EnvConfig, target_cfg: EnvConfig, alpha: float) -> None:
    """Write curriculum-scheduled parameters into dst_cfg ."""
    a = float(np.clip(alpha, 0.0, 1.0))

    dst_cfg.init_offset_max = float(start_cfg.init_offset_max + a * (target_cfg.init_offset_max - start_cfg.init_offset_max))
    dst_cfg.goal_pos_tol = float(start_cfg.goal_pos_tol + a * (target_cfg.goal_pos_tol - start_cfg.goal_pos_tol))
    dst_cfg.goal_vel_tol = float(start_cfg.goal_vel_tol + a * (target_cfg.goal_vel_tol - start_cfg.goal_vel_tol))
    dst_cfg.n_random_frac = float(start_cfg.n_random_frac + a * (target_cfg.n_random_frac - start_cfg.n_random_frac))


def sync_scheduled_params(dst_cfg: EnvConfig, src_cfg: EnvConfig) -> None:
    """Copy only curriculum-scheduled parameters.

    This is called right before resetting an environment instance so that scheduled
    parameters change only at episode boundaries (stationary MDP inside an episode).
    """

    dst_cfg.init_offset_max = float(src_cfg.init_offset_max)
    dst_cfg.goal_pos_tol = float(src_cfg.goal_pos_tol)
    dst_cfg.goal_vel_tol = float(src_cfg.goal_vel_tol)
    dst_cfg.n_random_frac = float(src_cfg.n_random_frac)


# ------------------------------ Evaluation helpers ------------------------------


@torch.no_grad()
def evaluate_policy(
    agent: MAPPO,
    env_cfg: EnvConfig,
    n_episodes: int,
    seed: int,
    deterministic: bool = True,
) -> Tuple[float, float, float]:
    #Evaluate a policy and return (success_rate, mean_episode_return, mean_dv_proxy).

    env = MultiSpacecraftRPOEnv(env_cfg, seed=int(seed) + 12345)

    successes = 0
    ep_returns = []
    ep_dv = []

    dt = float(env_cfg.dt)
    u_max = float(env_cfg.u_max)

    for ep in range(int(n_episodes)):
        obs, _ = env.reset(seed=int(seed) + 20000 + ep)
        done = False
        ret = 0.0
        dv = 0.0

        while not done:
            local = obs["local_obs"][None, ...]  # [1,N,obs]
            if deterministic:
                local_t = torch.from_numpy(local).to(agent.device)
                mu, _ = agent.actor(local_t.reshape(-1, local_t.shape[-1]))
                a = torch.tanh(mu).reshape(1, env_cfg.n_deputies, 3).cpu().numpy()[0]
            else:
                a, _ = agent.act(local)
                a = a[0]

            # dv proxy (accel norm integral)
            u = u_max * a
            dv += float(np.sum(np.linalg.norm(u, axis=1)) * dt)

            obs, r, terminated, truncated, info = env.step(a)
            ret += float(r)
            done = bool(terminated or truncated)
            if done and info.get("term_reason", "") == "SUCCESS":
                successes += 1

        ep_returns.append(ret)
        ep_dv.append(dv)

    sr = float(successes) / float(max(1, n_episodes))
    mean_ret = float(np.mean(ep_returns)) if len(ep_returns) > 0 else float("nan")
    mean_dv = float(np.mean(ep_dv)) if len(ep_dv) > 0 else float("nan")
    return sr, mean_ret, mean_dv


@torch.no_grad()
def evaluate_success_rate(
    agent: MAPPO,
    env_cfg: EnvConfig,
    n_episodes: int,
    seed: int,
    deterministic: bool = True,
) -> float:
    """Backward-compatible helper: success rate only."""
    sr, _ret, _dv = evaluate_policy(agent, env_cfg, n_episodes, seed, deterministic)
    return float(sr)


# ------------------------------ BC warm start ------------------------------


def _atanh(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    #Numerically stable inverse hyperbolic tangent for values in (-1, 1).
    x = torch.clamp(x, -1.0 + eps, 1.0 - eps)
    return 0.5 * torch.log((1.0 + x) / (1.0 - x))


def behavior_cloning_warm_start(
    agent: MAPPO,
    env_cfg_target: EnvConfig,
    seed: int,
    episodes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    log_dir: Path,
    success_only: bool,
    bc_loss_mode: str = "action",
) -> Tuple[np.ndarray, np.ndarray]:
    #Supervised warm start using an LQR(+APF) expert.

    if episodes <= 0:
        raise ValueError("BC episodes must be positive")

    # Local import to keep heavy dependencies localized.
    from marl_rpo.controllers import LQRConfig, LQRWithPotentialFieldController

    
    env_cfg_bc = EnvConfig(**asdict(env_cfg_target))
    env_cfg_bc.accel_noise_std = 0.0

    env = MultiSpacecraftRPOEnv(env_cfg_bc, seed=seed + 999)

    ctrl_cfg = LQRConfig(u_max=env_cfg_bc.u_max)

    print(f"[bc] Collecting expert rollouts: target={episodes} SUCCESS episodes (success_only={success_only})")

    obs_list = []
    act_list = []

    n_success = 0
    n_attempt = 0
    max_attempt = max(int(episodes) * 6, int(episodes) + 10)

    while n_success < episodes and n_attempt < max_attempt:
        n_attempt += 1

        obs, _ = env.reset(seed=seed + 10_000 + n_attempt)
        model = env.get_discrete_model()
        goals = env.get_goals()
        ctrl = LQRWithPotentialFieldController(model, ctrl_cfg)

        ep_obs = []
        ep_act = []

        terminated = False
        truncated = False
        info = {}
        while not (terminated or truncated):
            x = env.get_state()
            u = ctrl.act(x, goals)  # [N,3] m/s^2 
            a = np.clip(u / env_cfg_bc.u_max, -1.0, 1.0).astype(np.float32)

            ep_obs.append(obs["local_obs"].astype(np.float32))
            ep_act.append(a)

            obs, _r, terminated, truncated, info = env.step(a)

        ok = (info.get("term_reason", "") == "SUCCESS")
        if (not success_only) or ok:
            obs_list.extend(ep_obs)
            act_list.extend(ep_act)
            if ok:
                n_success += 1

        if n_attempt % 10 == 0:
            print(f"[bc] attempts={n_attempt:4d}  collected_success={n_success:3d}/{episodes}")

    if len(obs_list) == 0:
        raise RuntimeError("[bc] No expert data collected. Check LQR baseline feasibility.")

    expert_sr = float(n_success) / float(max(1, n_attempt))
    print(f"[bc] Expert collection finished: success_rate={expert_sr:.3f}  (success {n_success}/{n_attempt} attempts)")

    obs_arr = np.concatenate([o.reshape(-1, o.shape[-1]) for o in obs_list], axis=0)
    act_arr = np.concatenate([a.reshape(-1, a.shape[-1]) for a in act_list], axis=0)

    ds = TensorDataset(torch.from_numpy(obs_arr), torch.from_numpy(act_arr))
    dl = DataLoader(ds, batch_size=int(batch_size), shuffle=True, drop_last=False)

    agent.actor.train()

    # Post-BC policy should be moderately low-noise.
    with torch.no_grad():
        agent.actor.log_std.data.fill_(float(-2.0))

    opt = torch.optim.Adam(agent.actor.parameters(), lr=float(lr))

    writer = make_writer(log_dir / "tensorboard" / "bc")

    step = 0
    for e in range(int(epochs)):
        losses_mu = []
        losses_a = []
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)

            mu, _ = agent.actor(xb)
            mu_tgt = _atanh(yb)

            loss_mu = F.mse_loss(mu, mu_tgt)
            pred_a = torch.tanh(mu)
            loss_a = F.mse_loss(pred_a, yb)

            # Optimize the selected BC objective.
            if str(bc_loss_mode).lower() in {"atanh", "mu"}:
                loss = loss_mu
            else:
                loss = loss_a

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            opt.step()

            losses_mu.append(float(loss_mu.detach().cpu().item()))
            losses_a.append(float(loss_a.detach().cpu().item()))

            writer.add_scalar("bc/mse_mu", float(loss_mu.detach().cpu().item()), step)
            writer.add_scalar("bc/mse_action", float(loss_a.detach().cpu().item()), step)
            step += 1

        print(f"[bc] Epoch {e+1:02d}/{epochs}  MSE(mu)={np.mean(losses_mu):.6f}  MSE(a)={np.mean(losses_a):.6f}")

    writer.flush()
    writer.close()

    agent.actor.eval()
    return obs_arr.astype(np.float32), act_arr.astype(np.float32)


# ------------------------------ Main training ------------------------------


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))

    base_dir = Path(__file__).resolve().parent
    out_dir = ensure_dir(base_dir / "outputs" / args.exp_name)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    # ---------------- Environment configs ----------------
    env_cfg_target = build_target_env_config(args)

    # Curriculum template (NOT shared across env instances)
    start_cfg = make_start_cfg(args, env_cfg_target)

    if args.curriculum_mode == "none":
        env_cfg_curr = EnvConfig(**asdict(env_cfg_target))
        curr_alpha = 1.0
    else:
        env_cfg_curr = EnvConfig(**asdict(start_cfg))
        curr_alpha = 0.0

    env_train_start_snapshot = asdict(env_cfg_curr)

    # Create vector of independent env instances (each holds its own EnvConfig)
    envs = []
    for i in range(int(args.n_envs)):
        cfg_i = EnvConfig(**asdict(env_cfg_curr))
        envs.append(MultiSpacecraftRPOEnv(cfg_i, seed=int(args.seed) + 1000 * i))

    # Reset all envs
    obs = []
    for i, env in enumerate(envs):
        o, _ = env.reset(seed=int(args.seed) + i)
        obs.append(o)

    obs_dim = int(obs[0]["local_obs"].shape[-1])
    act_dim = int(envs[0].action_space.shape[-1])
    state_dim = int(obs[0]["global_state"].shape[0])

    # ---------------- MAPPO hyperparameters ----------------
    hp = PPOHyperParams()
    if args.gamma is not None:
        hp.gamma = float(args.gamma)
    if args.gae_lambda is not None:
        hp.gae_lambda = float(args.gae_lambda)
    if args.clip_eps is not None:
        hp.clip_eps = float(args.clip_eps)
    if args.lr_actor is not None:
        hp.lr_actor = float(args.lr_actor)
    if args.lr_critic is not None:
        hp.lr_critic = float(args.lr_critic)
    if args.ent_coef is not None:
        hp.ent_coef = float(args.ent_coef)
    if args.epochs is not None:
        hp.epochs = int(args.epochs)
    if args.minibatch_size is not None:
        hp.minibatch_size = int(args.minibatch_size)
    if args.target_kl is not None:
        hp.target_kl = float(args.target_kl)
    hp.use_value_clip = bool(args.use_value_clip)

    agent = MAPPO(obs_dim=obs_dim, act_dim=act_dim, state_dim=state_dim, hparams=hp, device=args.device)

    # ---------------- Save config snapshot ----------------
    save_json(
        out_dir / "config.json",
        {
            "env_target": asdict(env_cfg_target),
            "env_train_start": env_train_start_snapshot,
            "curriculum": {
                "mode": args.curriculum_mode,
                "linear_updates": int(args.curriculum_updates),
                "adaptive_sr_threshold": float(args.curr_sr_threshold),
                "adaptive_alpha_step": float(args.curr_alpha_step),
                "adaptive_check_every": int(args.curr_check_every),
                "start_offset_max": float(args.curr_start_offset_max),
                "start_goal_pos_tol": float(args.curr_start_goal_pos_tol),
                "start_goal_vel_tol": float(args.curr_start_goal_vel_tol),
                "start_n_random_frac": float(args.curr_start_n_random_frac),
            },
            "ppo": hp.__dict__,
            "bc": {
                "enabled": bool((not args.no_bc) and args.bc_episodes > 0),
                "episodes": int(args.bc_episodes),
                "epochs": int(args.bc_epochs),
                "batch_size": int(args.bc_batch_size),
                "lr": float(args.bc_lr),
                "bc_loss_mode": str(getattr(args, "bc_loss_mode", "action")),
                "success_only": bool(not args.bc_include_failures),
                "freeze_log_std": bool(args.freeze_log_std),
                "log_std_value": float(args.log_std_value),
                "bc_reg_coef": float(args.bc_reg_coef),
                "bc_reg_updates": int(args.bc_reg_updates),
                "bc_reg_min_coef": float(getattr(args, "bc_reg_min_coef", 0.0)),
                "bc_reg_batch_size": int(args.bc_reg_batch_size),
            },
            "eval": {
                "eval_every": int(args.eval_every),
                "eval_episodes": int(args.eval_episodes),
            },
            "stability": {
                "collapse_guard": str(getattr(args, "collapse_guard", "none")),
                "collapse_drop_tol": float(getattr(args, "collapse_drop_tol", 0.0)),
                "collapse_patience": int(getattr(args, "collapse_patience", 1)),
                "collapse_lr_decay": float(getattr(args, "collapse_lr_decay", 1.0)),
            },
            "args": vars(args),
        },
    )

    # ---------------- Behavior cloning + expert dataset ----------------
    bc_obs_t = None
    bc_act_t = None

    if (not args.no_bc) and int(args.bc_episodes) > 0:
        obs_arr, act_arr = behavior_cloning_warm_start(
            agent=agent,
            env_cfg_target=env_cfg_target,
            seed=int(args.seed),
            episodes=int(args.bc_episodes),
            epochs=int(args.bc_epochs),
            batch_size=int(args.bc_batch_size),
            lr=float(args.bc_lr),
            device=args.device,
            log_dir=out_dir,
            success_only=bool(not args.bc_include_failures),
            bc_loss_mode=str(getattr(args, "bc_loss_mode", "action")),
        )

        # Save the warm-start checkpoint and the dataset 
        agent.save(str(ckpt_dir / "policy_bc.pt"))
        np.savez_compressed(out_dir / "expert_dataset.npz", obs=obs_arr, act=act_arr)

        # Convert expert dataset to tensors for BC-regularized PPO
        bc_obs_t = torch.from_numpy(obs_arr).to(agent.device)
        bc_act_t = torch.from_numpy(act_arr).to(agent.device)

        # BC policy verification: evaluate the warm-started policy before PPO training begins.
        if int(args.bc_eval_episodes) > 0:
            sr_train = evaluate_success_rate(agent, env_cfg_curr, n_episodes=int(args.bc_eval_episodes), seed=int(args.seed), deterministic=True)
            sr_target = evaluate_success_rate(agent, env_cfg_target, n_episodes=int(args.bc_eval_episodes), seed=int(args.seed) + 1, deterministic=True)
            print(f"[bc] post-BC SR (curriculum cfg): {sr_train:.3f}")
            print(f"[bc] post-BC SR (target cfg):     {sr_target:.3f}")


        # log_std handling after BC warm start
        # - initialize log_std to a user-configurable value (default: -2.0)
        with torch.no_grad():
            agent.actor.log_std.data.fill_(float(args.log_std_value))

        if args.freeze_log_std:
            agent.actor.log_std.requires_grad_(False)
            # Rebuild actor optimizer without the frozen parameter
            agent.opt_actor = torch.optim.Adam(
                [p for p in agent.actor.parameters() if p.requires_grad],
                lr=float(agent.hparams.lr_actor),
            )

            # With fixed log_std, entropy regularization typically provides little benefit.
            if args.ent_coef is None:
                agent.hparams.ent_coef = 0.0
        else:
            agent.actor.log_std.requires_grad_(True)
            # Ensure the optimizer includes log_std (reset momentum after BC).
            agent.opt_actor = torch.optim.Adam(
                agent.actor.parameters(),
                lr=float(agent.hparams.lr_actor),
            )

            # Encourage mild exploration if the user did not override entropy.
            # A coefficient of 0.001 is used; larger values (e.g., 0.005) were found to
            # drive log_std toward the upper bound on the easy curriculum before the PPO
            # gradient could provide a counteracting signal.
            if args.ent_coef is None:
                agent.hparams.ent_coef = 0.001

    # ---------------- Training loop ----------------
    writer = make_writer(out_dir / "tensorboard" / "train")
    tracker = EpisodeTracker(int(args.n_envs))

    # Rollout buffers
    T = int(args.horizon)
    E = int(args.n_envs)
    N = int(args.n_deputies)

    local_buf = np.zeros((T, E, N, obs_dim), dtype=np.float32)
    global_buf = np.zeros((T, E, state_dim), dtype=np.float32)
    act_buf = np.zeros((T, E, N, act_dim), dtype=np.float32)
    logp_buf = np.zeros((T, E, N), dtype=np.float32)
    rew_buf = np.zeros((T, E), dtype=np.float32)
    done_buf = np.zeros((T, E), dtype=np.float32)
    val_buf = np.zeros((T, E), dtype=np.float32)

    best_target_sr = -np.inf
    best_target_return = -np.inf
    best_target_dv = np.inf
    best_target_update = 0
    collapse_streak = 0

    train_csv_path = out_dir / "train.csv"
    with train_csv_path.open("w", encoding="utf-8") as f:
        f.write(
            "update,steps,wall_s,curr_alpha,guard_event,collapse_streak,lr_actor,lr_critic,success_rate,ep_return,ep_len,"
            "init_offset_max,goal_pos_tol,goal_vel_tol,n_random_frac,"
            "bc_coef,actor_loss,critic_loss,entropy,approx_kl,approx_kl_signed,actor_early_stop,bc_loss,"
            "eval_target_sr,eval_target_return,eval_target_dv_proxy,"
            "eval_curr_sr,eval_curr_return,eval_curr_dv_proxy,"
            "best_target_sr,best_target_return,best_target_dv_proxy\n"
        )

    global_step = 0
    start_time = time.time()

    # Cached evaluation fields (written to CSV each update)
    last_eval_target_sr = np.nan
    last_eval_target_return = np.nan
    last_eval_target_dv = np.nan
    last_eval_curr_sr = np.nan
    last_eval_curr_return = np.nan
    last_eval_curr_dv = np.nan

    for update in range(1, int(args.total_updates) + 1):
        # ---------------- Curriculum scheduling ----------------
        if args.curriculum_mode == "linear":
            alpha = min(1.0, float(update) / float(max(1, int(args.curriculum_updates))))
            curr_alpha = float(alpha)
            schedule_params_from_alpha(env_cfg_curr, start_cfg, env_cfg_target, curr_alpha)

        elif args.curriculum_mode == "adaptive":
            # Periodically evaluate on the *current* curriculum config and gate alpha.
            if update % int(args.curr_check_every) == 0:
                last_eval_curr_sr, last_eval_curr_return, last_eval_curr_dv = evaluate_policy(
                    agent,
                    env_cfg_curr,
                    n_episodes=int(args.curr_eval_episodes),
                    seed=int(args.seed) + 77,
                    deterministic=True,
                )
                writer.add_scalar("eval_curr/success_rate", float(last_eval_curr_sr), update)
                writer.add_scalar("eval_curr/mean_return", float(last_eval_curr_return), update)
                writer.add_scalar("eval_curr/mean_dv_proxy", float(last_eval_curr_dv), update)

                if float(last_eval_curr_sr) >= float(args.curr_sr_threshold):
                    curr_alpha = min(1.0, float(curr_alpha) + float(args.curr_alpha_step))
                    schedule_params_from_alpha(env_cfg_curr, start_cfg, env_cfg_target, curr_alpha)


        guard_event = "none"

        # ---------------- Collect a rollout of length T ----------------
        for t in range(T):
            local_obs = np.stack([o["local_obs"] for o in obs], axis=0)  # [E,N,obs]
            global_state = np.stack([o["global_state"] for o in obs], axis=0)  # [E,S]

            actions, logp = agent.act(local_obs)
            values = agent.value(global_state)

            local_buf[t] = local_obs
            global_buf[t] = global_state
            act_buf[t] = actions
            logp_buf[t] = logp
            val_buf[t, :] = values

            # Step environments
            for ei, env in enumerate(envs):
                next_obs, rew, terminated, truncated, info = env.step(actions[ei])

                rew_buf[t, ei] = float(rew)
                done_buf[t, ei] = float(bool(terminated or truncated))

                tracker.step(ei, float(rew))

                if terminated or truncated:
                    tracker.done(ei, info.get("term_reason", ""))

                    # Apply curriculum parameters only at reset boundary
                    sync_scheduled_params(env.cfg, env_cfg_curr)
                    next_obs, _ = env.reset()

                obs[ei] = next_obs

            global_step += E

        # Bootstrap value for last states
        last_global = np.stack([o["global_state"] for o in obs], axis=0)
        last_val = agent.value(last_global).astype(np.float32)

        batch = RolloutBatch(
            local_obs=torch.from_numpy(local_buf),
            global_state=torch.from_numpy(global_buf),
            actions=torch.from_numpy(act_buf),
            logp=torch.from_numpy(logp_buf),
            rewards=torch.from_numpy(rew_buf),
            dones=torch.from_numpy(done_buf),
            values=torch.from_numpy(val_buf),
            last_value=torch.from_numpy(last_val),
        )

        # ---------------- BC-regularized PPO update ----------------
        bc_coef = 0.0
        if (bc_obs_t is not None) and (bc_act_t is not None) and float(args.bc_reg_coef) > 0.0:
            # Anneal BC regularization from bc_reg_coef down to bc_reg_min_coef (not to zero).
            # This prevents late-stage policy drift ("training collapse") after the warm start.
            bc_max = float(args.bc_reg_coef)
            bc_min = float(getattr(args, "bc_reg_min_coef", 0.0))
            bc_min = min(bc_min, bc_max)

            if int(args.bc_reg_updates) <= 0:
                bc_coef = bc_max
            else:
                frac = max(0.0, 1.0 - float(update) / float(max(1, int(args.bc_reg_updates))))
                bc_coef = bc_min + (bc_max - bc_min) * float(frac)

        # Critic pre-training phase: freeze actor updates until critic converges.
        skip_actor = (update <= int(getattr(args, "critic_pretrain_updates", 0)))
        critic_pretrain_done = int(getattr(args, "critic_pretrain_updates", 0))
        warm_up_actor_updates = int(getattr(args, "warm_up_actor_updates", 50))
        warm_up_lr_factor     = float(getattr(args, "warm_up_lr_factor", 0.1))
        if critic_pretrain_done > 0:
            if update == critic_pretrain_done + 1:
                # Rebuild at warm-up LR.  A fresh optimizer is intentional here:
                warm_lr = max(1e-7, float(agent.hparams.lr_actor) * warm_up_lr_factor)
                agent.opt_actor = torch.optim.Adam(
                    [p for p in agent.actor.parameters() if p.requires_grad],
                    lr=warm_lr,
                )
            elif update == critic_pretrain_done + warm_up_actor_updates + 1:
                full_lr = float(agent.hparams.lr_actor)
                for pg in agent.opt_actor.param_groups:
                    pg["lr"] = full_lr

        metrics = agent.update(
            batch,
            bc_obs=bc_obs_t,
            bc_act=bc_act_t,
            bc_coef=bc_coef,
            bc_batch_size=int(args.bc_reg_batch_size),
            bc_loss_mode=str(getattr(args, "bc_loss_mode", "action")),
            skip_actor=skip_actor,
        )

        # ---------------- Periodic target evaluation + best checkpoint ----------------
        stop_training = False
        if (update % int(args.eval_every) == 0) or (update == 1):
            # Rotate the evaluation seed across updates to reduce the chance of
            # overfitting the checkpoint selection to a single fixed batch of episodes.
            eval_seed = int(args.seed) + 123 + int(update)
            last_eval_target_sr, last_eval_target_return, last_eval_target_dv = evaluate_policy(
                agent,
                env_cfg_target,
                n_episodes=int(args.eval_episodes),
                seed=eval_seed,
                deterministic=True,
            )
            writer.add_scalar("eval_target/success_rate", float(last_eval_target_sr), update)
            writer.add_scalar("eval_target/mean_return", float(last_eval_target_return), update)
            writer.add_scalar("eval_target/mean_dv_proxy", float(last_eval_target_dv), update)

            # Update "best" checkpoint on target task.
            # Multi-objective selection:
            #   1) maximize success rate
            #   2) if tied, maximize mean return
            #   3) if still tied, minimize dv proxy
            eps = 1e-9
            improved = False
            if float(last_eval_target_sr) > float(best_target_sr) + eps:
                improved = True
            elif abs(float(last_eval_target_sr) - float(best_target_sr)) <= eps:
                if float(last_eval_target_return) > float(best_target_return) + eps:
                    improved = True
                elif abs(float(last_eval_target_return) - float(best_target_return)) <= eps:
                    if float(last_eval_target_dv) < float(best_target_dv) - eps:
                        improved = True

            if improved:
                best_target_sr = float(last_eval_target_sr)
                best_target_return = float(last_eval_target_return)
                best_target_dv = float(last_eval_target_dv)
                best_target_update = int(update)
                agent.save(str(ckpt_dir / "policy_best.pt"))
                collapse_streak = 0
                guard_event = "best_saved"
            else:
                # Detect a sustained collapse relative to the best-seen target SR.
                drop_tol = float(getattr(args, "collapse_drop_tol", 0.0))
                if (drop_tol > 0.0) and (np.isfinite(best_target_sr)) and (
                    float(last_eval_target_sr) < float(best_target_sr) - drop_tol
                ):
                    collapse_streak += 1
                    guard_event = "collapse_detected"
                else:
                    collapse_streak = 0

            # Collapse guard action
            guard_mode = str(getattr(args, "collapse_guard", "none")).lower()
            if (guard_mode != "none") and (collapse_streak >= int(getattr(args, "collapse_patience", 1))):
                print(
                    f"[GUARD] Target-eval SR collapsed: current={float(last_eval_target_sr):.3f}, "
                    f"best={float(best_target_sr):.3f} (best@update={best_target_update}). "
                    f"mode={guard_mode}"
                )

                if guard_mode == "stop":
                    stop_training = True
                    guard_event = "guard_stop"

                elif guard_mode == "rollback":
                    best_path = ckpt_dir / "policy_best.pt"
                    if best_path.exists():
                        # Restore best weights
                        agent.load(str(best_path))

                        guard_event = "guard_rollback"

                        # Reduce learning rates to make subsequent PPO updates more conservative
                        lr_decay = float(getattr(args, "collapse_lr_decay", 1.0))
                        min_lr_a = float(getattr(args, "collapse_min_lr_actor", 1.0e-6))
                        min_lr_c = float(getattr(args, "collapse_min_lr_critic", 1.0e-6))

                        agent.hparams.lr_actor = max(min_lr_a, float(agent.hparams.lr_actor) * lr_decay)
                        agent.hparams.lr_critic = max(min_lr_c, float(agent.hparams.lr_critic) * lr_decay)

                        guard_event = "guard_rollback_lr_decay"

                        # Rebuild optimizers (avoid stale momentum after rollback)
                        agent.opt_actor = torch.optim.Adam(
                            [p for p in agent.actor.parameters() if p.requires_grad],
                            lr=float(agent.hparams.lr_actor),
                        )
                        agent.opt_critic = torch.optim.Adam(
                            agent.critic.parameters(),
                            lr=float(agent.hparams.lr_critic),
                        )

                        # Reset environments and tracker so the next rollout is on-policy w.r.t. restored weights
                        tracker.reset()
                        for ei, env in enumerate(envs):
                            sync_scheduled_params(env.cfg, env_cfg_curr)
                            obs[ei], _ = env.reset(seed=int(args.seed) + 100000 + update * 10 + ei)

                        collapse_streak = 0
                    else:
                        print("[GUARD] policy_best.pt not found; rollback skipped.")
                        guard_event = "guard_rollback_missing"

                else:
                    print(f"[GUARD] Unknown guard mode: {guard_mode}. Doing nothing.")
                    guard_event = "guard_unknown"

        # Always save latest
        agent.save(str(ckpt_dir / "policy_latest.pt"))

        if stop_training:
            # Best checkpoint is already saved; stop cleanly before drifting further.
            break

        # ---------------- Logging ----------------
        summ = tracker.summary(window=50)
        wall_s = time.time() - start_time

        writer.add_scalar("train/success_rate", float(summ["success_rate"]), update)
        writer.add_scalar("train/ep_return", float(summ["ep_return"]), update)
        writer.add_scalar("train/ep_len", float(summ["ep_len"]), update)

        writer.add_scalar("train/actor_loss", float(metrics["actor_loss"]), update)
        writer.add_scalar("train/critic_loss", float(metrics["critic_loss"]), update)
        writer.add_scalar("train/entropy", float(metrics["entropy"]), update)
        writer.add_scalar("train/approx_kl", float(metrics["approx_kl"]), update)
        writer.add_scalar("train/approx_kl_signed", float(metrics.get("approx_kl_signed", 0.0)), update)
        writer.add_scalar("train/actor_early_stop", float(metrics.get("actor_early_stop", 0.0)), update)
        writer.add_scalar("train/bc_loss", float(metrics.get("bc_loss", 0.0)), update)
        writer.add_scalar("train/bc_coef", float(bc_coef), update)

        writer.add_scalar("curriculum/alpha", float(curr_alpha), update)
        writer.add_scalar("curriculum/init_offset_max", float(env_cfg_curr.init_offset_max), update)
        writer.add_scalar("curriculum/goal_pos_tol", float(env_cfg_curr.goal_pos_tol), update)
        writer.add_scalar("curriculum/goal_vel_tol", float(env_cfg_curr.goal_vel_tol), update)
        writer.add_scalar("curriculum/n_random_frac", float(env_cfg_curr.n_random_frac), update)

        with train_csv_path.open("a", encoding="utf-8") as f:
            f.write(
                f"{update},{global_step},{wall_s:.2f},{curr_alpha:.4f},{guard_event},{collapse_streak},{agent.hparams.lr_actor:.2e},{agent.hparams.lr_critic:.2e},{summ['success_rate']:.4f},{summ['ep_return']:.3f},{summ['ep_len']:.1f},"
                f"{env_cfg_curr.init_offset_max:.3f},{env_cfg_curr.goal_pos_tol:.3f},{env_cfg_curr.goal_vel_tol:.3f},{env_cfg_curr.n_random_frac:.3f},"
                f"{bc_coef:.6f},{metrics['actor_loss']:.6f},{metrics['critic_loss']:.6f},{metrics['entropy']:.6f},"
                f"{metrics['approx_kl']:.6f},{metrics.get('approx_kl_signed',0.0):.6f},{metrics.get('actor_early_stop',0.0):.1f},{metrics.get('bc_loss',0.0):.6f},"
                f"{last_eval_target_sr if not np.isnan(last_eval_target_sr) else np.nan},{last_eval_target_return if not np.isnan(last_eval_target_return) else np.nan},{last_eval_target_dv if not np.isnan(last_eval_target_dv) else np.nan},"
                f"{last_eval_curr_sr if not np.isnan(last_eval_curr_sr) else np.nan},{last_eval_curr_return if not np.isnan(last_eval_curr_return) else np.nan},{last_eval_curr_dv if not np.isnan(last_eval_curr_dv) else np.nan},"
                f"{best_target_sr if np.isfinite(best_target_sr) else np.nan},{best_target_return if np.isfinite(best_target_return) else np.nan},{best_target_dv if np.isfinite(best_target_dv) else np.nan}\n"
            )

        if update % 25 == 0 or update == 1:
            phase_tag = "[critic-pretrain]" if skip_actor else "[ppo]            "
            print(
                f"Update {update:04d}/{args.total_updates} {phase_tag} | "
                f"SR(train)={summ['success_rate']:.3f} | "
                f"SR(target_eval)={0.0 if np.isnan(last_eval_target_sr) else float(last_eval_target_sr):.3f} | "
                f"best_SR(target)={0.0 if not np.isfinite(best_target_sr) else float(best_target_sr):.3f} | "
                f"EvalRet(target)={0.0 if np.isnan(last_eval_target_return) else float(last_eval_target_return):.1f} | "
                f"EvalDV(target)={0.0 if np.isnan(last_eval_target_dv) else float(last_eval_target_dv):.2f} | "
                f"Return={summ['ep_return']:.2f} | "
                f"Len={summ['ep_len']:.1f} | "
                f"alpha={curr_alpha:.2f} | "
                f"offset_max={env_cfg_curr.init_offset_max:.1f} | "
                f"tol=({env_cfg_curr.goal_pos_tol:.1f}m,{env_cfg_curr.goal_vel_tol:.2f}m/s)"
            )

    writer.flush()
    writer.close()

    print(f"Training complete. Outputs saved to: {out_dir}")
    print(
        f"Best checkpoint: {ckpt_dir/'policy_best.pt'} | "
        f"SR={best_target_sr:.3f} | "
        f"mean_return={best_target_return:.2f} | "
        f"mean_dv_proxy={best_target_dv:.2f}"
    )


if __name__ == "__main__":
    main()
