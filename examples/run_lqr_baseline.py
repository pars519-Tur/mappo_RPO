"""examples/run_lqr_baseline.py

Minimal example: run the LQR+APF baseline controller for one episode and save a trajectory NPZ.


"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from marl_rpo.env import EnvConfig, MultiSpacecraftRPOEnv
from marl_rpo.controllers import LQRConfig, LQRWithPotentialFieldController
from marl_rpo.utils import ensure_dir


def main() -> None:
    base_dir = _ROOT
    out_dir = ensure_dir(base_dir / "outputs" / "baseline_demo")
    env_cfg = EnvConfig()
    env = MultiSpacecraftRPOEnv(env_cfg, seed=0)

    obs, _ = env.reset()
    model = env.get_discrete_model()
    goals = env.get_goals()

    ctrl = LQRWithPotentialFieldController(
        model=model,
        cfg=LQRConfig(
            safe_radius=env_cfg.safe_radius,
            keep_out_radius=env_cfg.keep_out_radius,
            u_max=env_cfg.u_max,
        ),
    )

    pos_log, vel_log, u_log, reward_log, minsep_log = [], [], [], [], []
    terminated = truncated = False
    term_reason = "IN_PROGRESS"

    while not (terminated or truncated):
        x = env.get_state()
        u = ctrl.act(x, goals)
        a = np.clip(u / env_cfg.u_max, -1.0, 1.0).astype(np.float32)

        obs, r, terminated, truncated, info = env.step(a)

        x2 = env.get_state()
        pos_log.append(x2[:, 0:3])
        vel_log.append(x2[:, 3:6])
        u_log.append(u)
        reward_log.append(r)
        minsep_log.append(info.get("min_separation", np.nan))

        term_reason = info.get("term_reason", term_reason)

    np.savez_compressed(
        out_dir / "traj_lqr_demo.npz",
        pos=np.array(pos_log, dtype=np.float32),
        vel=np.array(vel_log, dtype=np.float32),
        u=np.array(u_log, dtype=np.float32),
        reward=np.array(reward_log, dtype=np.float32),
        minsep=np.array(minsep_log, dtype=np.float32),
        goals=goals.astype(np.float32),
        term_reason=term_reason,
    )

    print("Saved:", out_dir / "traj_lqr_demo.npz")
    print("Termination:", term_reason)


if __name__ == "__main__":
    main()


