"""env.py

Gymnasium environment for cooperative multi-spacecraft proximity operations (RPO).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .dynamics import DiscreteLinearModel, discretize_linear_system, hcw_continuous_matrices


@dataclass
class EnvConfig:
    # Scenario sizing
    n_deputies: int = 3
    dt: float = 1.0  # [s]
    max_steps: int = 300

    # Discount factor .
    gamma: float = 0.995

    # Chief orbit (mean motion)
    n_mean: float = 0.0011  # [rad/s] ~ LEO-ish; 
    n_random_frac: float = 0.05  # domain randomization (±5%)

    # Observation
    include_n_in_obs: bool = True  # include n_episode/n_mean as a scalar in observations

    # Actuation
    u_max: float = 2.0e-3  # [m/s^2] low-thrust acceleration limit

    # Operating volume + safety
    pos_bound: float = 250.0  # [m] if any deputy exceeds this, episode truncates
    keep_out_radius: float = 10.0  # [m] keep-out-sphere around chief (hard constraint)
    safe_radius: float = 8.0  # [m] shaping penalty when deputies get closer than this
    collision_radius: float = 2.0  # [m] hard collision (terminate)

    # Goals (formation slots)
    formation_radius: float = 40.0  # [m]
    goal_pos_tol: float = 1.0  # [m]
    goal_vel_tol: float = 0.05  # [m/s]

    # Target tolerances used inside the shaping potential V(x).
    target_goal_pos_tol: float = 1.0
    target_goal_vel_tol: float = 0.05

    # Initial condition distribution 
    init_offset_min: float = 5.0  # [m]
    init_offset_max: float = 35.0  # [m]
    init_vel_std: float = 0.05  # [m/s]

    # Stochasticity
    accel_noise_std: float = 2.0e-5  # [m/s^2] process noise on acceleration

    # Reward weights

    w_pos: float = 1.0         # position error weight (in normalized V)
    w_vel: float = 0.5         # velocity error weight; increased relative to position weight because the
                               # velocity tolerance (0.05 m/s) is tight and benefits from stronger shaping
    w_progress: float = 10.0   # scales ΔV shaping term
    w_u: float = 0.02          # normalized control effort penalty
    w_sep: float = 3.0         # soft separation penalty weight
    w_kos: float = 2.0         # keep-out-sphere soft penalty weight; set to avoid over-penalizing
                               # deputies near the formation boundary at r = 40 m (KOS buffer onset at r = 18 m)
    w_bound: float = 2.0       # soft boundary margin penalty weight
    w_time: float = 0.01       # small per-step penalty (encourage faster convergence)

    # Additional dense shaping: partial credit when individual deputies satisfy tolerances.
    r_slot: float = 0.0

    # Terminal bonuses/penalties
    r_success: float = 100.0   # large completion bonus to decisively dominate the per-slot hover accumulation
    r_collision: float = 50.0  # deputy-deputy collision penalty (scaled to match r_success magnitude)
    r_kos_violation: float = 50.0  # keep-out-sphere violation penalty
    r_timeout: float = 5.0     # episode time-limit penalty (kept well below r_success to preserve shaping signal)

    # Reward design variant
    reward_mode: str = "potential"

    # ---------------- Fereoli-inspired reward hyperparameters ----------------
    fereoli_alpha: float = 0.30      # coefficient for log^2 state-error bonus; tuned so that per-step reward remains positive
    fereoli_lambda_u: float = 0.02   # coefficient for exp^2 control-effort penalty; kept small relative to the state-error bonus
    fereoli_lambda_sep: float = 0.20 # coefficient for exp^2 separation-margin penalty
    fereoli_lambda_kos: float = 0.20 # coefficient for exp^2 keep-out margin penalty
    fereoli_lambda_bound: float = 0.05  # coefficient for exp^2 boundary-margin penalty
    fereoli_w_time: float = 0.002    # small per-step time penalty

    # Normalization constants for the log^2 shaping term.
    fereoli_pos_max: float = 35.0    # [m] assumed max position error magnitude
    fereoli_vel_max: float = 0.20    # [m/s] assumed max relative speed magnitude
    fereoli_eps: float = 0.01        # numerical guard for log() (increased from 1e-6: prevents log^2 spike at goal)

    # Terminal rewards 
    fereoli_r_success: float = 300.0   # increased from 100.0: must dominate accumulated per-step shaping (~150 max)
    fereoli_r_collision: float = 100.0 # increased from 30.0: matches success magnitude (now actually triggers via DEPUTY_COLLISION fix)
    fereoli_r_kos: float = 100.0       # increased from 30.0: KOS violation = equivalent loss to success
    fereoli_r_timeout: float = 20.0    # increased from 10.0: stronger timeout discouragement


def default_formation_slots(n_deputies: int, radius: float) -> np.ndarray:
    """Generate deterministic formation slots on a ring in the x-z plane.
    """
    thetas = np.linspace(0.0, 2.0 * np.pi, n_deputies, endpoint=False)
    slots = np.stack([radius * np.cos(thetas), np.zeros_like(thetas), radius * np.sin(thetas)], axis=1)
    return slots.astype(np.float32)


class MultiSpacecraftRPOEnv(gym.Env):
    """Cooperative multi-deputy proximity operations environment."""

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None, seed: Optional[int] = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.n = self.cfg.n_deputies

        # RNG
        self._rng = np.random.default_rng(seed)

        # Dynamics
        self._model: Optional[DiscreteLinearModel] = None

        # State: (n_deputies, 6)
        self._x = np.zeros((self.n, 6), dtype=np.float32)
        self._goals = np.zeros((self.n, 3), dtype=np.float32)

        # Episode state tracking
        self._step_count = 0
        self._V_prev = 0.0
        self._n_episode = float(self.cfg.n_mean)

        # Observation design
        base_obs_dim = self._compute_local_obs_dim(self.n)
        self._obs_dim = base_obs_dim + (1 if self.cfg.include_n_in_obs else 0)

        # Gym spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n, 3), dtype=np.float32
        )

        # Local obs: per-deputy, normalized, bounded
        local_low = -np.inf * np.ones((self.n, self._obs_dim), dtype=np.float32)
        local_high = np.inf * np.ones((self.n, self._obs_dim), dtype=np.float32)

        # Global state: concatenate all deputy states and goals (normalized).
        global_dim = self.n * (6 + 3) + (1 if self.cfg.include_n_in_obs else 0) + 1
        global_low = -np.inf * np.ones((global_dim,), dtype=np.float32)
        global_high = np.inf * np.ones((global_dim,), dtype=np.float32)

        self.observation_space = spaces.Dict(
            {
                "local_obs": spaces.Box(low=local_low, high=local_high, dtype=np.float32),
                "global_state": spaces.Box(low=global_low, high=global_high, dtype=np.float32),
            }
        )

    @staticmethod
    def _compute_local_obs_dim(n_deputies: int) -> int:
        # For each agent i:
        #   - absolute relative position p_i (3)   (normalized)
        #   - absolute relative velocity v_i (3)   (normalized)
        #   - assigned goal slot p*_i (3)          (normalized)
        #   - relative position to each other agent (3*(n-1))
        #   - relative velocity to each other agent (3*(n-1))
        return 9 + 6 * (n_deputies - 1)

    # ------------------------- Gym API -------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._step_count = 0

        # Randomize mean motion 
        n0 = self.cfg.n_mean
        frac = self.cfg.n_random_frac
        n_episode = float(n0 * (1.0 + self._rng.uniform(-frac, frac)))
        self._n_episode = n_episode

        A, B = hcw_continuous_matrices(n_episode)
        self._model = discretize_linear_system(A, B, self.cfg.dt)

        # Goals: deterministic slots with small random rotation to avoid overfitting to ordering
        base_slots = default_formation_slots(self.n, self.cfg.formation_radius)
        rot = float(self._rng.uniform(0.0, 2.0 * np.pi))
        Rz = np.array(
            [[np.cos(rot), 0.0, -np.sin(rot)], [0.0, 1.0, 0.0], [np.sin(rot), 0.0, np.cos(rot)]],
            dtype=np.float32,
        )
        self._goals = (base_slots @ Rz.T).astype(np.float32)

        # Initial states: random positions outside KOS, with small random velocities
        self._x = self._sample_initial_states()

        # Initialize shaping potential
        self._V_prev = float(self._compute_V(self._x))

        obs = self._get_obs()
        info = {"n_mean": n_episode}
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert self._model is not None, "Call reset() before step()."

        self._step_count += 1

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # Scale to acceleration and apply small process noise
        u = self.cfg.u_max * action
        if self.cfg.accel_noise_std > 0:
            u = u + self._rng.normal(0.0, self.cfg.accel_noise_std, size=u.shape).astype(np.float32)

        # Propagate each deputy independently under the same (Phi, Gamma)
        x_next = np.zeros_like(self._x)
        for i in range(self.n):
            x_next[i] = (self._model.Phi @ self._x[i] + self._model.Gamma @ u[i]).astype(np.float32)

        # Compute reward and termination flags
        terminated, truncated, term_reason = self._check_termination(x_next)

        reward = self._compute_reward(self._x, x_next, u, terminated, truncated, term_reason)

        # Commit transition
        self._x = x_next
        self._V_prev = float(self._compute_V(self._x))

        obs = self._get_obs()

        info = self._gather_info(u, term_reason)
        return obs, float(reward), bool(terminated), bool(truncated), info

    
    def get_state(self) -> np.ndarray:
        """Return a copy of the current deputy states (n_deputies, 6)."""
        return self._x.copy()

    def get_goals(self) -> np.ndarray:
        """Return a copy of the current formation slot positions (n_deputies, 3)."""
        return self._goals.copy()

    def get_discrete_model(self) -> DiscreteLinearModel:
        """Return the discrete-time HCW model used in the current episode."""
        assert self._model is not None, "Model is available after reset()."
        return self._model

# ------------------------- Internals -------------------------

    def _sample_initial_states(self) -> np.ndarray:
        """Sample initial states with safety constraints and *reachability* in mind.
        """
        x0 = np.zeros((self.n, 6), dtype=np.float32)

        positions: list[np.ndarray] = []

        # A small extra margin helps avoid numerical edge cases right at constraint boundaries.
        kos_margin = 1.0  # [m]
        bound_margin = 1.0  # [m]

        for i in range(self.n):
            for _attempt in range(5000):
                # Random offset direction and magnitude
                vec = self._rng.normal(0.0, 1.0, size=3)
                vec /= (np.linalg.norm(vec) + 1e-9)
                r = float(self._rng.uniform(self.cfg.init_offset_min, self.cfg.init_offset_max))

                p = (self._goals[i] + r * vec).astype(np.float32)

                # Keep-out sphere safety
                if np.linalg.norm(p) <= self.cfg.keep_out_radius + kos_margin:
                    continue

                # Operating volume safety
                if np.linalg.norm(p) >= self.cfg.pos_bound - bound_margin:
                    continue

                # Separation safety vs. previously placed deputies
                if any(np.linalg.norm(p - q) < self.cfg.safe_radius for q in positions):
                    continue

                positions.append(p)
                break
            else:
                # Fallback: place along the radial direction from the goal.
                g = self._goals[i]
                gh = g / (np.linalg.norm(g) + 1e-9)
                p = (g + self.cfg.init_offset_max * gh).astype(np.float32)
                positions.append(p)

        # Velocities: small random relative velocities
        velocities = self._rng.normal(0.0, self.cfg.init_vel_std, size=(self.n, 3)).astype(np.float32)

        x0[:, 0:3] = np.stack(positions, axis=0)
        x0[:, 3:6] = velocities
        return x0

    def _compute_V(self, x: np.ndarray) -> float:
        """Tolerance-normalized shaping potential (log form).
        """
        pos = x[:, 0:3]
        vel = x[:, 3:6]

        # The *target* tolerances are used here rather than any curriculum-scheduled values..
        tol_p = max(1e-6, float(self.cfg.target_goal_pos_tol))
        tol_v = max(1e-6, float(self.cfg.target_goal_vel_tol))

        e_p = np.linalg.norm(pos - self._goals, axis=1) / tol_p
        e_v = np.linalg.norm(vel, axis=1) / tol_v

        pos_cost = float(np.mean(np.log1p(e_p ** 2)))
        vel_cost = float(np.mean(np.log1p(e_v ** 2)))

        V = float(self.cfg.w_pos) * pos_cost + float(self.cfg.w_vel) * vel_cost
        return float(V)

    def _pairwise_distances(self, pos: np.ndarray) -> np.ndarray:
        """Return pairwise distances matrix D where D[i,j] = ||p_i - p_j||."""
        diff = pos[:, None, :] - pos[None, :, :]
        D = np.linalg.norm(diff, axis=2)
        return D

    def _check_termination(self, x_next: np.ndarray) -> Tuple[bool, bool, str]:
        """Evaluate termination and truncation conditions for the proposed next state.
        """
        pos = x_next[:, 0:3]
        vel = x_next[:, 3:6]

        # Hard constraints: keep-out sphere
        d_chief = np.linalg.norm(pos, axis=1)
        if np.any(d_chief < self.cfg.keep_out_radius):
            return True, False, "KOS_VIOLATION"

        # Hard constraints: deputy-deputy collision
        D = self._pairwise_distances(pos)
        # Ignore diagonal by setting it large
        D = D + np.eye(self.n, dtype=float) * 1e9
        if np.any(D < self.cfg.collision_radius):
            return True, False, "DEPUTY_COLLISION"

        # Success: all within tolerance
        pos_err = np.linalg.norm(pos - self._goals, axis=1)
        vel_err = np.linalg.norm(vel, axis=1)
        if np.all(pos_err < self.cfg.goal_pos_tol) and np.all(vel_err < self.cfg.goal_vel_tol):
            return True, False, "SUCCESS"

        # Truncation: out of bounds or time limit
        if np.any(np.linalg.norm(pos, axis=1) > self.cfg.pos_bound):
            return False, True, "OUT_OF_BOUNDS"

        if self._step_count >= self.cfg.max_steps:
            return False, True, "TIME_LIMIT"

        return False, False, "IN_PROGRESS"

    def _compute_reward_fereoli(
        self,
        x: np.ndarray,
        x_next: np.ndarray,
        u_cmd: np.ndarray,
        terminated: bool,
        truncated: bool,
        term_reason: str,
    ) -> float:
        pos_next = x_next[:, 0:3]
        vel_next = x_next[:, 3:6]
        goals = self._goals

        # --- (1) Log^2 bonus on normalized state error ---
        # Build the 6N vector δx = [p_err; v] (desired v=0), normalize by assumed maxima,
        # then use ||δx_norm|| / sqrt(6N) ∈ [0,1] as the argument of log().
        N = int(self.n)
        pos_err = (pos_next - goals).reshape(-1)
        vel_err = vel_next.reshape(-1)
        x_vec = np.concatenate([pos_err, vel_err], axis=0).astype(np.float64)
        p_max = float(self.cfg.fereoli_pos_max)
        v_max = float(self.cfg.fereoli_vel_max)
        x_max = np.concatenate([np.full(3 * N, p_max), np.full(3 * N, v_max)], axis=0).astype(np.float64)
        x_norm = np.clip(x_vec / (x_max + 1e-12), -1.0, 1.0)
        ratio = float(np.linalg.norm(x_norm) / float(np.sqrt(x_norm.size)))
        ratio = float(np.clip(ratio, float(self.cfg.fereoli_eps), 1.0))
        r_bonus = float(self.cfg.fereoli_alpha) * float(np.log(ratio) ** 2)

        # --- (2) Exponential control-effort penalty ---
        # We normalize by the *magnitude* limit (sqrt(3) * u_max) since u_max is per-axis.
        u_mag = np.linalg.norm(u_cmd, axis=1)  # [N] accel magnitudes
        u_mag_max = float(np.sqrt(3.0) * float(self.cfg.u_max))
        u_norm = float(np.mean(u_mag) / (u_mag_max + 1e-12))
        u_norm = float(np.clip(u_norm, 0.0, 1.0))
        r_u = -float(self.cfg.fereoli_lambda_u) * float((np.exp(u_norm) ** 2) - 1.0)

        # --- (3) Soft safety margin penalties (exp^2) ---
        # 3a) inter-deputy separation
        d_min = float("inf")
        if N >= 2:
            for i in range(N):
                for j in range(i + 1, N):
                    d = float(np.linalg.norm(pos_next[i] - pos_next[j]))
                    if d < d_min:
                        d_min = d
        sep_margin = 0.0
        if np.isfinite(d_min) and d_min < float(self.cfg.safe_radius):
            sep_margin = float((float(self.cfg.safe_radius) - d_min) / float(self.cfg.safe_radius))
        sep_margin = float(np.clip(sep_margin, 0.0, 1.0))
        r_sep = -float(self.cfg.fereoli_lambda_sep) * float((np.exp(sep_margin) ** 2) - 1.0)

        # 3b) keep-out warning band (soft): start penalizing inside (KOS + safe_radius)
        r_chief = np.linalg.norm(pos_next, axis=1)
        r_min = float(np.min(r_chief))
        warn_band = float(self.cfg.safe_radius)
        warn_r = float(self.cfg.keep_out_radius) + warn_band
        kos_margin = 0.0
        if r_min < warn_r:
            kos_margin = float((warn_r - r_min) / (warn_band + 1e-12))
        kos_margin = float(np.clip(kos_margin, 0.0, 1.0))
        r_kos = -float(self.cfg.fereoli_lambda_kos) * float((np.exp(kos_margin) ** 2) - 1.0)

        # 3c) position bound warning band: penalize when approaching pos_bound
        r_max = float(np.max(r_chief))
        bound_band = float(self.cfg.safe_radius)
        warn_bound = float(self.cfg.pos_bound) - bound_band
        bound_margin = 0.0
        if r_max > warn_bound:
            bound_margin = float((r_max - warn_bound) / (bound_band + 1e-12))
        bound_margin = float(np.clip(bound_margin, 0.0, 1.0))
        r_bound = -float(self.cfg.fereoli_lambda_bound) * float((np.exp(bound_margin) ** 2) - 1.0)

        # --- (4) Mild time penalty to encourage faster completion ---
        r_time = -float(self.cfg.fereoli_w_time)

        reward = r_bonus + r_u + r_sep + r_kos + r_bound + r_time

        # --- (5) Terminal shaping (large success reward; moderate failure penalties) ---
        if terminated:
            if term_reason == "SUCCESS":
                reward += float(self.cfg.fereoli_r_success)
            elif term_reason in ("DEPUTY_COLLISION", "COLLISION"):
                reward -= float(self.cfg.fereoli_r_collision)
            elif term_reason == "KOS_VIOLATION":
                reward -= float(self.cfg.fereoli_r_kos)
        elif truncated:
            reward -= float(self.cfg.fereoli_r_timeout)

        return float(reward)

    def _compute_reward(
        self,
        x_prev: np.ndarray,
        x_next: np.ndarray,
        u: np.ndarray,
        terminated: bool,
        truncated: bool,
        term_reason: str,
    ) -> float:
        """Compute shared cooperative reward.
        """
        # Reward mode: select between the original potential-based shaping and a
        if str(self.cfg.reward_mode).lower() == "fereoli":
            return float(self._compute_reward_fereoli(x_prev, x_next, u, terminated, truncated, term_reason))

        V_next = self._compute_V(x_next)

        # Potential-based shaping 
        delta_V = float(self._V_prev - float(self.cfg.gamma) * float(V_next))

        # Normalized control effort 
        u_max = max(1e-9, float(self.cfg.u_max))
        u_norm_sq = float(np.mean((u / u_max) ** 2))
        control_pen = self.cfg.w_u * u_norm_sq

        pos_next = x_next[:, 0:3]
        vel_next = x_next[:, 3:6]

        # Partial slot completion bonus
        pos_err = np.linalg.norm(pos_next - self._goals, axis=1)
        vel_err = np.linalg.norm(vel_next, axis=1)
        in_tol = (pos_err < self.cfg.goal_pos_tol) & (vel_err < self.cfg.goal_vel_tol)
        slot_bonus = float(self.cfg.r_slot) * float(np.mean(in_tol))

        # ---------------- Soft safety shaping ----------------

        # Separation shaping penalty 
        D = self._pairwise_distances(pos_next)
        sep_pen = 0.0
        n_pairs = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                n_pairs += 1
                d = float(D[i, j])
                if d < self.cfg.safe_radius:
                    margin = 1.0 - (d / max(1e-6, float(self.cfg.safe_radius)))
                    sep_pen += margin * margin
        if n_pairs > 0:
            sep_pen = (sep_pen / n_pairs) * self.cfg.w_sep

        # Keep-out shaping penalty 
        d_chief = np.linalg.norm(pos_next, axis=1)
        kos_buffer = float(self.cfg.keep_out_radius + self.cfg.safe_radius)
        kos_margin = np.maximum(0.0, 1.0 - (d_chief / max(1e-6, kos_buffer)))
        kos_pen = float(np.mean(kos_margin**2)) * self.cfg.w_kos

        # Boundary shaping penalty near pos_bound
        d_bound = np.linalg.norm(pos_next, axis=1)
        bound_thr = 0.9 * float(self.cfg.pos_bound)
        bound_band = max(1e-6, float(self.cfg.pos_bound) - bound_thr)
        bound_margin = np.maximum(0.0, (d_bound - bound_thr) / bound_band)  # normalized 0..1+
        bound_pen = float(np.mean(bound_margin**2)) * self.cfg.w_bound

        time_pen = float(self.cfg.w_time)

        reward = float(self.cfg.w_progress) * delta_V + slot_bonus - control_pen - sep_pen - kos_pen - bound_pen - time_pen

        # ---------------- Terminal handling ----------------
        if terminated:
            if term_reason == "SUCCESS":
                reward += float(self.cfg.r_success)
            elif term_reason == "DEPUTY_COLLISION":
                reward -= float(self.cfg.r_collision)
            elif term_reason == "KOS_VIOLATION":
                reward -= float(self.cfg.r_kos_violation)

        if truncated and term_reason in {"OUT_OF_BOUNDS", "TIME_LIMIT"}:
            reward -= float(self.cfg.r_timeout)

        return float(reward)

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Construct dict observation: local_obs and global_state."""
        pos = self._x[:, 0:3]
        vel = self._x[:, 3:6]

        # Normalization scales 
        r_scale = self.cfg.pos_bound
        v_scale = max(1e-6, float(self._n_episode) * float(self.cfg.pos_bound))

        local_obs = np.zeros((self.n, self._obs_dim), dtype=np.float32)

        for i in range(self.n):
            # Local information available to deputy i (normalized):
            #   - absolute relative position p_i
            #   - absolute relative velocity v_i
            #   - assigned slot position p*_i
            p_i = pos[i] / r_scale
            v_i = vel[i] / v_scale
            g_i = self._goals[i] / r_scale

            feats = [p_i, v_i, g_i]
            if self.cfg.include_n_in_obs:
                n_ratio = float(self._n_episode / max(1e-9, float(self.cfg.n_mean)))
                feats.append(np.array([n_ratio], dtype=np.float32))

            # Relative state to other deputies
            for j in range(self.n):
                if j == i:
                    continue
                dp = (pos[i] - pos[j]) / r_scale
                dv = (vel[i] - vel[j]) / v_scale
                feats.extend([dp, dv])

            local_obs[i] = np.concatenate(feats, axis=0).astype(np.float32)

        # Global state: concat all deputy states and goals, normalized
        x_norm = self._x.copy()
        x_norm[:, 0:3] /= r_scale
        x_norm[:, 3:6] /= v_scale
        g_norm = self._goals / r_scale
        global_state = np.concatenate([x_norm.reshape(-1), g_norm.reshape(-1)], axis=0).astype(np.float32)
        if self.cfg.include_n_in_obs:
            n_ratio = np.array([float(self._n_episode / max(1e-9, float(self.cfg.n_mean)))], dtype=np.float32)
            global_state = np.concatenate([global_state, n_ratio], axis=0)

        # Finite-horizon awareness for the centralized critic.
        # Normalize to [0,1] so this feature is scale-consistent.
        t_norm = float(self._step_count) / float(max(1, int(self.cfg.max_steps)))
        t_norm = float(np.clip(t_norm, 0.0, 1.0))
        global_state = np.concatenate([global_state, np.array([t_norm], dtype=np.float32)], axis=0)

        return {"local_obs": local_obs, "global_state": global_state}

    def _gather_info(self, u: np.ndarray, term_reason: str) -> Dict[str, Any]:
        """Collect per-step diagnostic information for logging and evaluation.
        """
        pos = self._x[:, 0:3]
        vel = self._x[:, 3:6]

        pos_err = np.linalg.norm(pos - self._goals, axis=1)
        vel_err = np.linalg.norm(vel, axis=1)

        D = self._pairwise_distances(pos)
        # Ignore diagonal
        D = D + np.eye(self.n, dtype=float) * 1e9
        min_sep = float(np.min(D))

        info: Dict[str, Any] = {
            "step": self._step_count,
            "term_reason": term_reason,
            "pos_err_mean": float(np.mean(pos_err)),
            "pos_err_max": float(np.max(pos_err)),
            "vel_err_mean": float(np.mean(vel_err)),
            "min_separation": min_sep,
            "u_rms": float(np.sqrt(np.mean(u**2))),
            "u_sum_sq": float(np.sum(u**2)),
            "n_episode": float(self._n_episode),
        }
        return info
