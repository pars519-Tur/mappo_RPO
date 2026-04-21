"""controllers.py

Classical guidance/control baselines for comparison against learning-based policies.


"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from .dynamics import DiscreteLinearModel


@dataclass
class LQRConfig:
    """Configuration for the LQR+APF baseline controller.
    """

    # LQR cost weights 
    Q_pos: float = 2.0
    Q_vel: float = 0.5
    R_u: float = 100.0  # penalty on normalized action 

    # Potential field gains
    k_sep: float = 2.0e-3  # repulsion gain between deputies
    k_kos: float = 2.0e-3  # repulsion gain from keep-out boundary

    # Distances
    safe_radius: float = 8.0
    keep_out_radius: float = 10.0

    # Actuation
    u_max: float = 2.0e-3  # [m/s^2]


def dlqr(Phi: np.ndarray, Gamma: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Solve the discrete-time LQR gain K for x_{k+1} = Phi x_k + Gamma u_k."""
    P = solve_discrete_are(Phi, Gamma, Q, R)
    K = np.linalg.inv(Gamma.T @ P @ Gamma + R) @ (Gamma.T @ P @ Phi)
    return K


def discrete_equilibrium_input(model: DiscreteLinearModel, x_ref: np.ndarray) -> np.ndarray:
    """Compute the constant input u_eq that makes x_ref a fixed point of the *discrete* model.
    """
    rhs = (np.eye(model.Phi.shape[0]) - model.Phi) @ x_ref
    u_eq, *_ = np.linalg.lstsq(model.Gamma, rhs, rcond=None)
    return u_eq


class LQRWithPotentialFieldController:
    """Per-agent LQR with APF-style repulsive terms for collision avoidance.
    """

    def __init__(self, model: DiscreteLinearModel, cfg: LQRConfig):
        self.model = model
        self.cfg = cfg

        # Build Q and R for state [pos(3), vel(3)]
        Q = np.diag([cfg.Q_pos] * 3 + [cfg.Q_vel] * 3)
        # The LQR is designed in normalized-action coordinates (a ∈ [-1, 1]) by
        # substituting u = u_max * a and incorporating u_max into the input matrix:
        # Gamma_a = Gamma * u_max.  This keeps R_u scale-independent of the physical
        # actuation limit, simplifying gain tuning.
        R = np.diag([cfg.R_u] * 3)
        self.Gamma_a = model.Gamma * float(cfg.u_max)
        self.K_a = dlqr(model.Phi, self.Gamma_a, Q, R)

    def act(self, x: np.ndarray, goals: np.ndarray) -> np.ndarray:
        """Compute acceleration commands for all deputies.
        """
        n = x.shape[0]
        pos = x[:, 0:3]
        vel = x[:, 3:6]

        u = np.zeros((n, 3), dtype=np.float32)

        # LQR tracking term in normalized-action coordinates
        for i in range(n):
            e = np.zeros((6,), dtype=float)
            e[0:3] = pos[i] - goals[i]
            e[3:6] = vel[i]  # v_goal = 0

            # Feedforward equilibrium acceleration for the nonzero slot
            x_ref = np.zeros((6,), dtype=float)
            x_ref[0:3] = goals[i]
            u_eq = discrete_equilibrium_input(self.model, x_ref)  # m/s^2
            a_eq = u_eq / max(1e-9, float(self.cfg.u_max))         # normalize to [-1,1] scale

            # LQR on normalized action: a = a_eq - K_a e
            a_cmd = a_eq - self.K_a @ e
            a_cmd = np.clip(a_cmd, -1.0, 1.0)

            u[i] = (float(self.cfg.u_max) * a_cmd).astype(np.float32)

        # Add repulsive potentials 
        u += self._repulsion_terms(pos).astype(np.float32)

        # Saturate to actuation limits 
        u = np.clip(u, -self.cfg.u_max, self.cfg.u_max)
        return u

    def _repulsion_terms(self, pos: np.ndarray) -> np.ndarray:
        """Repulsive accelerations from deputy-deputy proximity and keep-out sphere."""
        n = pos.shape[0]
        u_rep = np.zeros((n, 3), dtype=float)

        # Deputy-deputy repulsion
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dvec = pos[i] - pos[j]
                d = np.linalg.norm(dvec) + 1e-9
                if d < self.cfg.safe_radius:
                    # Repulsive potential field: gradient of (1/d - 1/d_0)^2 / 2
                    # evaluated at separation d, capped at the onset distance d_0 = safe_radius.
                    strength = self.cfg.k_sep * (1.0 / d - 1.0 / self.cfg.safe_radius) / (d**2)
                    u_rep[i] += strength * (dvec / d)

        # Keep-out repulsion 
        for i in range(n):
            r = np.linalg.norm(pos[i]) + 1e-9
            if r < self.cfg.keep_out_radius + self.cfg.safe_radius:
                # Repel away from the origin as we approach the keep-out boundary.
                margin = max(0.0, (self.cfg.keep_out_radius + self.cfg.safe_radius) - r)
                strength = self.cfg.k_kos * margin / (r**2)
                u_rep[i] += strength * (pos[i] / r)

        return u_rep
