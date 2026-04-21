"""dynamics.py

Linearized relative motion dynamics for close-proximity spacecraft operations.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class DiscreteLinearModel:
    """Discrete-time linear model: x_{k+1} = Phi x_k + Gamma u_k."""
    Phi: np.ndarray  # (nx, nx)
    Gamma: np.ndarray  # (nx, nu)


def mean_motion(mu: float, semi_major_axis: float) -> float:
    """Compute mean motion n = sqrt(mu / a^3).
    """
    return float(np.sqrt(mu / (semi_major_axis ** 3)))


def hcw_continuous_matrices(n: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return continuous-time (A, B) matrices for the HCW model.
    """
    A = np.zeros((6, 6), dtype=float)
    B = np.zeros((6, 3), dtype=float)

    # Position derivatives
    A[0, 3] = 1.0
    A[1, 4] = 1.0
    A[2, 5] = 1.0

    # Velocity derivatives (HCW)
    A[3, 0] = 3.0 * n**2
    A[3, 4] = 2.0 * n

    A[4, 3] = -2.0 * n

    A[5, 2] = -1.0 * n**2

    # Input affects accelerations directly
    B[3, 0] = 1.0
    B[4, 1] = 1.0
    B[5, 2] = 1.0

    return A, B


def discretize_linear_system(A: np.ndarray, B: np.ndarray, dt: float) -> DiscreteLinearModel:
    """Discretize (A,B) using a matrix exponential of an augmented matrix.
    """
    nx = A.shape[0]
    nu = B.shape[1]
    M = np.zeros((nx + nu, nx + nu), dtype=float)
    M[:nx, :nx] = A
    M[:nx, nx:] = B

    Mexp = expm(M * dt)
    Phi = Mexp[:nx, :nx]
    Gamma = Mexp[:nx, nx:]

    return DiscreteLinearModel(Phi=Phi, Gamma=Gamma)


def propagate_discrete(model: DiscreteLinearModel, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Propagate one step with x_{k+1} = Phi x_k + Gamma u_k."""
    return model.Phi @ x + model.Gamma @ u
