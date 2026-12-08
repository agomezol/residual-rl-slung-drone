"""
Analytical Hover Linearization, Exact ZOH Discretization, and LQR Controller
for the 2D Slung-Load Quadrotor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are

from src.physics import PhysicsParams, wrap_angle


def linearize_hover(params: PhysicsParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact continuous-time state-space matrices (A, B) linearized
    around hover equilibrium:
        s* = [x*, y*, 0, 0, 0, 0, 0, 0],  u* = [M*g, 0],  wind = [0, 0].
    """
    M = params.total_mass
    m_d = params.m_d
    m_p = params.m_p
    I_d = params.I_d
    L = params.L
    g = params.g

    A = np.zeros((8, 8), dtype=np.float64)
    B = np.zeros((8, 2), dtype=np.float64)

    # Kinematics: dq/dt = v
    A[0, 4] = 1.0
    A[1, 5] = 1.0
    A[2, 6] = 1.0
    A[3, 7] = 1.0

    # ddx
    A[4, 2] = -(M / m_d) * g
    A[4, 3] = (m_p / m_d) * g
    A[4, 7] = params.c_phi / (m_d * L)

    # ddy
    B[5, 0] = 1.0 / M

    # ddtheta
    A[6, 6] = -params.c_theta / I_d
    B[6, 1] = 1.0 / I_d

    # ddphi
    A[7, 2] = (M / (m_d * L)) * g
    A[7, 3] = -(M / (m_d * L)) * g
    A[7, 7] = -(M * params.c_phi) / (m_d * m_p * L * L)

    return A, B


def discretize_zoh(
    A: np.ndarray, B: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact zero-order hold discretization via Van Loan block matrix exponential.
    Handles singular A matrices without numerical issues.
    """
    n = A.shape[0]
    m = B.shape[1]
    aug = np.zeros((n + m, n + m), dtype=np.float64)
    aug[:n, :n] = A * dt
    aug[:n, n:] = B * dt
    exp_aug = expm(aug)
    return exp_aug[:n, :n], exp_aug[:n, n:]


def controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Construct controllability matrix [B, A B, ..., A^(n-1) B]."""
    n = A.shape[0]
    blocks = [B]
    curr = B
    for _ in range(1, n):
        curr = A @ curr
        blocks.append(curr)
    return np.hstack(blocks)


@dataclass
class LQRConfig:
    """Cost matrices Q (state) and R (control) for discrete/continuous LQR."""
    # State order: [x, y, theta, phi, vx, vy, vtheta, vphi]
    q_diag: Tuple[float, ...] = (4.0, 9.0, 4.0, 25.0, 6.0, 8.0, 0.5, 5.0)
    # Control order: [delta_T, delta_tau]
    r_diag: Tuple[float, ...] = (0.25, 4.0)
    dt: float = 0.02
    discrete: bool = True

    @property
    def Q(self) -> np.ndarray:
        return np.diag(np.asarray(self.q_diag, dtype=np.float64))

    @property
    def R(self) -> np.ndarray:
        return np.diag(np.asarray(self.r_diag, dtype=np.float64))


class LQRController:
    """
    Model-based Linear Quadratic Regulator around nominal hover equilibrium.
    Designed to act both as a standalone baseline (Week 2) and as the base
    stabilizing policy inside Residual RL (Week 3).
    """

    def __init__(
        self,
        nominal_params: Optional[PhysicsParams] = None,
        config: Optional[LQRConfig] = None,
    ):
        self.params = nominal_params if nominal_params is not None else PhysicsParams()
        self.config = config if config is not None else LQRConfig()

        self.A, self.B = linearize_hover(self.params)
        self.Ad, self.Bd = discretize_zoh(self.A, self.B, self.config.dt)

        Q = self.config.Q
        R = self.config.R

        if self.config.discrete:
            self.P = solve_discrete_are(self.Ad, self.Bd, Q, R)
            self.K = np.linalg.solve(R + self.Bd.T @ self.P @ self.Bd, self.Bd.T @ self.P @ self.Ad)
            self.closed_loop_eigs = np.linalg.eigvals(self.Ad - self.Bd @ self.K)
        else:
            self.P = solve_continuous_are(self.A, self.B, Q, R)
            self.K = np.linalg.solve(R, self.B.T @ self.P)
            self.closed_loop_eigs = np.linalg.eigvals(self.A - self.B @ self.K)

    def compute_forces(self, state: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
        """Compute physical (T_cmd [N], tau_cmd [N*m]) from raw 8D state and 2D target."""
        err = np.asarray(state, dtype=np.float64).copy()
        err[0] -= float(target[0])
        err[1] -= float(target[1])
        err[2] = wrap_angle(err[2])
        err[3] = wrap_angle(err[3])

        delta_u = -self.K @ err
        T_cmd = self.params.hover_thrust + float(delta_u[0])
        tau_cmd = float(delta_u[1])
        return T_cmd, tau_cmd

    def compute_action(self, state: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Compute normalized Gymnasium action in [-1, 1]^2."""
        T_cmd, tau_cmd = self.compute_forces(state, target)
        a0 = (T_cmd / self.params.max_rotor_thrust) - 1.0
        a1 = tau_cmd / self.params.max_torque
        return np.clip(np.array([a0, a1], dtype=np.float32), -1.0, 1.0)

    def __call__(self, obs: np.ndarray, info: Dict) -> np.ndarray:
        """Standard policy interface compatible with src.benchmark.evaluate_policy."""
        return self.compute_action(info["state"], info["target"])
