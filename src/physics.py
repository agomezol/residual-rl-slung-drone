# Pega aquí todo el contenido completo de src/physics.py
"""
2D Quadrotor with Suspended Slung Load: Exact Lagrangian Dynamics,
RK4 Integrator, Motor Saturation, Cable Tension & Stochastic Wind Model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class PhysicsParams:
    """Physical parameters of the 2D drone + slung payload system."""
    m_d: float = 1.2              # Drone mass [kg]
    m_p: float = 0.5              # Payload mass [kg]
    I_d: float = 0.03             # Drone moment of inertia [kg*m^2]
    L: float = 1.0                # Cable length [m]
    arm_length: float = 0.25      # Distance from drone CoM to each rotor [m]
    g: float = 9.81               # Gravitational acceleration [m/s^2]

    # Actuator limits (each rotor produces thrust in [0, max_rotor_thrust])
    # Nominal hover total thrust = (1.2 + 0.5) * 9.81 = 16.68 N -> TWR ~ 2.16
    max_rotor_thrust: float = 18.0  # [N] per rotor

    # Quadratic aerodynamic drag coefficients: F_drag = -k * ||v_rel|| * v_rel
    # k = 0.5 * rho * C_D * A
    k_d: float = 0.06             # Drone drag coefficient [kg/m]
    k_p: float = 0.05             # Payload drag coefficient [kg/m]

    # Viscous rotational damping
    c_theta: float = 0.01         # Drone pitch damping [N*m*s/rad]
    c_phi: float = 0.005          # Cable pivot damping [N*m*s/rad]

    @property
    def total_mass(self) -> float:
        return self.m_d + self.m_p

    @property
    def hover_thrust(self) -> float:
        return self.total_mass * self.g

    @property
    def max_total_thrust(self) -> float:
        return 2.0 * self.max_rotor_thrust

    @property
    def max_torque(self) -> float:
        return self.arm_length * self.max_rotor_thrust


@dataclass
class GustEvent:
    """Smooth aerospace 1-cosine discrete wind gust."""
    t_start: float                # Start time [s]
    duration: float               # Duration [s]
    amp_x: float                  # Peak horizontal velocity [m/s]
    amp_y: float = 0.0            # Peak vertical velocity [m/s]

    def evaluate(self, t: float) -> Tuple[float, float]:
        if self.t_start <= t <= self.t_start + self.duration and self.duration > 0.0:
            phase = 2.0 * np.pi * (t - self.t_start) / self.duration
            factor = 0.5 * (1.0 - np.cos(phase))
            return self.amp_x * factor, self.amp_y * factor
        return 0.0, 0.0


@dataclass
class WindConfig:
    """Configuration for Ornstein-Uhlenbeck turbulence + discrete gusts."""
    enabled: bool = True
    mean_x: float = 0.0           # Mean horizontal wind [m/s]
    mean_y: float = 0.0           # Mean vertical wind [m/s]
    std_x: float = 2.5            # Stationary std dev horizontal [m/s]
    std_y: float = 0.8            # Stationary std dev vertical [m/s]
    tau: float = 1.5              # Correlation time constant [s]
    gusts: List[GustEvent] = field(default_factory=list)


class WindModel:
    """Exact discrete-time Ornstein-Uhlenbeck wind generator with 1-cosine gusts."""

    def __init__(self, config: Optional[WindConfig] = None):
        self.config = config if config is not None else WindConfig()
        self.w_ou = np.array([self.config.mean_x, self.config.mean_y], dtype=np.float64)
        self.t = 0.0

    def reset(
        self,
        rng: Optional[np.random.Generator] = None,
        config: Optional[WindConfig] = None,
    ) -> np.ndarray:
        if config is not None:
            self.config = config
        self.t = 0.0
        if not self.config.enabled:
            self.w_ou = np.zeros(2, dtype=np.float64)
            return self.get_wind(0.0)

        # Initialize from stationary distribution
        if rng is None:
            rng = np.random.default_rng()
        self.w_ou = np.array([
            self.config.mean_x + self.config.std_x * rng.standard_normal(),
            self.config.mean_y + self.config.std_y * rng.standard_normal(),
        ], dtype=np.float64)
        return self.get_wind(0.0)

    def step(self, dt: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        self.t += dt
        if not self.config.enabled:
            return np.zeros(2, dtype=np.float64)

        if rng is None:
            rng = np.random.default_rng()

        decay = np.exp(-dt / max(self.config.tau, 1e-6))
        noise_scale = np.sqrt(max(0.0, 1.0 - decay * decay))

        eps = rng.standard_normal(2)
        mean = np.array([self.config.mean_x, self.config.mean_y], dtype=np.float64)
        std = np.array([self.config.std_x, self.config.std_y], dtype=np.float64)

        self.w_ou = mean + (self.w_ou - mean) * decay + std * noise_scale * eps
        return self.get_wind(self.t)

    def get_wind(self, t: Optional[float] = None) -> np.ndarray:
        if not self.config.enabled:
            return np.zeros(2, dtype=np.float64)
        eval_t = self.t if t is None else t
        gx, gy = 0.0, 0.0
        for gust in self.config.gusts:
            dx, dy = gust.evaluate(eval_t)
            gx += dx
            gy += dy
        return np.array([self.w_ou[0] + gx, self.w_ou[1] + gy], dtype=np.float64)


class SlungLoadDynamics:
    """
    Exact continuous-time dynamics and RK4 integrator for a 2D drone
    carrying a suspended point-mass payload.

    State vector s (shape 8,):
        [x, y, theta, phi, vx, vy, vtheta, vphi]
    Control vector u (shape 2,):
        [T_cmd, tau_cmd]  (total thrust [N], pitch torque [N*m])
    """

    def __init__(self, params: Optional[PhysicsParams] = None):
        self.p = params if params is not None else PhysicsParams()

    def apply_motor_limits(self, T_cmd: float, tau_cmd: float) -> Tuple[float, float, float, float]:
        """
        Map desired (T, tau) to individual rotor thrusts (f_L, f_R), apply
        physical saturation [0, max_rotor_thrust], and return actual (T, tau, f_L, f_R).
        """
        d = self.p.arm_length
        f_L = 0.5 * T_cmd - 0.5 * tau_cmd / d
        f_R = 0.5 * T_cmd + 0.5 * tau_cmd / d

        f_L = float(np.clip(f_L, 0.0, self.p.max_rotor_thrust))
        f_R = float(np.clip(f_R, 0.0, self.p.max_rotor_thrust))

        T_actual = f_L + f_R
        tau_actual = d * (f_R - f_L)
        return T_actual, tau_actual, f_L, f_R

    def payload_kinematics(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return payload position (xp, yp) and velocity (vxp, vyp)."""
        x, y, _, phi, vx, vy, _, vphi = state
        L = self.p.L
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        pos_p = np.array([x + L * s_phi, y - L * c_phi], dtype=np.float64)
        vel_p = np.array([vx + L * vphi * c_phi, vy + L * vphi * s_phi], dtype=np.float64)
        return pos_p, vel_p

    def aerodynamic_forces(
        self, state: np.ndarray, wind: np.ndarray
    ) -> Tuple[float, float, float, float]:
        """Compute quadratic drag forces (Fdx, Fdy, Fpx, Fpy) given wind (wx, wy)."""
        _, _, _, phi, vx, vy, _, vphi = state
        wx, wy = float(wind[0]), float(wind[1])
        L = self.p.L

        vxp = vx + L * vphi * np.cos(phi)
        vyp = vy + L * vphi * np.sin(phi)

        vdx_rel = vx - wx
        vdy_rel = vy - wy
        vpx_rel = vxp - wx
        vpy_rel = vyp - wy

        vd_norm = np.hypot(vdx_rel, vdy_rel)
        vp_norm = np.hypot(vpx_rel, vpy_rel)

        Fdx = -self.p.k_d * vd_norm * vdx_rel
        Fdy = -self.p.k_d * vd_norm * vdy_rel
        Fpx = -self.p.k_p * vp_norm * vpx_rel
        Fpy = -self.p.k_p * vp_norm * vpy_rel
        return Fdx, Fdy, Fpx, Fpy

    def mass_matrix_and_rhs(
        self,
        state: np.ndarray,
        T: float,
        tau: float,
        wind: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Explicitly construct M(q) and RHS R(q, dq, u, w) for M(q) * ddq = R.
        Useful for verification, linearization (Week 2 LQR), and diagnostics.
        """
        p = self.p
        _, _, theta, phi, _, _, vtheta, vphi = state
        M = p.total_mass
        L = p.L
        c_phi, s_phi = np.cos(phi), np.sin(phi)

        Fdx, Fdy, Fpx, Fpy = self.aerodynamic_forces(state, wind)

        Qx = -T * np.sin(theta) + Fdx + Fpx
        Qy = T * np.cos(theta) + Fdy + Fpy
        Qtheta = tau - p.c_theta * vtheta
        Qphi = L * (Fpx * c_phi + Fpy * s_phi) - p.c_phi * vphi

        M_mat = np.array([
            [M, 0.0, 0.0, p.m_p * L * c_phi],
            [0.0, M, 0.0, p.m_p * L * s_phi],
            [0.0, 0.0, p.I_d, 0.0],
            [p.m_p * L * c_phi, p.m_p * L * s_phi, 0.0, p.m_p * L * L],
        ], dtype=np.float64)

        rhs = np.array([
            Qx + p.m_p * L * s_phi * (vphi ** 2),
            Qy - M * p.g - p.m_p * L * c_phi * (vphi ** 2),
            Qtheta,
            Qphi - p.m_p * p.g * L * s_phi,
        ], dtype=np.float64)

        return M_mat, rhs

    def accelerations(
        self,
        state: np.ndarray,
        T: float,
        tau: float,
        wind: np.ndarray,
    ) -> np.ndarray:
        """
        Closed-form analytical solution for [ddx, ddy, ddtheta, ddphi].
        Algebraically identical to np.linalg.solve(M_mat, rhs), ~5x faster.
        """
        p = self.p
        _, _, theta, phi, _, _, vtheta, vphi = state
        M = p.total_mass
        L = p.L
        c_phi, s_phi = np.cos(phi), np.sin(phi)

        Fdx, Fdy, Fpx, Fpy = self.aerodynamic_forces(state, wind)

        Qx = -T * np.sin(theta) + Fdx + Fpx
        Qy = T * np.cos(theta) + Fdy + Fpy
        Qtheta = tau - p.c_theta * vtheta
        Qphi = L * (Fpx * c_phi + Fpy * s_phi) - p.c_phi * vphi

        Rx = Qx + p.m_p * L * s_phi * (vphi ** 2)
        Ry = Qy - M * p.g - p.m_p * L * c_phi * (vphi ** 2)
        Rphi = Qphi - p.m_p * p.g * L * s_phi

        ddphi = (M * Rphi - p.m_p * L * (Rx * c_phi + Ry * s_phi)) / (p.m_d * p.m_p * L * L)
        ddx = (Rx - p.m_p * L * c_phi * ddphi) / M
        ddy = (Ry - p.m_p * L * s_phi * ddphi) / M
        ddtheta = Qtheta / p.I_d

        return np.array([ddx, ddy, ddtheta, ddphi], dtype=np.float64)

    def state_derivative(
        self,
        state: np.ndarray,
        T: float,
        tau: float,
        wind: np.ndarray,
    ) -> np.ndarray:
        """Return ds/dt = [vx, vy, vtheta, vphi, ddx, ddy, ddtheta, ddphi]."""
        acc = self.accelerations(state, T, tau, wind)
        return np.concatenate([state[4:8], acc])

    def step_rk4(
        self,
        state: np.ndarray,
        T_cmd: float,
        tau_cmd: float,
        wind: np.ndarray,
        dt: float,
        enforce_limits: bool = True,
    ) -> Tuple[np.ndarray, float, float, float, float]:
        """
        Advance physical state by dt using classical 4th-order Runge-Kutta (RK4).
        Returns (next_state, T_actual, tau_actual, f_L, f_R).
        """
        if enforce_limits:
            T, tau, f_L, f_R = self.apply_motor_limits(T_cmd, tau_cmd)
        else:
            T, tau = float(T_cmd), float(tau_cmd)
            f_L = 0.5 * T - 0.5 * tau / self.p.arm_length
            f_R = 0.5 * T + 0.5 * tau / self.p.arm_length

        k1 = self.state_derivative(state, T, tau, wind)
        k2 = self.state_derivative(state + 0.5 * dt * k1, T, tau, wind)
        k3 = self.state_derivative(state + 0.5 * dt * k2, T, tau, wind)
        k4 = self.state_derivative(state + dt * k3, T, tau, wind)

        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Wrap angles cleanly into (-pi, pi]
        next_state[2] = wrap_angle(next_state[2])
        next_state[3] = wrap_angle(next_state[3])
        return next_state, T, tau, f_L, f_R

    def cable_tension(
        self,
        state: np.ndarray,
        T: float,
        tau: float,
        wind: np.ndarray,
    ) -> float:
        """
        Compute instantaneous tension T_c [N] in the cable.
        Positive = taut; <= 0 indicates slack-cable regime.
        """
        _, _, _, phi, _, _, _, vphi = state
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        ddx, ddy, _, _ = self.accelerations(state, T, tau, wind)
        _, _, Fpx, Fpy = self.aerodynamic_forces(state, wind)

        # Projection of m_p * (a_p - g) - F_p_aero onto radial vector e_r = (-sin(phi), cos(phi))
        radial_acc = -ddx * s_phi + (ddy + self.p.g) * c_phi + self.p.L * (vphi ** 2)
        radial_drag = -Fpx * s_phi + Fpy * c_phi
        return float(self.p.m_p * radial_acc - radial_drag)

    def mechanical_energy(self, state: np.ndarray) -> Tuple[float, float, float]:
        """Return (kinetic_energy K, potential_energy V, total_energy E = K + V)."""
        p = self.p
        _, y, _, phi, vx, vy, vtheta, vphi = state
        M = p.total_mass
        L = p.L

        K = (
            0.5 * M * (vx * vx + vy * vy)
            + 0.5 * p.I_d * (vtheta * vtheta)
            + 0.5 * p.m_p * (L * L) * (vphi * vphi)
            + p.m_p * L * vphi * (vx * np.cos(phi) + vy * np.sin(phi))
        )
        V = M * p.g * y - p.m_p * p.g * L * np.cos(phi)
        return float(K), float(V), float(K + V)


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
