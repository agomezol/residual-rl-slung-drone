# Pega aquí todo el contenido completo de src/env.py
"""
Gymnasium environment for 2D Quadrotor with Slung Load in Turbulent Wind.
Supports domain randomization, deterministic seeding, and Matplotlib 2D rendering.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.physics import (
    GustEvent,
    PhysicsParams,
    SlungLoadDynamics,
    WindConfig,
    WindModel,
)


class SlungLoadDroneEnv(gym.Env):
    """
    2D Agile Slung-Load Drone Transport Environment.

    Goal:
        Move the drone (and stabilize the suspended payload) to a target
        position (x_target, y_target) under turbulent wind and gusts while
        minimizing payload swing and control effort.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        params: Optional[PhysicsParams] = None,
        wind_config: Optional[WindConfig] = None,
        dt_ctrl: float = 0.02,          # 50 Hz control frequency
        physics_substeps: int = 4,      # 200 Hz RK4 integration (dt = 0.005 s)
        max_steps: int = 500,           # 10 seconds per episode
        bounds: Tuple[float, float, float, float] = (-6.0, 6.0, -3.5, 4.5),
        max_tilt_rad: float = np.deg2rad(80.0),
        domain_randomization: bool = False,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.base_params = params if params is not None else PhysicsParams()
        self.base_wind_config = wind_config if wind_config is not None else WindConfig()

        self.dt_ctrl = float(dt_ctrl)
        self.physics_substeps = int(physics_substeps)
        self.dt_phys = self.dt_ctrl / self.physics_substeps
        self.max_steps = int(max_steps)
        self.x_min, self.x_max, self.y_min, self.y_max = bounds
        self.max_tilt_rad = float(max_tilt_rad)
        self.domain_randomization = bool(domain_randomization)
        self.render_mode = render_mode

        self.dynamics = SlungLoadDynamics(replace(self.base_params))
        self.wind_model = WindModel(self.base_wind_config)

        # Normalized action space: a[0] -> total thrust, a[1] -> pitch torque
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # 10D observation:
        # [x_err, y_err, vx, vy, sin(theta), cos(theta), vtheta, sin(phi), cos(phi), vphi]
        obs_high = np.array(
            [20.0, 20.0, 25.0, 25.0, 1.0, 1.0, 30.0, 1.0, 1.0, 30.0],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-obs_high, high=obs_high, dtype=np.float32
        )

        # Episode state variables
        self.state = np.zeros(8, dtype=np.float64)
        self.target = np.zeros(2, dtype=np.float64)
        self.current_wind = np.zeros(2, dtype=np.float64)
        self.last_motor_thrusts = (0.0, 0.0)
        self.last_tension = 0.0
        self.step_count = 0
        self.sim_time = 0.0

        # Rendering state
        self._fig = None
        self._ax = None
        self._trail_drone: deque = deque(maxlen=120)
        self._trail_payload: deque = deque(maxlen=120)

    # ------------------------------------------------------------------
    # Action conversion utilities (shared with Week 2 LQR & Week 3 Residual RL)
    # ------------------------------------------------------------------
    def action_to_forces(self, action: np.ndarray) -> Tuple[float, float]:
        """Map normalized action in [-1, 1]^2 to physical (T_cmd [N], tau_cmd [N*m])."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        T_cmd = (a[0] + 1.0) * self.base_params.max_rotor_thrust
        tau_cmd = a[1] * self.base_params.max_torque
        return float(T_cmd), float(tau_cmd)

    def forces_to_action(self, T_cmd: float, tau_cmd: float) -> np.ndarray:
        """Inverse mapping from physical (T_cmd, tau_cmd) to normalized [-1, 1]^2."""
        a0 = (T_cmd / self.base_params.max_rotor_thrust) - 1.0
        a1 = tau_cmd / self.base_params.max_torque
        return np.clip(np.array([a0, a1], dtype=np.float32), -1.0, 1.0)

    # ------------------------------------------------------------------
    # Core Gymnasium API
    # ------------------------------------------------------------------
    def _sample_episode_physics(self) -> Tuple[PhysicsParams, WindConfig]:
        if not self.domain_randomization:
            return replace(self.base_params), replace(self.base_wind_config)

        rng = self.np_random
        params = replace(
            self.base_params,
            m_p=float(self.base_params.m_p * rng.uniform(0.6, 1.5)),
            L=float(self.base_params.L * rng.uniform(0.75, 1.35)),
            k_p=float(self.base_params.k_p * rng.uniform(0.7, 1.4)),
        )

        # Randomize wind mean, turbulence and 1-2 discrete gusts
        gusts = []
        if self.base_wind_config.enabled:
            n_gusts = int(rng.integers(1, 3))
            for _ in range(n_gusts):
                gusts.append(
                    GustEvent(
                        t_start=float(rng.uniform(1.0, 7.0)),
                        duration=float(rng.uniform(0.8, 2.2)),
                        amp_x=float(rng.uniform(-10.0, 10.0)),
                        amp_y=float(rng.uniform(-2.0, 2.0)),
                    )
                )

        wind_cfg = WindConfig(
            enabled=self.base_wind_config.enabled,
            mean_x=float(rng.uniform(-3.0, 3.0)),
            mean_y=float(rng.uniform(-0.5, 0.5)),
            std_x=float(rng.uniform(1.0, 3.5)),
            std_y=float(rng.uniform(0.3, 1.2)),
            tau=float(rng.uniform(0.8, 2.5)),
            gusts=gusts,
        )
        return params, wind_cfg

    def _get_obs(self) -> np.ndarray:
        x, y, theta, phi, vx, vy, vtheta, vphi = self.state
        obs = np.array([
            x - self.target[0],
            y - self.target[1],
            vx,
            vy,
            np.sin(theta),
            np.cos(theta),
            vtheta,
            np.sin(phi),
            np.cos(phi),
            vphi,
        ], dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _get_info(self, T_actual: float = 0.0, tau_actual: float = 0.0) -> Dict[str, Any]:
        pos_p, vel_p = self.dynamics.payload_kinematics(self.state)
        K, V, E = self.dynamics.mechanical_energy(self.state)
        return {
            "state": self.state.copy(),
            "target": self.target.copy(),
            "payload_pos": pos_p,
            "payload_vel": vel_p,
            "wind": self.current_wind.copy(),
            "T_actual": float(T_actual),
            "tau_actual": float(tau_actual),
            "motor_thrusts": self.last_motor_thrusts,
            "cable_tension": float(self.last_tension),
            "slack_cable": bool(self.last_tension <= 0.0),
            "energy": (K, V, E),
            "sim_time": float(self.sim_time),
            "m_p": float(self.dynamics.p.m_p),
            "L": float(self.dynamics.p.L),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        ep_params, ep_wind = self._sample_episode_physics()
        if "params" in options:
            ep_params = options["params"]
        if "wind_config" in options:
            ep_wind = options["wind_config"]

        self.dynamics = SlungLoadDynamics(ep_params)
        self.current_wind = self.wind_model.reset(rng=self.np_random, config=ep_wind)

        # Target position
        if "target" in options:
            self.target = np.asarray(options["target"], dtype=np.float64).copy()
        else:
            self.target = np.array([
                self.np_random.uniform(-2.0, 2.0),
                self.np_random.uniform(0.0, 2.0),
            ], dtype=np.float64)

        # Initial state
        if "initial_state" in options:
            self.state = np.asarray(options["initial_state"], dtype=np.float64).copy()
        else:
            self.state = np.array([
                self.np_random.uniform(-2.0, 2.0),  # x
                self.np_random.uniform(0.0, 2.0),   # y
                self.np_random.uniform(-0.1, 0.1),  # theta
                self.np_random.uniform(-0.2, 0.2),  # phi
                self.np_random.uniform(-0.3, 0.3),  # vx
                self.np_random.uniform(-0.3, 0.3),  # vy
                0.0,                                # vtheta
                self.np_random.uniform(-0.3, 0.3),  # vphi
            ], dtype=np.float64)

        self.step_count = 0
        self.sim_time = 0.0
        T_hov = self.dynamics.p.hover_thrust
        self.last_motor_thrusts = (0.5 * T_hov, 0.5 * T_hov)
        self.last_tension = self.dynamics.cable_tension(self.state, T_hov, 0.0, self.current_wind)

        self._trail_drone.clear()
        self._trail_payload.clear()
        self._record_trail()

        return self._get_obs(), self._get_info(T_hov, 0.0)

    def _compute_reward(
        self,
        state: np.ndarray,
        T_actual: float,
        tau_actual: float,
        terminated: bool,
    ) -> float:
        """
        Smooth shaping reward balancing tracking accuracy, swing suppression,
        and energy efficiency (will be refined in Week 3 ablations).
        """
        x, y, theta, phi, vx, vy, vtheta, vphi = state
        pos_err_sq = (x - self.target[0]) ** 2 + (y - self.target[1]) ** 2
        vel_sq = vx ** 2 + vy ** 2

        # Penalize deviation from nominal hover thrust & torque effort
        T_ref = self.dynamics.p.hover_thrust
        u_cost = ((T_actual - T_ref) / T_ref) ** 2 + 0.5 * (tau_actual / self.dynamics.p.max_torque) ** 2

        cost = (
            1.5 * pos_err_sq
            + 0.15 * vel_sq
            + 0.4 * (theta ** 2)
            + 0.05 * (vtheta ** 2)
            + 3.0 * (phi ** 2)
            + 0.3 * (vphi ** 2)
            + 0.1 * u_cost
        )

        # Positive survival bonus minus smooth bounded cost
        reward = 1.0 - 0.1 * cost
        if terminated:
            reward -= 50.0
        return float(reward)

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        T_cmd, tau_cmd = self.action_to_forces(action)

        T_actual, tau_actual, f_L, f_R = 0.0, 0.0, 0.0, 0.0
        for _ in range(self.physics_substeps):
            self.current_wind = self.wind_model.step(self.dt_phys, rng=self.np_random)
            self.state, T_actual, tau_actual, f_L, f_R = self.dynamics.step_rk4(
                self.state, T_cmd, tau_cmd, self.current_wind, self.dt_phys
            )
            self.sim_time += self.dt_phys

        self.step_count += 1
        self.last_motor_thrusts = (f_L, f_R)
        self.last_tension = self.dynamics.cable_tension(
            self.state, T_actual, tau_actual, self.current_wind
        )
        self._record_trail()

        x, y, theta, _, _, _, _, _ = self.state
        out_of_bounds = (
            x < self.x_min or x > self.x_max or y < self.y_min or y > self.y_max
        )
        flipped = abs(theta) > self.max_tilt_rad
        terminated = bool(out_of_bounds or flipped)
        truncated = bool(self.step_count >= self.max_steps)

        reward = self._compute_reward(self.state, T_actual, tau_actual, terminated)
        obs = self._get_obs()
        info = self._get_info(T_actual, tau_actual)

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # 2D Visualization & GIF Export
    # ------------------------------------------------------------------
    def _record_trail(self) -> None:
        pos_p, _ = self.dynamics.payload_kinematics(self.state)
        self._trail_drone.append((float(self.state[0]), float(self.state[1])))
        self._trail_payload.append((float(pos_p[0]), float(pos_p[1])))

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode is None:
            return None

        import matplotlib
        if self.render_mode == "rgb_array":
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        if self._fig is None or self._ax is None:
            self._fig, self._ax = plt.subplots(figsize=(8, 6), dpi=100)

        ax = self._ax
        ax.clear()
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        x, y, theta, phi, _, _, _, _ = self.state
        pos_p, _ = self.dynamics.payload_kinematics(self.state)
        d = self.dynamics.p.arm_length
        f_L, f_R = self.last_motor_thrusts

        # 1. Target crosshair
        ax.scatter(
            self.target[0], self.target[1],
            s=140, facecolors="none", edgecolors="#16a34a", linewidths=2.0,
            zorder=3, label="Target",
        )
        ax.plot(self.target[0], self.target[1], "+", color="#16a34a", markersize=10, zorder=3)

        # 2. Trajectory trails
        if len(self._trail_drone) > 1:
            td = np.array(self._trail_drone)
            tp = np.array(self._trail_payload)
            ax.plot(td[:, 0], td[:, 1], color="#2563eb", alpha=0.4, linewidth=1.4)
            ax.plot(tp[:, 0], tp[:, 1], color="#ea580c", alpha=0.45, linewidth=1.2, linestyle=":")

        # 3. Cable (red if slack, dark slate if taut)
        cable_color = "#dc2626" if self.last_tension <= 0.0 else "#334155"
        ax.plot([x, pos_p[0]], [y, pos_p[1]], color=cable_color, linewidth=2.0, zorder=4)

        # 4. Payload mass
        ax.scatter(
            pos_p[0], pos_p[1], s=130, color="#ea580c", edgecolors="#7c2d12",
            linewidths=1.5, zorder=5,
        )

        # 5. Drone chassis and rotors
        bx, by = np.cos(theta), np.sin(theta)
        nx, ny = -np.sin(theta), np.cos(theta)  # Thrust direction
        p_left = np.array([x - d * bx, y - d * by])
        p_right = np.array([x + d * bx, y + d * by])

        ax.plot([p_left[0], p_right[0]], [p_left[1], p_right[1]], color="#0f172a", linewidth=4.0, zorder=6)
        ax.scatter([x], [y], s=40, color="#2563eb", zorder=7)

        # Thrust plumes proportional to rotor force
        scale = 0.045
        for p_rotor, f_val in [(p_left, f_L), (p_right, f_R)]:
            plume_end = p_rotor - (f_val * scale) * np.array([nx, ny])
            ax.plot(
                [p_rotor[0], plume_end[0]],
                [p_rotor[1], plume_end[1]],
                color="#38bdf8",
                linewidth=2.5,
                alpha=0.85,
                zorder=5,
            )

        # 6. Wind vector field indicator (top-left corner)
        wx, wy = self.current_wind
        w_origin = (self.x_min + 1.1, self.y_max - 0.8)
        w_speed = np.hypot(wx, wy)
        if w_speed > 0.05:
            ax.arrow(
                w_origin[0], w_origin[1],
                0.15 * wx, 0.15 * wy,
                head_width=0.14, head_length=0.18,
                fc="#0284c7", ec="#0284c7", alpha=0.85, zorder=7,
            )

        # Telemetry HUD
        hud = (
            f"t = {self.sim_time:4.2f} s  |  "
            f"wind = ({wx:+5.2f}, {wy:+5.2f}) m/s\n"
            f"pitch = {np.rad2deg(theta):+5.1f}°  |  "
            f"swing = {np.rad2deg(phi):+5.1f}°  |  "
            f"T_cable = {self.last_tension:4.1f} N"
        )
        ax.set_title(hud, fontsize=10, family="monospace")

        self._fig.canvas.draw()

        if self.render_mode == "human":
            plt.pause(0.001)
            return None

        # rgb_array extraction (Matplotlib >= 3.8 compatible)
        rgba = np.asarray(self._fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()

    def close(self) -> None:
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None
            self._ax = None
