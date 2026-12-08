"""
Week 3 Gymnasium Wrappers and Policy Adapters for Pure SAC vs. Residual SAC.

Key design choices motivated by Week 2 LQR failure analysis:
  1. 18D Implicit System-ID Observation:
     [scaled_obs (10), prev_applied_action (2), finite_diff_accel (4), leaky_pos_integral (2)]
     Exposes unmodeled drag forces & payload mass mismatch via Newton's 2nd law
     without privileged wind or mass sensors.
  2. Bounded Positive-Survival Reward Shaping:
     Prevents early-crash reward hacking under severe gusts while directly
     incentivizing settled tracking, swing suppression, taut cable, and smooth control.
  3. Residual Control Composition:
     a_total = clip(a_LQR(s_t) + beta * a_residual, -1, 1)
  4. Strict Train-Eval Feature Parity via shared FeatureExtractor.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.controllers import LQRConfig, LQRController
from src.env import SlungLoadDroneEnv
from src.physics import GustEvent, PhysicsParams, WindConfig


# Scaling vector to keep raw 10D observations roughly O(1) for neural nets
# [x_err, y_err, vx, vy, sin(th), cos(th), vth, sin(ph), cos(ph), vph]
OBS_SCALE = np.array(
    [0.25, 0.25, 0.20, 0.20, 1.0, 1.0, 0.20, 1.0, 1.0, 0.20],
    dtype=np.float32,
)


class FeatureExtractor:
    """
    Stateful 18D observation builder shared between training (SlungLoadRLWrapper)
    and deterministic evaluation (SB3PolicyAdapter) to guarantee zero train-eval skew.
    """

    def __init__(self, integral_decay: float = 0.98):
        self.integral_decay = float(integral_decay)
        self.prev_vel = np.zeros(4, dtype=np.float64)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.err_integral = np.zeros(2, dtype=np.float64)

    def reset(self, raw_obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        state = info["state"]
        self.prev_vel = np.asarray(state[4:8], dtype=np.float64).copy()
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.err_integral = np.zeros(2, dtype=np.float64)
        return self._pack(raw_obs, np.zeros(4, dtype=np.float32))

    def update(
        self,
        raw_obs: np.ndarray,
        info: Dict[str, Any],
        applied_action: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        state = info["state"]
        curr_vel = np.asarray(state[4:8], dtype=np.float64)

        # Finite-difference acceleration scaled by 0.1 -> roughly [-4, 4]
        accel = np.clip((curr_vel - self.prev_vel) / max(dt, 1e-6), -40.0, 40.0) * 0.1
        self.prev_vel = curr_vel.copy()

        # Leaky integral of position error (eliminates steady-state wind & mass droop)
        err_xy = np.asarray(raw_obs[:2], dtype=np.float64)
        self.err_integral = np.clip(
            self.integral_decay * self.err_integral + err_xy * dt,
            -3.0,
            3.0,
        )
        self.prev_action = np.asarray(applied_action, dtype=np.float32).copy()
        return self._pack(raw_obs, accel.astype(np.float32))

    def _pack(self, raw_obs: np.ndarray, scaled_accel: np.ndarray) -> np.ndarray:
        scaled_obs = np.asarray(raw_obs, dtype=np.float32) * OBS_SCALE
        scaled_int = (0.5 * self.err_integral).astype(np.float32)
        feat = np.concatenate([scaled_obs, self.prev_action, scaled_accel, scaled_int])
        return np.clip(feat, -10.0, 10.0).astype(np.float32)


class SlungLoadRLWrapper(gym.Wrapper):
    """
    Wraps SlungLoadDroneEnv for Pure SAC (`residual=False`) or Residual SAC (`residual=True`)
    with calibrated stress domain randomization and shaped rewards.
    """

    def __init__(
        self,
        env: SlungLoadDroneEnv,
        residual: bool = True,
        lqr_controller: Optional[LQRController] = None,
        residual_scale: Tuple[float, float] = (0.70, 0.55),
        calibrated_dr: bool = True,
        use_shaped_reward: bool = True,
    ):
        super().__init__(env)
        self.residual = bool(residual)
        self.residual_scale = np.asarray(residual_scale, dtype=np.float32)
        self.calibrated_dr = bool(calibrated_dr)
        self.use_shaped_reward = bool(use_shaped_reward)

        base_params = self.env.unwrapped.base_params
        self.dt_ctrl = float(self.env.unwrapped.dt_ctrl)

        if self.residual:
            self.lqr = (
                lqr_controller
                if lqr_controller is not None
                else LQRController(base_params, LQRConfig(dt=self.dt_ctrl))
            )
        else:
            self.lqr = None

        self.fe = FeatureExtractor()
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(18,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self._dr_rng = np.random.default_rng()
        self._last_state = np.zeros(8, dtype=np.float64)
        self._last_target = np.zeros(2, dtype=np.float64)
        self._prev_total_action = np.zeros(2, dtype=np.float32)

    def _sample_calibrated_stress_options(self, rng: np.random.Generator) -> Dict[str, Any]:
        """
        Domain Randomization specifically covering the Week 2 LQR failure envelope:
          - Unknown payload mass (0.65x to 2.35x nominal) & cable length (0.8x to 1.4x)
          - Steady crosswinds (-5 to +5 m/s) + OU turbulence
          - 1-2 discrete 1-cosine gusts up to 19.5 m/s
          - 25% episodes with extreme initial swing (45-80 deg)
        """
        bp = self.env.unwrapped.base_params

        # 20% nominal/mild episodes to keep precision razor-sharp; 80% stress regime
        is_mild = rng.random() < 0.20

        if is_mild:
            ep_params = replace(
                bp,
                m_p=float(bp.m_p * rng.uniform(0.85, 1.20)),
                L=float(bp.L * rng.uniform(0.90, 1.15)),
            )
            wind_cfg = WindConfig(
                enabled=True,
                mean_x=float(rng.uniform(-1.5, 1.5)),
                mean_y=float(rng.uniform(-0.2, 0.2)),
                std_x=float(rng.uniform(0.3, 1.2)),
                std_y=float(rng.uniform(0.1, 0.4)),
                tau=float(rng.uniform(1.0, 2.0)),
                gusts=[],
            )
        else:
            ep_params = replace(
                bp,
                m_p=float(bp.m_p * rng.uniform(0.65, 2.35)),
                L=float(bp.L * rng.uniform(0.80, 1.40)),
                k_d=float(bp.k_d * rng.uniform(0.85, 1.25)),
                k_p=float(bp.k_p * rng.uniform(0.75, 1.50)),
            )
            n_gusts = int(rng.integers(1, 3))
            gusts = []
            for _ in range(n_gusts):
                sign = float(rng.choice([-1.0, 1.0]))
                gusts.append(
                    GustEvent(
                        t_start=float(rng.uniform(0.8, 6.8)),
                        duration=float(rng.uniform(1.0, 2.0)),
                        amp_x=sign * float(rng.uniform(6.0, 19.5)),
                        amp_y=float(rng.uniform(-2.0, 1.5)),
                    )
                )
            wind_cfg = WindConfig(
                enabled=True,
                mean_x=float(rng.uniform(-5.0, 5.0)),
                mean_y=float(rng.uniform(-0.8, 0.6)),
                std_x=float(rng.uniform(1.0, 3.2)),
                std_y=float(rng.uniform(0.3, 1.0)),
                tau=float(rng.uniform(0.8, 2.0)),
                gusts=gusts,
            )

        target = np.array([
            rng.uniform(-1.5, 1.5),
            rng.uniform(0.6, 2.0),
        ], dtype=np.float64)

        # 25% large initial nonlinear swing episodes
        if (not is_mild) and (rng.random() < 0.25):
            sign = float(rng.choice([-1.0, 1.0]))
            phi0 = sign * np.deg2rad(rng.uniform(45.0, 80.0))
            vphi0 = sign * rng.uniform(0.5, 2.2)
            x0 = target[0] + rng.uniform(-0.8, 0.8)
            y0 = target[1] + rng.uniform(-0.4, 0.4)
        else:
            phi0 = rng.uniform(-0.25, 0.25)
            vphi0 = rng.uniform(-0.4, 0.4)
            x0 = rng.uniform(-2.2, 2.2)
            y0 = rng.uniform(0.3, 2.2)

        initial_state = np.array([
            x0, y0,
            rng.uniform(-0.12, 0.12),
            phi0,
            rng.uniform(-0.4, 0.4),
            rng.uniform(-0.4, 0.4),
            0.0,
            vphi0,
        ], dtype=np.float64)

        return {
            "params": ep_params,
            "wind_config": wind_cfg,
            "initial_state": initial_state,
            "target": target,
        }

    def _compute_shaped_reward(
        self,
        info: Dict[str, Any],
        total_action: np.ndarray,
        prev_total_action: np.ndarray,
        terminated: bool,
    ) -> float:
        s = info["state"]
        tgt = info["target"]
        x, y, theta, phi, vx, vy, vtheta, vphi = s

        pos_err_sq = float((x - tgt[0]) ** 2 + (y - tgt[1]) ** 2)
        pos_err = float(np.sqrt(pos_err_sq))
        vel_sq = float(vx * vx + vy * vy)

        # Bounded positive Gaussian tracking terms in (0, 1]
        r_pos_coarse = float(np.exp(-0.5 * pos_err_sq))
        r_pos_fine = float(np.exp(-4.0 * pos_err_sq))
        r_swing = float(np.exp(-3.5 * (phi * phi) - 0.20 * (vphi * vphi)))
        r_vel = float(np.exp(-0.25 * vel_sq))
        r_tilt = float(np.exp(-1.2 * (theta * theta) - 0.06 * (vtheta * vtheta)))

        # Precision bonus directly aligned with benchmark's settled_success criterion
        r_settled = 0.50 if (pos_err < 0.35 and abs(phi) < np.deg2rad(10.0)) else 0.0

        # Physical energy & control smoothness penalty
        f_L, f_R = info["motor_thrusts"]
        f_max = self.env.unwrapped.base_params.max_rotor_thrust
        u_energy = ((f_L / f_max) ** 2 + (f_R / f_max) ** 2)
        u_smooth = float(np.sum((total_action - prev_total_action) ** 2))
        slack_pen = 0.35 if info["slack_cable"] else 0.0

        reward = (
            0.40                      # survival baseline
            + 1.00 * r_pos_coarse
            + 0.60 * r_pos_fine
            + 1.10 * r_swing
            + 0.25 * r_vel
            + 0.25 * r_tilt
            + r_settled
            - 0.12 * u_energy
            - 0.08 * u_smooth
            - slack_pen
        )
        if terminated:
            reward -= 60.0
        return float(reward)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._dr_rng = np.random.default_rng(seed)

        reset_options = options
        if self.calibrated_dr and reset_options is None:
            reset_options = self._sample_calibrated_stress_options(self._dr_rng)

        raw_obs, info = self.env.reset(seed=seed, options=reset_options)
        self._last_state = info["state"].copy()
        self._last_target = info["target"].copy()
        self._prev_total_action = np.zeros(2, dtype=np.float32)

        feat = self.fe.reset(raw_obs, info)
        return feat, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        policy_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        if self.residual and self.lqr is not None:
            base_action = self.lqr.compute_action(self._last_state, self._last_target)
            total_action = np.clip(
                base_action + self.residual_scale * policy_action, -1.0, 1.0
            ).astype(np.float32)
        else:
            total_action = policy_action

        raw_obs, raw_reward, terminated, truncated, info = self.env.step(total_action)
        self._last_state = info["state"].copy()
        self._last_target = info["target"].copy()

        feat = self.fe.update(raw_obs, info, total_action, self.dt_ctrl)

        if self.use_shaped_reward:
            reward = self._compute_shaped_reward(
                info, total_action, self._prev_total_action, terminated
            )
        else:
            reward = float(raw_reward)

        self._prev_total_action = total_action.copy()
        info["raw_reward"] = float(raw_reward)
        info["total_action"] = total_action.copy()
        return feat, reward, terminated, truncated, info


class SB3PolicyAdapter:
    """
    Wraps a trained Stable-Baselines3 model (Pure SAC or Residual SAC) into the
    exact `policy_fn(obs, info) -> action` interface expected by `src.benchmark`.
    """

    def __init__(
        self,
        model: Any,
        residual: bool = False,
        lqr_controller: Optional[LQRController] = None,
        residual_scale: Tuple[float, float] = (0.70, 0.55),
        dt_ctrl: float = 0.02,
        deterministic: bool = True,
    ):
        self.model = model
        self.residual = bool(residual)
        self.lqr = lqr_controller
        self.residual_scale = np.asarray(residual_scale, dtype=np.float32)
        self.dt_ctrl = float(dt_ctrl)
        self.deterministic = bool(deterministic)

        self.fe = FeatureExtractor()
        self.last_applied_action = np.zeros(2, dtype=np.float32)

    def __call__(self, raw_obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        if info.get("sim_time", 0.0) <= 1e-9:
            feat = self.fe.reset(raw_obs, info)
        else:
            feat = self.fe.update(raw_obs, info, self.last_applied_action, self.dt_ctrl)

        policy_action, _ = self.model.predict(feat, deterministic=self.deterministic)
        policy_action = np.clip(np.asarray(policy_action, dtype=np.float32), -1.0, 1.0)

        if self.residual and self.lqr is not None:
            base_action = self.lqr.compute_action(info["state"], info["target"])
            total_action = np.clip(
                base_action + self.residual_scale * policy_action, -1.0, 1.0
            ).astype(np.float32)
        else:
            total_action = policy_action

        self.last_applied_action = total_action.copy()
        return total_action


def make_rl_env(
    residual: bool = True,
    calibrated_dr: bool = True,
    seed: int = 0,
    residual_scale: Tuple[float, float] = (0.70, 0.55),
) -> SlungLoadRLWrapper:
    """Factory function for vectorized training environments."""
    base_env = SlungLoadDroneEnv(
        params=PhysicsParams(),
        wind_config=WindConfig(enabled=True),
        max_steps=500,
        domain_randomization=False,  # Handled by SlungLoadRLWrapper
    )
    wrapped = SlungLoadRLWrapper(
        base_env,
        residual=residual,
        residual_scale=residual_scale,
        calibrated_dr=calibrated_dr,
        use_shaped_reward=True,
    )
    wrapped.reset(seed=seed)
    return wrapped
