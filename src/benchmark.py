"""
Standardized Stress-Test Suite and Quantitative Benchmark Runner.
Used in Week 2 (LQR collapse analysis) and reused in Weeks 3-4 for
apples-to-apples comparison: LQR vs. Pure SAC vs. Residual SAC.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.env import SlungLoadDroneEnv
from src.physics import GustEvent, PhysicsParams, WindConfig

PolicyFn = Callable[[np.ndarray, Dict], np.ndarray]


@dataclass
class ScenarioSpec:
    """Reproducible benchmark scenario definition."""
    name: str
    description: str
    make_options: Callable[[np.random.Generator, PhysicsParams], Dict]
    max_steps: int = 500


@dataclass
class EpisodeMetrics:
    survived: bool
    settled_success: bool
    pos_rmse: float
    final_pos_err: float
    max_swing_deg: float
    mean_swing_deg: float
    max_pitch_deg: float
    control_energy: float       # Integral of (f_L^2 + f_R^2) dt  [N^2 * s]
    slack_steps: int
    steps_completed: int
    total_reward: float


def build_stress_scenarios(base_params: Optional[PhysicsParams] = None) -> List[ScenarioSpec]:
    """Return the 5 canonical benchmark scenarios from nominal to severe collapse."""
    _ = base_params  # base_params passed at evaluation time

    def nominal_transfer(rng: np.random.Generator, bp: PhysicsParams) -> Dict:
        return {
            "params": replace(bp),
            "wind_config": WindConfig(enabled=True, mean_x=0.0, mean_y=0.0, std_x=0.5, std_y=0.15, tau=1.5),
            "initial_state": np.array([
                rng.uniform(-2.0, -1.2), rng.uniform(0.0, 0.8),
                rng.uniform(-0.05, 0.05), rng.uniform(-0.15, 0.15),
                0.0, 0.0, 0.0, 0.0,
            ]),
            "target": np.array([rng.uniform(0.5, 1.5), rng.uniform(1.0, 1.8)]),
        }

    def crosswind_and_gust(rng: np.random.Generator, bp: PhysicsParams) -> Dict:
        sign = float(rng.choice([-1.0, 1.0]))
        return {
            "params": replace(bp),
            "wind_config": WindConfig(
                enabled=True,
                mean_x=sign * 3.5,
                mean_y=0.0,
                std_x=2.0,
                std_y=0.5,
                tau=1.2,
                gusts=[GustEvent(t_start=rng.uniform(1.5, 3.0), duration=1.6, amp_x=sign * 8.0, amp_y=-1.0)],
            ),
            "initial_state": np.array([-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "target": np.array([1.0, 1.2]),
        }

    def severe_gust_turbulence(rng: np.random.Generator, bp: PhysicsParams) -> Dict:
        sign = float(rng.choice([-1.0, 1.0]))
        return {
            "params": replace(bp),
            "wind_config": WindConfig(
                enabled=True,
                mean_x=sign * 4.0,
                mean_y=0.0,
                std_x=3.0,
                std_y=0.8,
                tau=1.0,
                gusts=[
                    GustEvent(t_start=1.8, duration=1.5, amp_x=sign * 15.0, amp_y=-1.5),
                    GustEvent(t_start=5.2, duration=1.4, amp_x=-sign * 13.0, amp_y=1.0),
                ],
            ),
            "initial_state": np.array([0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "target": np.array([0.0, 1.2]),
        }

    def mass_mismatch_and_wind(rng: np.random.Generator, bp: PhysicsParams) -> Dict:
        # Payload is 1.9x-2.3x heavier & cable 1.3x longer than controller's nominal model
        sign = float(rng.choice([-1.0, 1.0]))
        heavy_params = replace(
            bp,
            m_p=float(bp.m_p * rng.uniform(1.9, 2.3)),
            L=float(bp.L * rng.uniform(1.2, 1.4)),
            k_p=float(bp.k_p * 1.4),
        )
        return {
            "params": heavy_params,
            "wind_config": WindConfig(
                enabled=True,
                mean_x=sign * 4.0,
                mean_y=-0.5,
                std_x=2.2,
                std_y=0.6,
                tau=1.2,
                gusts=[GustEvent(t_start=2.0, duration=1.8, amp_x=sign * 11.0, amp_y=-1.5)],
            ),
            "initial_state": np.array([-1.0, 1.5, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0]),
            "target": np.array([1.0, 1.5]),
        }

    def extreme_nonlinear_swing(rng: np.random.Generator, bp: PhysicsParams) -> Dict:
        # Initial swing 65-80 deg + angular velocity + turbulent gust
        sign = float(rng.choice([-1.0, 1.0]))
        phi0 = sign * np.deg2rad(rng.uniform(65.0, 80.0))
        return {
            "params": replace(bp),
            "wind_config": WindConfig(
                enabled=True,
                mean_x=sign * 3.0,
                mean_y=0.0,
                std_x=2.5,
                std_y=0.6,
                tau=1.0,
                gusts=[GustEvent(t_start=1.0, duration=1.5, amp_x=sign * 12.0, amp_y=0.0)],
            ),
            "initial_state": np.array([0.0, 1.5, 0.0, phi0, 0.0, 0.0, 0.0, sign * 1.8]),
            "target": np.array([0.0, 1.5]),
        }

    return [
        ScenarioSpec("1_nominal_transfer", "2m step + light turbulence (std=0.5 m/s)", nominal_transfer),
        ScenarioSpec("2_moderate_gust", "Crosswind 3.5 m/s + 8 m/s gust", crosswind_and_gust),
        ScenarioSpec("3_severe_gust", "Double opposing gusts (15 & 13 m/s) + turb", severe_gust_turbulence),
        ScenarioSpec("4_mass_mismatch", "2.1x unknown payload mass + 11 m/s gust", mass_mismatch_and_wind),
        ScenarioSpec("5_large_swing", "70 deg initial swing + 12 m/s gust", extreme_nonlinear_swing),
    ]


def run_episode(
    env: SlungLoadDroneEnv,
    policy_fn: PolicyFn,
    seed: int,
    options: Dict,
) -> EpisodeMetrics:
    """Execute one episode and compute full tracking, safety, and energy metrics."""
    obs, info = env.reset(seed=seed, options=options)

    pos_err_sq_list: List[float] = []
    swing_deg_list: List[float] = []
    pitch_deg_list: List[float] = []
    energy = 0.0
    slack_steps = 0
    total_reward = 0.0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = policy_fn(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)

        s = info["state"]
        tgt = info["target"]
        err_sq = float((s[0] - tgt[0]) ** 2 + (s[1] - tgt[1]) ** 2)
        pos_err_sq_list.append(err_sq)
        swing_deg_list.append(abs(float(np.rad2deg(s[3]))))
        pitch_deg_list.append(abs(float(np.rad2deg(s[2]))))

        f_L, f_R = info["motor_thrusts"]
        energy += (f_L * f_L + f_R * f_R) * env.dt_ctrl
        if info["slack_cable"]:
            slack_steps += 1
        total_reward += float(reward)

    survived = not terminated
    final_pos_err = float(np.sqrt(pos_err_sq_list[-1])) if pos_err_sq_list else np.inf
    # Settled success: survived entire episode & stayed close to target at end
    tail_errs = np.sqrt(pos_err_sq_list[-50:]) if len(pos_err_sq_list) >= 50 else np.sqrt(pos_err_sq_list)
    tail_swings = swing_deg_list[-50:] if len(swing_deg_list) >= 50 else swing_deg_list
    settled_success = bool(survived and np.mean(tail_errs) < 0.35 and np.mean(tail_swings) < 10.0)

    return EpisodeMetrics(
        survived=survived,
        settled_success=settled_success,
        pos_rmse=float(np.sqrt(np.mean(pos_err_sq_list))),
        final_pos_err=final_pos_err,
        max_swing_deg=float(np.max(swing_deg_list)),
        mean_swing_deg=float(np.mean(swing_deg_list)),
        max_pitch_deg=float(np.max(pitch_deg_list)),
        control_energy=float(energy),
        slack_steps=int(slack_steps),
        steps_completed=len(pos_err_sq_list),
        total_reward=float(total_reward),
    )


def summarize_metrics(episodes: List[EpisodeMetrics]) -> Dict[str, float]:
    """Aggregate episode metrics into summary statistics."""
    return {
        "survival_rate": 100.0 * float(np.mean([e.survived for e in episodes])),
        "success_rate": 100.0 * float(np.mean([e.settled_success for e in episodes])),
        "pos_rmse": float(np.mean([e.pos_rmse for e in episodes])),
        "max_swing_deg": float(np.mean([e.max_swing_deg for e in episodes])),
        "max_pitch_deg": float(np.mean([e.max_pitch_deg for e in episodes])),
        "energy": float(np.mean([e.control_energy for e in episodes])),
        "slack_rate": 100.0 * float(np.mean([e.slack_steps > 0 for e in episodes])),
        "mean_reward": float(np.mean([e.total_reward for e in episodes])),
    }


def evaluate_suite(
    policy_fn: PolicyFn,
    base_params: Optional[PhysicsParams] = None,
    n_episodes: int = 20,
    base_seed: int = 1000,
) -> Dict[str, Dict[str, float]]:
    """Run all 5 canonical stress scenarios over `n_episodes` deterministic seeds each."""
    bp = base_params if base_params is not None else PhysicsParams()
    scenarios = build_stress_scenarios(bp)
    results: Dict[str, Dict[str, float]] = {}

    for sc_idx, sc in enumerate(scenarios):
        env = SlungLoadDroneEnv(params=bp, max_steps=sc.max_steps, domain_randomization=False)
        ep_metrics: List[EpisodeMetrics] = []
        for ep in range(n_episodes):
            seed = base_seed + sc_idx * 100 + ep
            rng = np.random.default_rng(seed)
            options = sc.make_options(rng, bp)
            ep_metrics.append(run_episode(env, policy_fn, seed=seed, options=options))
        env.close()
        results[sc.name] = summarize_metrics(ep_metrics)

    return results


def run_gust_collapse_sweep(
    policy_fn: PolicyFn,
    gust_amplitudes: Optional[List[float]] = None,
    base_params: Optional[PhysicsParams] = None,
    n_episodes: int = 15,
    base_seed: int = 5000,
) -> List[Dict[str, float]]:
    """
    Sweep discrete 1-cosine gust amplitude from mild to extreme to pinpoint
    the exact wind threshold where the controller loses stability.
    """
    bp = base_params if base_params is not None else PhysicsParams()
    if gust_amplitudes is None:
        gust_amplitudes = [0.0, 4.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]

    env = SlungLoadDroneEnv(params=bp, max_steps=400, domain_randomization=False)
    sweep_rows: List[Dict[str, float]] = []

    for amp_idx, amp in enumerate(gust_amplitudes):
        eps: List[EpisodeMetrics] = []
        for ep in range(n_episodes):
            seed = base_seed + amp_idx * 100 + ep
            rng = np.random.default_rng(seed)
            wind_cfg = WindConfig(
                enabled=True,
                mean_x=0.25 * amp,
                mean_y=0.0,
                std_x=0.15 * amp,
                std_y=0.04 * amp,
                tau=1.2,
                gusts=[GustEvent(t_start=1.5, duration=1.5, amp_x=amp, amp_y=-0.08 * amp)],
            )
            options = {
                "params": replace(bp),
                "wind_config": wind_cfg,
                "initial_state": np.array([
                    rng.uniform(-0.3, 0.3), 1.2 + rng.uniform(-0.2, 0.2),
                    0.0, rng.uniform(-0.08, 0.08),
                    0.0, 0.0, 0.0, 0.0,
                ]),
                "target": np.array([0.0, 1.2]),
            }
            eps.append(run_episode(env, policy_fn, seed=seed, options=options))

        row = summarize_metrics(eps)
        row["gust_amp"] = float(amp)
        sweep_rows.append(row)

    env.close()
    return sweep_rows


def print_benchmark_table(title: str, results: Dict[str, Dict[str, float]]) -> None:
    """Pretty-print benchmark summary table to stdout."""
    print(f"\n=== {title} ===")
    header = (
        f"{'Scenario':<22} | {'Surv%':>6} | {'Succ%':>6} | {'RMSE[m]':>7} | "
        f"{'MaxPhi°':>7} | {'Energy':>7} | {'Slack%':>6} | {'Reward':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<22} | {m['survival_rate']:6.1f} | {m['success_rate']:6.1f} | "
            f"{m['pos_rmse']:7.3f} | {m['max_swing_deg']:7.1f} | "
            f"{m['energy']:7.1f} | {m['slack_rate']:6.1f} | {m['mean_reward']:8.1f}"
        )
