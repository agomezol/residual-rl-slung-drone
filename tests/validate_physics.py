# Pega aquí todo el contenido completo de tests/validate_physics.py
"""
Week 1 Physical Validation Suite & Visual Smoke Test.
Run from project root:
    python -m tests.validate_physics
"""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env
from PIL import Image

from src.env import SlungLoadDroneEnv
from src.physics import (
    GustEvent,
    PhysicsParams,
    SlungLoadDynamics,
    WindConfig,
    WindModel,
)


def test_analytical_vs_matrix_solver() -> None:
    """Verify closed-form Schur complement accelerations match M(q)^-1 R."""
    rng = np.random.default_rng(42)
    dyn = SlungLoadDynamics(PhysicsParams())
    max_err = 0.0

    for _ in range(100):
        state = rng.uniform(-3.0, 3.0, size=8)
        T = float(rng.uniform(0.0, 35.0))
        tau = float(rng.uniform(-4.0, 4.0))
        wind = rng.uniform(-10.0, 10.0, size=2)

        acc_analytic = dyn.accelerations(state, T, tau, wind)
        M_mat, rhs = dyn.mass_matrix_and_rhs(state, T, tau, wind)
        acc_matrix = np.linalg.solve(M_mat, rhs)

        err = float(np.max(np.abs(acc_analytic - acc_matrix)))
        max_err = max(max_err, err)

    assert max_err < 1e-12, f"Matrix mismatch: {max_err}"
    print(f"[PASS] Analytical vs. Matrix solver | max error = {max_err:.3e}")


def test_energy_conservation_free_fall() -> None:
    """Verify total mechanical energy E = K + V is conserved with zero drag/thrust."""
    params = PhysicsParams(k_d=0.0, k_p=0.0, c_theta=0.0, c_phi=0.0)
    dyn = SlungLoadDynamics(params)

    # Non-trivial initial velocities & angles
    state = np.array([0.0, 50.0, 0.4, 0.9, 1.5, -0.5, 0.8, -1.2], dtype=np.float64)
    wind = np.zeros(2, dtype=np.float64)
    dt = 0.005
    steps = 2000  # 10 seconds

    _, _, E0 = dyn.mechanical_energy(state)
    max_rel_err = 0.0
    max_tension_err = 0.0

    for _ in range(steps):
        # Verify Equivalence Principle: in pure free fall with vphi=0 tension=0,
        # with vphi!=0 tension = m_p * L * vphi^2 (pure centripetal!)
        mu = (params.m_d * params.m_p) / params.total_mass
        expected_tc = mu * params.L * (state[7] ** 2)

        actual_tc = dyn.cable_tension(state, 0.0, 0.0, wind)
        max_tension_err = max(max_tension_err, abs(actual_tc - expected_tc))

        state, _, _, _, _ = dyn.step_rk4(state, 0.0, 0.0, wind, dt, enforce_limits=False)
        _, _, E = dyn.mechanical_energy(state)
        max_rel_err = max(max_rel_err, abs(E - E0) / max(abs(E0), 1.0))

    assert max_rel_err < 1e-7, f"Energy drift too high: {max_rel_err}"
    assert max_tension_err < 1e-10, f"Free-fall centripetal tension mismatch: {max_tension_err}"
    print(
        f"[PASS] Free-fall energy conservation (10 s) | max rel drift = {max_rel_err:.3e} | "
        f"centripetal tension err = {max_tension_err:.3e}"
    )


def test_coupled_pendulum_period_and_effective_energy() -> None:
    """
    With constant vertical thrust T = (m_d + m_p) * g, theta = 0, and zero drag,
    small-angle swing must match the exact coupled two-body period:
        T_exact = 2 * pi * sqrt(m_d * L / ((m_d + m_p) * g))
    and effective energy E_eff = K + V - T * y must be strictly conserved.
    """
    params = PhysicsParams(k_d=0.0, k_p=0.0, c_theta=0.0, c_phi=0.0)
    dyn = SlungLoadDynamics(params)
    T_const = params.hover_thrust
    wind = np.zeros(2, dtype=np.float64)

    phi0 = 0.04  # Small angle [rad]
    state = np.array([0.0, 0.0, 0.0, phi0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    dt = 0.002
    steps = 5000  # 10 seconds

    _, _, E0 = dyn.mechanical_energy(state)
    E_eff_0 = E0 - T_const * state[1]
    max_energy_drift = 0.0

    # Track positive-going zero crossings of phi to measure period accurately
    crossings = []
    prev_phi = state[3]
    for i in range(1, steps + 1):
        state, _, _, _, _ = dyn.step_rk4(state, T_const, 0.0, wind, dt, enforce_limits=False)
        _, _, E = dyn.mechanical_energy(state)
        E_eff = E - T_const * state[1]
        max_energy_drift = max(max_energy_drift, abs(E_eff - E_eff_0))

        curr_phi = state[3]
        if prev_phi < 0.0 and curr_phi >= 0.0:
            # Linear interpolation for sub-step crossing accuracy
            frac = -prev_phi / (curr_phi - prev_phi)
            crossings.append((i - 1 + frac) * dt)
        prev_phi = curr_phi

    measured_period = float(np.mean(np.diff(crossings)))
    exact_period = float(2.0 * np.pi * np.sqrt(params.m_d * params.L / (params.total_mass * params.g)))
    rel_period_err = abs(measured_period - exact_period) / exact_period

    assert max_energy_drift < 1e-7, f"Effective energy drift: {max_energy_drift}"
    assert rel_period_err < 2e-3, f"Period mismatch: {measured_period} vs {exact_period}"
    print(
        f"[PASS] Coupled 2-body pendulum | measured T = {measured_period:.5f} s, "
        f"exact T = {exact_period:.5f} s (err = {100*rel_period_err:.3f}%) | "
        f"E_eff drift = {max_energy_drift:.3e}"
    )


def test_hover_equilibrium() -> None:
    """At equilibrium (T = M*g, tau = 0, zero wind), state must remain stationary."""
    params = PhysicsParams()
    dyn = SlungLoadDynamics(params)
    state = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    wind = np.zeros(2, dtype=np.float64)

    for _ in range(500):
        state, T_act, tau_act, _, _ = dyn.step_rk4(state, params.hover_thrust, 0.0, wind, 0.005)

    tension = dyn.cable_tension(state, T_act, tau_act, wind)
    pos_err = float(np.max(np.abs(state - np.array([1.0, 2.0, 0, 0, 0, 0, 0, 0]))))
    tension_err = abs(tension - params.m_p * params.g)

    assert pos_err < 1e-12, f"Hover drifted: {pos_err}"
    assert tension_err < 1e-12, f"Hover cable tension error: {tension_err}"
    print(f"[PASS] Hover equilibrium | drift = {pos_err:.3e} | tension = {tension:.4f} N")


def test_wind_model_statistics() -> None:
    """Check OU stationary mean/std and 1-cosine gust peak accuracy."""
    cfg = WindConfig(enabled=True, mean_x=3.0, mean_y=-1.0, std_x=2.0, std_y=0.5, tau=0.5)
    model = WindModel(cfg)
    rng = np.random.default_rng(123)
    model.reset(rng=rng)

    samples = np.array([model.step(0.02, rng=rng) for _ in range(40000)])
    mean_est = samples.mean(axis=0)
    std_est = samples.std(axis=0)

    assert abs(mean_est[0] - 3.0) < 0.15 and abs(std_est[0] - 2.0) < 0.15
    assert abs(mean_est[1] - (-1.0)) < 0.08 and abs(std_est[1] - 0.5) < 0.08

    # Exact 1-cosine peak check
    gust = GustEvent(t_start=2.0, duration=2.0, amp_x=10.0, amp_y=-2.0)
    assert gust.evaluate(1.9) == (0.0, 0.0)
    assert np.allclose(gust.evaluate(3.0), (10.0, -2.0))
    assert gust.evaluate(4.1) == (0.0, 0.0)
    print(
        f"[PASS] OU Wind & 1-cosine gust | mean=({mean_est[0]:.2f}, {mean_est[1]:.2f}), "
        f"std=({std_est[0]:.2f}, {std_est[1]:.2f})"
    )


def test_gymnasium_compliance() -> None:
    """Run official Gymnasium check_env on SlungLoadDroneEnv."""
    env = SlungLoadDroneEnv(domain_randomization=True)
    check_env(env, skip_render_check=True)
    env.close()
    print("[PASS] Gymnasium official check_env compliance")


def generate_smoke_test_gif(output_path: str = "week1_smoke_test.gif") -> None:
    """
    Generate a 2D animation of the drone holding naive constant hover thrust
    while hit by a horizontal 1-cosine gust, visually demonstrating the
    uncompensated drift and payload oscillation.
    """
    wind_cfg = WindConfig(
        enabled=True,
        mean_x=0.5,
        mean_y=0.0,
        std_x=0.6,
        std_y=0.2,
        tau=1.5,
        gusts=[GustEvent(t_start=0.8, duration=1.6, amp_x=9.0, amp_y=0.0)],
    )
    env = SlungLoadDroneEnv(
        wind_config=wind_cfg,
        max_steps=200,
        render_mode="rgb_array",
    )

    obs, info = env.reset(
        seed=7,
        options={
            "initial_state": np.array([-2.5, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "target": np.array([-2.5, 1.2]),
        },
    )

    hover_action = env.forces_to_action(env.dynamics.p.hover_thrust, 0.0)
    frames = []

    for step_idx in range(180):
        obs, reward, terminated, truncated, info = env.step(hover_action)
        if step_idx % 2 == 0:  # 25 FPS GIF
            frame = env.render()
            if frame is not None:
                frames.append(Image.fromarray(frame))
        if terminated or truncated:
            break

    env.close()
    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=40,
            loop=0,
        )
        print(f"[PASS] Saved visual smoke test animation -> {output_path} ({len(frames)} frames)")


if __name__ == "__main__":
    print("=== Running Week 1 Physics & Environment Verification ===\n")
    test_analytical_vs_matrix_solver()
    test_energy_conservation_free_fall()
    test_coupled_pendulum_period_and_effective_energy()
    test_hover_equilibrium()
    test_wind_model_statistics()
    test_gymnasium_compliance()
    generate_smoke_test_gif()
    print("\nAll Week 1 checks passed cleanly.")
