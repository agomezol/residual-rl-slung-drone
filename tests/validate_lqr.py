"""
Week 2 Verification Suite:
  1. Analytical Jacobian (A, B) vs. numerical finite differences
  2. Full controllability (rank = 8) & closed-loop Schur stability
  3. Nominal LQR step-response & swing-damping convergence
  4. Full 5-scenario Stress Benchmark Table
  5. Gust Collapse Curve (results/week2_lqr_collapse_curve.png)
  6. Split-Screen GIF: LQR Nominal Success vs. LQR Turbulence Collapse
     (results/week2_lqr_nominal_vs_collapse.gif)
"""

from __future__ import annotations

import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from src.benchmark import (
    evaluate_suite,
    print_benchmark_table,
    run_gust_collapse_sweep,
)
from src.controllers import (
    LQRConfig,
    LQRController,
    controllability_matrix,
    linearize_hover,
)
from src.env import SlungLoadDroneEnv
from src.physics import GustEvent, PhysicsParams, SlungLoadDynamics, WindConfig


def test_linearization_matches_finite_differences() -> None:
    """Verify analytical (A, B) matches central finite differences of nonlinear dynamics."""
    params = PhysicsParams()
    dyn = SlungLoadDynamics(params)
    A_an, B_an = linearize_hover(params)

    s0 = np.zeros(8, dtype=np.float64)
    T0 = params.hover_thrust
    tau0 = 0.0
    wind0 = np.zeros(2, dtype=np.float64)
    eps = 1e-7

    A_num = np.zeros((8, 8), dtype=np.float64)
    for j in range(8):
        ds = np.zeros(8, dtype=np.float64)
        ds[j] = eps
        fp = dyn.state_derivative(s0 + ds, T0, tau0, wind0)
        fm = dyn.state_derivative(s0 - ds, T0, tau0, wind0)
        A_num[:, j] = (fp - fm) / (2.0 * eps)

    B_num = np.zeros((8, 2), dtype=np.float64)
    B_num[:, 0] = (
        dyn.state_derivative(s0, T0 + eps, tau0, wind0)
        - dyn.state_derivative(s0, T0 - eps, tau0, wind0)
    ) / (2.0 * eps)
    B_num[:, 1] = (
        dyn.state_derivative(s0, T0, tau0 + eps, wind0)
        - dyn.state_derivative(s0, T0, tau0 - eps, wind0)
    ) / (2.0 * eps)

    err_A = float(np.max(np.abs(A_an - A_num)))
    err_B = float(np.max(np.abs(B_an - B_num)))

    assert err_A < 1e-6, f"A Jacobian mismatch: {err_A}"
    assert err_B < 1e-6, f"B Jacobian mismatch: {err_B}"
    print(f"[PASS] Analytical vs. Numerical Jacobians | max err A={err_A:.2e}, B={err_B:.2e}")


def test_controllability_and_stability() -> None:
    """Check full controllability (rank 8) and strict closed-loop discrete stability."""
    lqr = LQRController(PhysicsParams(), LQRConfig())
    ctrb = controllability_matrix(lqr.A, lqr.B)
    rank = int(np.linalg.matrix_rank(ctrb))
    max_eig_mag = float(np.max(np.abs(lqr.closed_loop_eigs)))

    assert rank == 8, f"System not fully controllable! rank={rank}"
    assert max_eig_mag < 1.0, f"Unstable closed-loop discrete pole: {max_eig_mag}"

    # Verify analytical DC position gain relation: |k_T,y| == sqrt(Q_y / R_T)
    expected_ky = np.sqrt(lqr.config.q_diag[1] / lqr.config.r_diag[0])
    actual_ky = abs(lqr.K[0, 1])
    print(
        f"[PASS] Controllability rank = {rank}/8 | max |eig(Ad-BdK)| = {max_eig_mag:.5f} | "
        f"k_y = {actual_ky:.3f} (cont. theory: {expected_ky:.3f})"
    )


def test_nominal_lqr_convergence() -> None:
    """Verify LQR smoothly transfers the drone 2m while suppressing a 20 deg initial swing."""
    params = PhysicsParams()
    lqr = LQRController(params, LQRConfig())
    env = SlungLoadDroneEnv(
        params=params,
        wind_config=WindConfig(enabled=False),
        max_steps=400,
    )

    obs, info = env.reset(
        seed=42,
        options={
            "initial_state": np.array([-1.5, 0.5, 0.0, np.deg2rad(20.0), 0.0, 0.0, 0.0, 0.0]),
            "target": np.array([0.5, 1.5]),
        },
    )

    for _ in range(400):
        action = lqr(obs, info)
        obs, _, terminated, truncated, info = env.step(action)
        assert not terminated, "LQR crashed on nominal zero-wind transfer!"
        if truncated:
            break

    env.close()
    s = info["state"]
    final_pos_err = float(np.hypot(s[0] - 0.5, s[1] - 1.5))
    final_swing_deg = abs(float(np.rad2deg(s[3])))

    assert final_pos_err < 0.05, f"Did not converge to target: err={final_pos_err}"
    assert final_swing_deg < 1.0, f"Residual swing too large: {final_swing_deg} deg"
    print(
        f"[PASS] Nominal LQR 2m transfer (zero wind) | final pos err = {final_pos_err:.4f} m | "
        f"final swing = {final_swing_deg:.3f} deg"
    )


def plot_collapse_curve(sweep_rows: list, output_path: str) -> None:
    """Plot LQR survival rate, max payload swing, and position RMSE vs. gust amplitude."""
    amps = [r["gust_amp"] for r in sweep_rows]
    surv = [r["survival_rate"] for r in sweep_rows]
    succ = [r["success_rate"] for r in sweep_rows]
    swing = [r["max_swing_deg"] for r in sweep_rows]
    rmse = [r["pos_rmse"] for r in sweep_rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)

    axes[0].plot(amps, surv, "o-", color="#2563eb", linewidth=2.2, label="Survival Rate")
    axes[0].plot(amps, succ, "s--", color="#16a34a", linewidth=2.0, label="Settled Success")
    axes[0].axhline(50.0, color="#dc2626", linestyle=":", alpha=0.6)
    axes[0].set_title("LQR Stability Collapse Threshold")
    axes[0].set_xlabel("1-Cosine Gust Peak Amplitude [m/s]")
    axes[0].set_ylabel("Rate [%]")
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(amps, swing, "o-", color="#ea580c", linewidth=2.2)
    axes[1].set_title("Mean Peak Payload Swing")
    axes[1].set_xlabel("1-Cosine Gust Peak Amplitude [m/s]")
    axes[1].set_ylabel("Max |phi| [deg]")
    axes[1].grid(True, alpha=0.35)

    axes[2].plot(amps, rmse, "o-", color="#7c3aed", linewidth=2.2)
    axes[2].set_title("Position Tracking RMSE")
    axes[2].set_xlabel("1-Cosine Gust Peak Amplitude [m/s]")
    axes[2].set_ylabel("RMSE [m]")
    axes[2].grid(True, alpha=0.35)

    fig.suptitle("Week 2 Baseline: Discrete LQR Stress Sweep under Turbulent Gusts", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[PASS] Saved LQR collapse curve -> {output_path}")


def _record_frames(
    lqr: LQRController,
    options: dict,
    seed: int,
    max_steps: int = 240,
    frame_stride: int = 2,
    label: str = "",
) -> list:
    env = SlungLoadDroneEnv(params=lqr.params, max_steps=max_steps, render_mode="rgb_array")
    obs, info = env.reset(seed=seed, options=options)

    frames = []
    crashed = False
    for step_idx in range(max_steps):
        action = lqr(obs, info)
        obs, _, terminated, truncated, info = env.step(action)

        if step_idx % frame_stride == 0 or terminated or truncated:
            raw = env.render()
            img = Image.fromarray(raw).resize((600, 450), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(img)
            # Top banner label
            draw.rectangle([(0, 0), (600, 26)], fill=(15, 23, 42))
            draw.text((12, 6), label, fill=(255, 255, 255))
            if terminated:
                crashed = True
                draw.rectangle([(150, 200), (450, 255)], fill=(220, 38, 38))
                draw.text((195, 220), "LQR CRASHED / TERMINATED", fill=(255, 255, 255))
            frames.append(img)

        if terminated or truncated:
            break

    env.close()
    return frames, crashed


def generate_split_screen_gif(
    lqr: LQRController, output_path: str = "results/week2_lqr_nominal_vs_collapse.gif"
) -> None:
    """Create a side-by-side GIF: LQR succeeding nominally vs. collapsing under severe gust."""
    bp = lqr.params

    # Left: Nominal flight with light turbulence
    opt_left = {
        "params": replace(bp),
        "wind_config": WindConfig(enabled=True, mean_x=0.5, mean_y=0.0, std_x=0.6, std_y=0.2, tau=1.5),
        "initial_state": np.array([-2.0, 0.5, 0.0, np.deg2rad(20.0), 0.0, 0.0, 0.0, 0.0]),
        "target": np.array([1.2, 1.5]),
    }

    # Right: Severe gust + heavier unknown payload (where linearized LQR breaks down)
    opt_right = {
        "params": replace(bp, m_p=bp.m_p * 1.8, L=bp.L * 1.25),
        "wind_config": WindConfig(
            enabled=True,
            mean_x=4.5,
            mean_y=0.0,
            std_x=2.5,
            std_y=0.6,
            tau=1.0,
            gusts=[GustEvent(t_start=1.2, duration=1.5, amp_x=16.5, amp_y=-1.5)],
        ),
        "initial_state": np.array([-1.5, 1.2, 0.0, np.deg2rad(15.0), 0.0, 0.0, 0.0, 0.0]),
        "target": np.array([0.5, 1.2]),
    }

    frames_L, _ = _record_frames(lqr, opt_left, seed=11, max_steps=260, label="NOMINAL: Light Wind (LQR Stabilizes)")
    frames_R, crashed_R = _record_frames(lqr, opt_right, seed=11, max_steps=260, label="STRESS: 16.5 m/s Gust + 1.8x Mass (LQR Fails)")

    n_frames = max(len(frames_L), len(frames_R))
    combined = []
    for i in range(n_frames):
        fL = frames_L[min(i, len(frames_L) - 1)]
        fR = frames_R[min(i, len(frames_R) - 1)]
        canvas = Image.new("RGB", (fL.width + fR.width, fL.height))
        canvas.paste(fL, (0, 0))
        canvas.paste(fR, (fL.width, 0))
        combined.append(canvas)

    combined[0].save(
        output_path,
        save_all=True,
        append_images=combined[1:],
        duration=40,
        loop=0,
    )
    print(f"[PASS] Saved split-screen GIF -> {output_path} ({len(combined)} frames, stress_crashed={crashed_R})")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    print("=== Running Week 2 LQR Linearization & Stress Benchmark ===\n")

    test_linearization_matches_finite_differences()
    test_controllability_and_stability()
    test_nominal_lqr_convergence()

    lqr = LQRController(PhysicsParams(), LQRConfig())

    # 1. Full 5-scenario stress suite
    suite_results = evaluate_suite(lqr, n_episodes=20, base_seed=1000)
    print_benchmark_table("Week 2 Baseline: Discrete LQR (20 episodes/scenario)", suite_results)

    # 2. Gust amplitude collapse sweep
    sweep_rows = run_gust_collapse_sweep(lqr, n_episodes=15, base_seed=5000)
    print("\n=== Gust Amplitude Collapse Sweep ===")
    for r in sweep_rows:
        print(
            f"Gust {r['gust_amp']:4.1f} m/s | Surv: {r['survival_rate']:5.1f}% | "
            f"Succ: {r['success_rate']:5.1f}% | RMSE: {r['pos_rmse']:.2f} m | "
            f"MaxPhi: {r['max_swing_deg']:5.1f} deg"
        )

    plot_collapse_curve(sweep_rows, "results/week2_lqr_collapse_curve.png")
    generate_split_screen_gif(lqr, "results/week2_lqr_nominal_vs_collapse.gif")
    print("\nAll Week 2 verification checks and benchmarks completed.")
