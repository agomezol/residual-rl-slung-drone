"""
Week 3 Verification, Learning Curve Plotter & Benchmark Comparison.

Usage:
  1) Pre-training sanity checks (2 seconds):
       PYTHONPATH=. python tests/validate_week3.py --verify-only
  2) Post-training learning curves & 3-way benchmark table:
       PYTHONPATH=. python tests/validate_week3.py --plot-and-eval
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC

from src.benchmark import evaluate_suite, print_benchmark_table
from src.controllers import LQRConfig, LQRController
from src.env import SlungLoadDroneEnv
from src.physics import PhysicsParams, WindConfig
from src.wrappers import SB3PolicyAdapter, SlungLoadRLWrapper, make_rl_env


def test_wrappers_check_env() -> None:
    for res in (False, True):
        env = make_rl_env(residual=res, calibrated_dr=True, seed=0)
        check_env(env, skip_render_check=True)
        env.close()
    print("[PASS] Gymnasium check_env passed for both Pure & Residual RL wrappers")


def test_zero_residual_matches_lqr() -> None:
    """Zero residual action [0, 0] must reproduce standalone LQR trajectory exactly."""
    params = PhysicsParams()
    lqr = LQRController(params, LQRConfig(dt=0.02))
    wind_cfg = WindConfig(enabled=True, mean_x=2.0, std_x=1.0, std_y=0.3, tau=1.2)
    init_opt = {
        "params": params,
        "wind_config": wind_cfg,
        "initial_state": np.array([-1.0, 1.0, 0.05, 0.2, 0.0, 0.0, 0.0, 0.0]),
        "target": np.array([0.5, 1.2]),
    }

    # Reference standalone LQR
    env_ref = SlungLoadDroneEnv(params=params, max_steps=100, domain_randomization=False)
    obs_ref, info_ref = env_ref.reset(seed=77, options=init_opt)
    states_ref = [info_ref["state"].copy()]
    for _ in range(80):
        a = lqr(obs_ref, info_ref)
        obs_ref, _, term, trunc, info_ref = env_ref.step(a)
        states_ref.append(info_ref["state"].copy())
        if term or trunc:
            break
    env_ref.close()

    # Residual wrapper with zero policy action
    base_env = SlungLoadDroneEnv(params=params, max_steps=100, domain_randomization=False)
    env_res = SlungLoadRLWrapper(base_env, residual=True, lqr_controller=lqr, calibrated_dr=False)
    _, info_res = env_res.reset(seed=77, options=init_opt)
    states_res = [info_res["state"].copy()]
    for _ in range(80):
        _, _, term, trunc, info_res = env_res.step(np.zeros(2, dtype=np.float32))
        states_res.append(info_res["state"].copy())
        if term or trunc:
            break
    env_res.close()

    max_diff = float(np.max(np.abs(np.array(states_ref) - np.array(states_res))))
    assert max_diff < 1e-6, f"Zero residual deviated from LQR: {max_diff}"
    print(f"[PASS] Zero-residual trajectory matches LQR exactly | max diff = {max_diff:.2e}")


def test_train_eval_feature_parity() -> None:
    """Ensure SlungLoadRLWrapper and SB3PolicyAdapter build identical 18D features."""
    class DummyModel:
        def __init__(self):
            self.recorded_feats = []

        def predict(self, feat, deterministic=True):
            self.recorded_feats.append(feat.copy())
            return np.array([0.15, -0.10], dtype=np.float32), None

    params = PhysicsParams()
    lqr = LQRController(params, LQRConfig(dt=0.02))
    init_opt = {
        "params": params,
        "wind_config": WindConfig(enabled=True, mean_x=1.5, std_x=1.0),
        "initial_state": np.array([0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0]),
        "target": np.array([0.5, 1.5]),
    }

    # Path A: Training wrapper
    env_a = SlungLoadRLWrapper(
        SlungLoadDroneEnv(params=params, max_steps=50, domain_randomization=False),
        residual=True, lqr_controller=lqr, calibrated_dr=False,
    )
    feat_a, _ = env_a.reset(seed=12, options=init_opt)
    feats_train = [feat_a.copy()]
    for _ in range(30):
        feat_a, _, term, trunc, _ = env_a.step(np.array([0.15, -0.10], dtype=np.float32))
        if term or trunc:
            break
        feats_train.append(feat_a.copy())
    env_a.close()

    # Path B: Benchmark adapter
    dummy = DummyModel()
    adapter = SB3PolicyAdapter(dummy, residual=True, lqr_controller=lqr, dt_ctrl=0.02)
    env_b = SlungLoadDroneEnv(params=params, max_steps=50, domain_randomization=False)
    obs_b, info_b = env_b.reset(seed=12, options=init_opt)
    for _ in range(31):
        action = adapter(obs_b, info_b)
        obs_b, _, term, trunc, info_b = env_b.step(action)
        if term or trunc:
            break
    env_b.close()

    n = min(len(feats_train), len(dummy.recorded_feats))
    max_feat_err = float(np.max(np.abs(np.array(feats_train[:n]) - np.array(dummy.recorded_feats[:n]))))
    assert max_feat_err < 1e-6, f"Train-eval feature mismatch: {max_feat_err}"
    print(f"[PASS] Train vs. Eval 18D feature parity | max diff = {max_feat_err:.2e}")


def plot_learning_curves(lqr_val_summary: Dict[str, float]) -> None:
    """Plot Pure SAC vs. Residual SAC learning curves against the LQR baseline."""
    curves = {}
    for name in ("pure_sac", "residual_sac"):
        path = f"results/week3_history_{name}.json"
        if os.path.exists(path):
            with open(path, "r") as f:
                curves[name] = json.load(f)

    if not curves:
        print("[WARN] No training histories found in results/. Train first.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=135)
    styles = {
        "pure_sac": ("#ea580c", "s--", "Pure SAC"),
        "residual_sac": ("#2563eb", "o-", "Residual SAC (LQR + RL)"),
    }

    metrics = [
        ("success_rate", "Settled Success Rate [%]", "Mean Validation Success (5 Scenarios)"),
        ("survival_rate", "Survival Rate [%]", "Mean Validation Survival (5 Scenarios)"),
        ("raw_reward", "Episode Raw Reward", "Sample Efficiency (Raw Env Reward)"),
    ]

    for ax, (key, ylabel, title) in zip(axes, metrics):
        for name, hist in curves.items():
            steps = [h["timesteps"] / 1000.0 for h in hist]
            vals = [h[key] for h in hist]
            color, fmt, label = styles[name]
            ax.plot(steps, vals, fmt, color=color, linewidth=2.2, markersize=4.5, label=label)

        ax.axhline(
            lqr_val_summary[key],
            color="#0f172a",
            linestyle=":",
            linewidth=2.0,
            label=f"LQR Baseline ({lqr_val_summary[key]:.1f})",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Timesteps [thousands]")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.35)
        ax.legend(loc="best", fontsize=9)

    axes[0].set_ylim(-5, 105)
    axes[1].set_ylim(-5, 105)

    fig.suptitle(
        "Week 3 Sample Efficiency: Residual SAC vs. Pure SAC vs. Discrete LQR",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = "results/week3_learning_curves.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[PASS] Saved learning curves -> {out_path}")


def run_three_way_benchmark() -> None:
    """Evaluate LQR, Pure SAC, and Residual SAC on the canonical 5-scenario test suite."""
    lqr = LQRController(PhysicsParams(), LQRConfig(dt=0.02))

    # Validation baseline for horizontal lines on learning curve plot
    lqr_val = evaluate_suite(lqr, n_episodes=4, base_seed=9000)
    lqr_val_summary = {
        "success_rate": float(np.mean([m["success_rate"] for m in lqr_val.values()])),
        "survival_rate": float(np.mean([m["survival_rate"] for m in lqr_val.values()])),
        "raw_reward": float(np.mean([m["mean_reward"] for m in lqr_val.values()])),
    }
    plot_learning_curves(lqr_val_summary)

    # Full 20-episode test comparison (canonical seed=1000 from Week 2)
    lqr_res = evaluate_suite(lqr, n_episodes=20, base_seed=1000)
    print_benchmark_table("1. Baseline: Discrete LQR (Test Set, 20 ep/scenario)", lqr_res)

    for run_name, is_res, title in [
        ("pure_sac", False, "2. Pure SAC (Test Set, 20 ep/scenario)"),
        ("residual_sac", True, "3. Residual SAC = LQR + RL (Test Set, 20 ep/scenario)"),
    ]:
        ckpt = f"models/{run_name}/best_model.zip"
        if not os.path.exists(ckpt):
            print(f"\n[SKIP] Checkpoint not found: {ckpt}")
            continue
        model = SAC.load(ckpt, device="cpu")
        adapter = SB3PolicyAdapter(
            model=model,
            residual=is_res,
            lqr_controller=lqr if is_res else None,
            dt_ctrl=0.02,
            deterministic=True,
        )
        res = evaluate_suite(adapter, n_episodes=20, base_seed=1000)
        print_benchmark_table(title, res)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--plot-and-eval", action="store_true")
    args = parser.parse_args()

    if args.verify_only or (not args.plot_and_eval):
        print("=== Running Week 3 Pre-Training Sanity Checks ===\n")
        test_wrappers_check_env()
        test_zero_residual_matches_lqr()
        test_train_eval_feature_parity()

    if args.plot_and_eval:
        print("\n=== Generating Week 3 Learning Curves & 3-Way Comparison ===")
        run_three_way_benchmark()
