"""
Week 3 Training Pipeline: Pure SAC vs. Residual SAC (LQR + SAC).

Usage from project root:
    PYTHONPATH=. python src/train.py --mode both --timesteps 200000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.benchmark import evaluate_suite
from src.controllers import LQRConfig, LQRController
from src.physics import PhysicsParams
from src.wrappers import SB3PolicyAdapter, make_rl_env


class StressEvalCallback(BaseCallback):
    """
    Periodically evaluates the agent on all 5 stress scenarios using separate
    validation seeds (base_seed=9000, distinct from final test seed 1000),
    logs metrics to JSON, and saves the best model checkpoint to disk.
    """

    def __init__(
        self,
        run_name: str,
        residual: bool,
        lqr_controller: LQRController,
        residual_scale: Tuple[float, float],
        eval_freq: int = 10000,
        n_eval_episodes: int = 4,
        save_dir: str = "models",
        results_dir: str = "results",
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.run_name = run_name
        self.residual = residual
        self.lqr = lqr_controller
        self.residual_scale = residual_scale
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.model_dir = os.path.join(save_dir, run_name)
        self.history_path = os.path.join(results_dir, f"week3_history_{run_name}.json")

        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        self.history: List[Dict] = []
        self.best_score = -np.inf
        self._last_eval_step = -1
        self._t0 = time.time()

    def _run_evaluation(self, timesteps: int) -> None:
        adapter = SB3PolicyAdapter(
            model=self.model,
            residual=self.residual,
            lqr_controller=self.lqr if self.residual else None,
            residual_scale=self.residual_scale,
            dt_ctrl=0.02,
            deterministic=True,
        )
        # Separate validation seed bank (9000+) so final test suite (1000+) stays untouched
        suite = evaluate_suite(
            adapter,
            base_params=PhysicsParams(),
            n_episodes=self.n_eval_episodes,
            base_seed=9000,
        )

        surv_mean = float(np.mean([m["survival_rate"] for m in suite.values()]))
        succ_mean = float(np.mean([m["success_rate"] for m in suite.values()]))
        rmse_mean = float(np.mean([m["pos_rmse"] for m in suite.values()]))
        swing_mean = float(np.mean([m["max_swing_deg"] for m in suite.values()]))
        raw_rew_mean = float(np.mean([m["mean_reward"] for m in suite.values()]))

        # Composite selection score prioritizing settled success & safety
        score = succ_mean + 0.5 * surv_mean - 8.0 * rmse_mean
        elapsed = time.time() - self._t0

        record = {
            "timesteps": int(timesteps),
            "elapsed_sec": round(elapsed, 1),
            "survival_rate": round(surv_mean, 2),
            "success_rate": round(succ_mean, 2),
            "pos_rmse": round(rmse_mean, 4),
            "max_swing_deg": round(swing_mean, 2),
            "raw_reward": round(raw_rew_mean, 2),
            "score": round(score, 2),
            "per_scenario": suite,
        }
        self.history.append(record)

        with open(self.history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        marker = ""
        if score > self.best_score:
            self.best_score = score
            self.model.save(os.path.join(self.model_dir, "best_model"))
            marker = "  *NEW BEST*"

        if self.verbose:
            print(
                f"[{self.run_name} | step {timesteps:7d} | {elapsed:5.0f}s] "
                f"Surv: {surv_mean:5.1f}% | Succ: {succ_mean:5.1f}% | "
                f"RMSE: {rmse_mean:5.2f}m | MaxPhi: {swing_mean:4.1f}° | "
                f"RawRew: {raw_rew_mean:6.1f}{marker}",
                flush=True,
            )

    def _on_training_start(self) -> None:
        self._t0 = time.time()
        self._run_evaluation(0)
        self._last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_evaluation(self.num_timesteps)
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._last_eval_step:
            self._run_evaluation(self.num_timesteps)
        self.model.save(os.path.join(self.model_dir, "final_model"))


def apply_near_zero_actor_init(model: SAC, log_std_bias: float = -1.8) -> None:
    """
    Initialize Residual SAC actor output layer near zero so step-0 behavior
    matches the stabilizing LQR baseline before gradually expanding authority.
    """
    with torch.no_grad():
        model.actor.mu.weight.mul_(0.01)
        model.actor.mu.bias.zero_()
        model.actor.log_std.weight.mul_(0.01)
        model.actor.log_std.bias.fill_(log_std_bias)


def train_agent(
    mode: str,
    total_timesteps: int = 200_000,
    n_envs: int = 4,
    eval_freq: int = 10_000,
    seed: int = 42,
    residual_scale: Tuple[float, float] = (0.70, 0.55),
) -> str:
    """Train either 'pure_sac' or 'residual_sac' and return path to best model."""
    assert mode in ("pure", "residual"), f"Unknown mode: {mode}"
    is_residual = (mode == "residual")
    run_name = "residual_sac" if is_residual else "pure_sac"

    os.makedirs(f"models/{run_name}", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print(f"\n============================================================")
    print(f" Training {run_name.upper()} | timesteps={total_timesteps:,} | n_envs={n_envs} | seed={seed}")
    print(f" Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"============================================================", flush=True)

    def _make_monitored_env(rank: int):
        def _init():
            env = make_rl_env(
                residual=is_residual,
                calibrated_dr=True,
                seed=seed + rank * 17,
                residual_scale=residual_scale,
            )
            return Monitor(env, filename=f"results/monitor_{run_name}_{rank}")
        return _init

    vec_env = DummyVecEnv([_make_monitored_env(i) for i in range(n_envs)])
    lqr = LQRController(PhysicsParams(), LQRConfig(dt=0.02))

    # Identical network capacity & optimization budget for fair comparison
    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=200_000,
        learning_starts=500,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=2,
        ent_coef="auto_0.2" if is_residual else "auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=seed,
        device="auto",
        verbose=0,
    )

    if is_residual:
        apply_near_zero_actor_init(model, log_std_bias=-1.8)

    callback = StressEvalCallback(
        run_name=run_name,
        residual=is_residual,
        lqr_controller=lqr,
        residual_scale=residual_scale,
        eval_freq=eval_freq,
        n_eval_episodes=4,
    )

    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    vec_env.close()

    best_path = f"models/{run_name}/best_model.zip"
    print(f"[DONE] {run_name} finished. Best checkpoint saved -> {best_path}\n", flush=True)
    return best_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Pure SAC and/or Residual SAC.")
    parser.add_argument("--mode", type=str, default="both", choices=["pure", "residual", "both"])
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode in ("residual", "both"):
        train_agent("residual", args.timesteps, args.n_envs, args.eval_freq, args.seed)
    if args.mode in ("pure", "both"):
        train_agent("pure", args.timesteps, args.n_envs, args.eval_freq, args.seed)
