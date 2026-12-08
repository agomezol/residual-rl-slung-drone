# Residual Reinforcement Learning (LQR + SAC) for Agile Slung-Load Drone Transport in Turbulent Wind

![LQR vs Residual SAC under Extreme Gust](assets/hero_lqr_vs_residual.gif)

*Left: Analytical Discrete LQR loses stability under an extreme 1-cosine wind gust. Right: Our Residual SAC controller (`LQR + RL`) suppresses nonlinear pendulum swing and maintains safe flight under the exact same wind realization.*

---

## Overview

Transporting a cable-suspended payload with a quadrotor is a **nonlinear, underactuated control problem**: thrust and pitch torque must simultaneously regulate the drone's position while actively damping the free-swinging pendulum load.

* **Classical Optimal Control (Discrete LQR)** is mathematically efficient near hover equilibrium, but degrades sharply under strong aerodynamic drag, large swing angles ($\phi > 45^\circ$), actuator saturation, and unmodeled payload mass changes.
* **Pure Reinforcement Learning (SAC)** learns flexible nonlinear behaviors from scratch, but requires extensive unsafe exploration (crashing repeatedly during early training) and exhibits higher energy consumption and variance under extreme gusts.

This project implements a **custom from-scratch Lagrangian physics simulator** and a **Hybrid Residual RL controller**:

$$a_t = \operatorname{clip}\!\left(a_{\mathrm{LQR}}(s_t) + \beta \odot \pi_\theta(o_t),\; -1,\; 1\right)$$

The analytical LQR provides immediate step-0 stability and safe exploration, while a Soft Actor-Critic (SAC) policy (initialized near zero) learns only the nonlinear residual correction required to reject turbulent gusts and compensate for model mismatch.

---

## Key Results (100 Test Episodes = 5 Stress Scenarios × 20 Seeds)

All three controllers were evaluated on identical held-out seeds (`base_seed=1000`, strictly separate from training and validation seeds) across five stress regimes ranging from nominal step transfers to double opposing gusts (`15 m/s` & `13 m/s`), `2.1x` unknown payload mass, and `70°` initial swings.

| Controller | Survival (%) | Settled Success (%) | Position RMSE [m] | Control Energy [N²·s] | Mean Raw Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Discrete LQR (Baseline)** | **99.0%** | 28.0% | 1.469 | **1751.7** | 282.3 |
| **Pure SAC** | 95.0% | **44.0%** | 1.377 | 2044.0 | 280.2 |
| **Residual SAC (LQR + RL)** | **99.0%** | 38.0% | **1.166** | 1913.6 | **339.4** |

### Per-Scenario Breakdown

| Stress Scenario | Discrete LQR (Surv / Succ / RMSE) | Pure SAC (Surv / Succ / RMSE) | Residual SAC (Surv / Succ / RMSE) |
| :--- | :---: | :---: | :---: |
| `1_nominal_transfer` (2 m step, light wind) | 100% / 100% / 0.98 m | 100% / 100% / 0.86 m | 100% / 100% / 0.96 m |
| `2_moderate_gust` (3.5 m/s crosswind + 8 m/s gust) | 100% / 10% / 1.31 m | 100% / 20% / 1.28 m | **100% / 25% / 0.96 m** |
| `3_severe_gust` (15 & 13 m/s opposing gusts) | 95% / 15% / 1.67 m | 80% / 5% / 1.93 m | **95% / 20% / 1.40 m** |
| `4_mass_mismatch` (2.1× unknown payload + 11 m/s gust) | 100% / 0% / 2.13 m | 95% / **50%** / **1.55 m** | **100%** / 15% / 1.58 m |
| `5_large_swing` (70° initial swing + 12 m/s gust) | 100% / 15% / 1.27 m | 100% / **45%** / 1.27 m | **100%** / 30% / **0.94 m** |

**Key Takeaways:**
1. **20.6% lower tracking RMSE vs. LQR & 15.3% lower vs. Pure SAC**, achieving the highest overall reward (**339.4** vs. 282.3 LQR / 280.2 Pure SAC).
2. **Safe Exploration & Sample Efficiency:** Residual SAC maintains **85%–100% survival from step 0** and surpasses LQR raw reward by **60k timesteps**, whereas Pure SAC starts at 0% survival and crashes frequently for the first ~170k steps.
3. **Resilience in Extreme Gusts:** In `3_severe_gust`, Pure SAC drops to 80% survival and 5% success, while Residual SAC holds 95% survival and 4× higher settled success (20%).

---

## Visual Analysis

### 1. Sample Efficiency & Safe Exploration
![Learning Curves](assets/learning_curves.png)

### 2. Gust Stability Collapse Envelope (0 – 22 m/s)
![3-Way Gust Collapse](assets/gust_collapse_3way.png)

### 3. Control Authority Decomposition
![Residual Authority](assets/residual_authority.png)

---

## Physics & Control Architecture

### From-Scratch Lagrangian Simulator (`src/physics.py`)
* **Generalized Coordinates:** $q = [x, y, \theta, \phi]^T$ representing drone CoM position, pitch angle, and cable swing angle.
* **Closed-Form Dynamics:** Exact Euler-Lagrange equations with constant positive-definite mass matrix determinant $\det M(q) = I_d (m_d + m_p) m_d m_p L^2 > 0$, inverted analytically via Schur complement and integrated with **4th-order Runge-Kutta (RK4)** at 200 Hz (4 physics substeps per 50 Hz control step).
* **Stochastic Turbulence:** Exact discrete-time **Ornstein-Uhlenbeck** background turbulence superimposed with FAA/NASA-standard **1-cosine** discrete wind gusts, quadratic aerodynamic drag on both bodies, individual rotor thrust saturation, and real-time cable tension monitoring $T_c(t)$.
* **Unit-Tested Physics (`tests/validate_physics.py`):** Verified against analytical matrix inversion ($< 10^{-14}$), 10-second free-fall energy conservation ($< 10^{-10}$), exact two-body reduced-mass centripetal tension ($T_c = \mu L\dot{\phi}^2$), and coupled small-angle pendulum period $T = 2\pi\sqrt{\frac{m_d L}{(m_d+m_p)g}}$.

### Analytical Baseline & Implicit System-ID RL (`src/controllers.py`, `src/wrappers.py`)
* **Discrete LQR:** Exact analytical hover linearization $(A, B)$ validated against finite differences ($< 10^{-6}$), Van Loan block matrix-exponential ZOH discretization at 50 Hz, and Discrete Algebraic Riccati Equation (DARE) gain synthesis.
* **18D Implicit System-ID Observation (No Privileged Sensors):** Both Pure SAC and Residual SAC receive `[scaled_obs (10), prev_action (2), finite_diff_accel (4), leaky_pos_integral (2)]`. Finite-difference acceleration exposes unmodeled wind drag and mass mismatch through Newton's second law without requiring anemometers or payload load cells, while the leaky position integral eliminates steady-state droop.
* **Near-Zero Residual Actor Initialization:** Scaling the SAC actor output layer by $0.01$ with `log_std_bias = -1.8` ensures smooth step-0 handover from LQR.

---

## Failure Modes & Limitations

Honest engineering requires analyzing where the hybrid architecture still underperforms:

1. **Fighting the Nominal LQR Prior (`4_mass_mismatch` & `5_large_swing`):** While Residual SAC achieves the best overall RMSE and reward, Pure SAC achieves higher settled success under extreme model mismatch (`50%` vs `15%` at `2.1×` payload mass) and `70°` initial swings (`45%` vs `30%`), at the cost of higher control energy. Because the LQR operates with a fixed nominal hover thrust $T^* = (m_d + m_p)g$ and linear small-angle gains, the residual policy must spend part of its bounded authority $\beta = (0.70, 0.55)$ cancelling out biased LQR commands. Future work: replace static LQR with an **adaptive/integral LQR** or learned gating $\alpha(s_t) \in [0, 1]$ that attenuates the linear prior far from equilibrium.
2. **Slack-Cable Modeling Boundary:** During violent `70°` swings, instantaneous cable tension $T_c$ briefly drops below zero (`25%–30%` of episodes in `5_large_swing`). Our simulator explicitly detects and penalizes slack-cable events, but the rigid-rod kinematic constraint does not model free-fall ballistic decoupling and impulse snap-loading upon re-tensioning.
3. **2D Planar & Idealized Sensing:** Extending the simulator to full 3D $SE(3)$ quadrotor dynamics, motor first-order lag dynamics, and noisy IMU/vision state estimation (EKF) is required before hardware sim-to-real transfer.

---

## Reproducibility

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Week 1: Verify Lagrangian physics, energy conservation & Gymnasium compliance
PYTHONPATH=. python tests/validate_physics.py

# 3. Week 2: Verify Jacobians, controllability & LQR collapse baseline
PYTHONPATH=. python tests/validate_lqr.py

# 4. Week 3: Train Residual SAC and Pure SAC (200k timesteps each)
PYTHONPATH=. python tests/validate_week3.py --verify-only
PYTHONPATH=. python src/train.py --mode both --timesteps 200000 --n-envs 4 --seed 42

# 5. Week 4: Run full 100-episode ablation, 3-way gust sweep & generate all plots/GIFs
PYTHONPATH=. python src/evaluate_final.py --n-episodes 20 --sweep-episodes 15
