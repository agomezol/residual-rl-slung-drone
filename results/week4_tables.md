## Overall Ablation Summary (100 Test Episodes = 5 Scenarios × 20 Seeds)

| Controller | Survival (%) | Settled Success (%) | Position RMSE [m] | Max Swing [deg] | Control Energy [N²·s] | Slack Cable (%) | Mean Raw Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Discrete LQR** | 99.0% | 28.0% | 1.469 ± 0.522 | 54.9 ± 25.3 | 1751.7 | 6.0% | 282.3 ± 141.0 |
| **Pure SAC** | 95.0% | 44.0% | 1.377 ± 0.710 | 48.7 ± 19.2 | 2044.0 | 1.0% | 280.2 ± 203.5 |
| **Residual SAC (LQR + RL)** | 99.0% | 38.0% | 1.166 ± 0.479 | 55.0 ± 23.1 | 1913.6 | 5.0% | 339.4 ± 120.3 |

## Per-Scenario Breakdown

| Scenario | LQR (Surv / Succ / RMSE) | Pure SAC (Surv / Succ / RMSE) | Residual SAC (Surv / Succ / RMSE) |
| :--- | :---: | :---: | :---: |
| `1_nominal_transfer` | 100% / 100% / 0.98m | 100% / 100% / 0.86m | 100% / 100% / 0.96m |
| `2_moderate_gust` | 100% / 10% / 1.31m | 100% / 20% / 1.28m | 100% / 25% / 0.95m |
| `3_severe_gust` | 95% / 15% / 1.66m | 80% / 5% / 1.93m | 95% / 20% / 1.40m |
| `4_mass_mismatch` | 100% / 0% / 2.13m | 95% / 50% / 1.55m | 100% / 15% / 1.58m |
| `5_large_swing` | 100% / 15% / 1.27m | 100% / 45% / 1.27m | 100% / 30% / 0.94m |
