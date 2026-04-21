# Evaluation Statistics Report
Experiment: `mappo_rpo_v20_run13`
## Target scenario (evaluation configuration)
- **n_deputies**: 3
- **dt**: 1.0
- **max_steps**: 300
- **u_max**: 0.002
- **formation_radius**: 40.0
- **init_offset_max**: 35.0
- **goal_pos_tol**: 1.0
- **goal_vel_tol**: 0.05
- **safe_radius**: 8.0
- **collision_radius**: 2.0
- **keep_out_radius**: 10.0
- **n_random_frac**: 0.05

## Per-controller summary (mean ± std, plus 95% CI for success rate)
### LQR_APF
- Success: 170/200 = 0.850 (Wilson 95% CI [0.794, 0.893])
- Δv proxy mean: 0.954 m/s (std 0.234)
- Final mean position error: 0.648 m (std 0.149)
- Min separation (per-episode min): mean 57.02 m, worst 28.84 m
- Worst-case min separation occurred in episode 146 at step 0 with pair (0, 2)

### MAPPO
- Success: 161/200 = 0.805 (Wilson 95% CI [0.745, 0.854])
- Δv proxy mean: 0.973 m/s (std 0.228)
- Final mean position error: 0.753 m (std 0.156)
- Min separation (per-episode min): mean 57.07 m, worst 28.84 m
- Worst-case min separation occurred in episode 146 at step 0 with pair (0, 2)

## MAPPO vs LQR_APF (paired evaluation set)
- Success-rate difference: -0.045. McNemar exact p = 0.175 (paired). Fisher p = 0.290 (reference).
- Mean difference in dv_proxy: +0.0192 (bootstrap 95% CI [-0.0261, +0.0640])
- Mean difference in final_pos_err_mean: +0.1049 (bootstrap 95% CI [+0.0751, +0.1350])
- Mean difference in steps: +15.7615 (bootstrap 95% CI [+9.1849, +22.3501])
- Mean difference in min_separation: +0.0505 (bootstrap 95% CI [-1.9612, +2.0760])

## Interpretation notes
- With 50 Monte Carlo episodes, the observed success-rate difference may or may not be statistically distinguishable at this sample size; for paired evaluations, McNemar's exact test is the appropriate reference.
- The Δv proxy is the discrete-time approximation of the time integral of commanded acceleration magnitude: `Σ_i Σ_t ||u_i(t)|| Δt`. It is a control-effort / impulse metric (units of m/s), often used as a fuel proxy under constant-mass assumptions.
- Identical worst-case minimum separation values (to 0.01 m) can occur when the worst-case episode is dominated by the same initial geometry; the trajectory diagnostics above report the episode index, step, and deputy pair responsible for the minimum.
