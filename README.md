# Cooperative Multi-Spacecraft Proximity Operations via MAPPO

Three deputy satellites acquire a 40 m formation around a chief under discretized
Hill–Clohessy–Wiltshire dynamics, with hard keep-out and collision constraints.
A BC-initialized MAPPO controller is compared against an LQR+APF baseline on
paired initial conditions.

---

## Scenario

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Deputies | N | 3 |
| Timestep | Δt | 1 s |
| Horizon | T | 300 steps |
| Mean motion | n₀ | 1.1 × 10⁻³ rad/s (±5%) |
| Max accel | u_max | 2 × 10⁻³ m/s² |
| Formation radius | R_f | 40 m |
| Keep-out | r_KOS | 10 m |
| Soft safe | r_safe | 8 m |
| Hard collision | r_coll | 2 m |
| Pos tol | ε_p | 1 m |
| Vel tol | ε_v | 0.05 m/s |
| Init offset | — | 5–35 m |

## Training Configuration

| Component | Value |
|-----------|-------|
| Parallel envs | 32 |
| Rollout horizon | 256 |
| PPO updates | 3000 |
| γ, λ, ε | 0.995, 0.95, 0.2 |
| Actor LR (nominal) | 3 × 10⁻⁵ |
| Critic LR | 1 × 10⁻³ |
| PPO epochs / minibatch | 10 / 1024 |
| BC episodes / epochs | 80 / 25 |
| BC reg coef | 0.10 |
| Critic pretrain | 400 updates |
| Actor warm-up | 2800 updates @ 0.1× LR |
| log σ (frozen) | −2.0 |

## Results (200-episode paired hold-out, final checkpoint)

| Controller | Success (Wilson 95% CI) | Err [m] | Δv [m/s] | Steps |
|------------|-------------------------|---------|----------|-------|
| LQR+APF | 0.850 [0.794, 0.893] | 0.65 | 0.95 | 238 |
| MAPPO | 0.805 [0.745, 0.854] | 0.75 | 0.97 | 254 |

Paired McNemar exact p = 0.176. Zero hard safety violations on both sides.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train_mappo.py \
  --exp_name  mappo_rpo_v20_run13 \
  --seed      42 \
  --device    cpu \
  --n_envs    32 \
  --horizon   256 \
  --total_updates 3000 \
  --reward_mode   potential \
  --critic_pretrain_updates 400 \
  --warm_up_actor_updates   2800 \
  --warm_up_lr_factor       0.1 \
  --bc_episodes  80 \
  --bc_epochs    25 \
  --bc_reg_coef  0.1 \
  --bc_reg_min_coef 0.1 \
  --bc_reg_updates  3000 \
  --freeze_log_std \
  --log_std_value   -2.0 \
  --lr_actor  3e-5 \
  --lr_critic 1e-3 \
  --eval_every    25 \
  --eval_episodes 50
```

## Evaluate (paired, 200 episodes, final checkpoint)

```bash
python eval_policy.py \
  --exp_name   mappo_rpo_v20_run13 \
  --which      latest \
  --n_episodes 200 \
  --seed       123 \
  --deterministic
```

## Analyze (Wilson CI, McNemar, bootstrap)

```bash
python scripts/analyze_eval.py --exp_name mappo_rpo_v20_run13
```

## Plot

```bash
python plot_results.py --exp_name mappo_rpo_v20_run13
```

## LQR Sanity Check

```bash
python sanity_check_lqr.py --n_episodes 50
```

---

## Repository Layout

```
marl_rpo/
  dynamics.py       HCW A,B + ZOH discretization
  env.py            Gymnasium environment
  controllers.py    LQR+APF baseline
  mappo.py          Shared actor + centralized critic + PPO
  stats.py          Wilson CI, McNemar, bootstrap
  utils.py

train_mappo.py      Training entry point
eval_policy.py      Paired evaluation
plot_results.py     Training curves + trajectories
scripts/analyze_eval.py   Statistical report

outputs/mappo_rpo_v20_run13/
  config.json       Full run configuration
  checkpoints/policy_latest.pt
  checkpoints/policy_best.pt
  eval/summary_stats.json
  eval/metrics.csv
  train.csv
```

## Reproducibility

The configuration used for the reported results is serialized in
`outputs/mappo_rpo_v20_run13/config.json`. Evaluation artifacts (paired seeds,
per-episode metrics, statistical summary) are in
`outputs/mappo_rpo_v20_run13/eval/`.
