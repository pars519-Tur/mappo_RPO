"""mappo.py

Cooperative PPO with parameter sharing and a centralized critic (MAPPO-style CTDE).


"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonal_init(module: nn.Module, gain: float = 1.0) -> None:
    """Apply orthogonal initialization to all Linear layers."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


@dataclass
class PPOHyperParams:
    """Hyperparameters for the MAPPO training algorithm.
    """

    # Discounting / advantage estimation
    gamma: float = 0.995
    gae_lambda: float = 0.95

    # PPO objective
    clip_eps: float = 0.2

    # Learning rates.
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4

    # Optimization
    epochs: int = 10
    minibatch_size: int = 1024
    max_grad_norm: float = 0.5

    # Regularization
    ent_coef: float = 0.01
    vf_coef: float = 0.5

    # PPO-style value function clipping is disabled by default.
    use_value_clip: bool = False
    target_kl: float | None = 0.05


class SharedActor(nn.Module):
    """Shared Gaussian actor with tanh-squashing."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(256, 256)):
        super().__init__()

        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.mu = nn.Linear(in_dim, act_dim)

        # State-independent log-std (common PPO baseline).
        # We still clamp it for numerical stability.
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.0, dtype=torch.float32))
        self.log_std_min = -4.0
        self.log_std_max = -1.5

        orthogonal_init(self, gain=1.0)
        nn.init.orthogonal_(self.mu.weight, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max).expand_as(mu)
        return mu, log_std


class CentralCritic(nn.Module):
    """Centralized value function V(s)."""

    def __init__(self, state_dim: int, hidden_sizes=(256, 256)):
        super().__init__()

        layers = []
        in_dim = state_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        layers += [nn.Linear(in_dim, 1)]
        self.net = nn.Sequential(*layers)

        orthogonal_init(self, gain=1.0)
        last = self.net[-1]
        if isinstance(last, nn.Linear):
            nn.init.orthogonal_(last.weight, gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class TanhGaussianPolicy:
    """Gaussian policy with tanh action squashing."""

    def __init__(self, actor: SharedActor, eps: float = 1e-6):
        self.actor = actor
        self.eps = eps

    @staticmethod
    def _atanh(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x = torch.clamp(x, -1.0 + eps, 1.0 - eps)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a squashed action and a *self-consistent* log-probability.
        """
        mu, log_std = self.actor(obs)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)

        z = dist.rsample()
        a = torch.tanh(z)

        # Keep the action strictly within (-1, 1) so atanh is finite and consistent.
        a = torch.clamp(a, -1.0 + self.eps, 1.0 - self.eps)

        # Log-prob with tanh correction (computed via atanh(a) for consistency).
        z_a = self._atanh(a, self.eps)
        logp = dist.log_prob(z_a).sum(-1) - torch.log(1.0 - a.pow(2) + self.eps).sum(-1)
        return a, logp

    def log_prob_and_entropy(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log π(a | o) and the Gaussian entropy for a batch of (obs, action) pairs.
        """
        mu, log_std = self.actor(obs)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)

        # Use the same clamping convention as in sample() to keep (atanh, correction) consistent.
        a = torch.clamp(action, -1.0 + self.eps, 1.0 - self.eps)

        z = self._atanh(a, self.eps)
        logp = dist.log_prob(z).sum(-1) - torch.log(1.0 - a.pow(2) + self.eps).sum(-1)

        # Gaussian entropy is a standard proxy.
        entropy = dist.entropy().sum(-1)
        return logp, entropy


@dataclass
class RolloutBatch:
    local_obs: torch.Tensor        # (T, E, N, obs_dim)
    global_state: torch.Tensor     # (T, E, state_dim)
    actions: torch.Tensor          # (T, E, N, act_dim)
    logp: torch.Tensor             # (T, E, N)
    rewards: torch.Tensor          # (T, E)
    dones: torch.Tensor            # (T, E)
    values: torch.Tensor           # (T, E)
    last_value: torch.Tensor       # (E,)


class MAPPO:
    """MAPPO (CTDE) with a shared actor and centralized critic."""

    def __init__(self, obs_dim: int, act_dim: int, state_dim: int, hparams: PPOHyperParams, device: str = "cpu"):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.state_dim = int(state_dim)
        self.hparams = hparams
        self.device = torch.device(device)

        self.actor = SharedActor(self.obs_dim, self.act_dim).to(self.device)
        self.critic = CentralCritic(self.state_dim).to(self.device)
        self.policy = TanhGaussianPolicy(self.actor)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=hparams.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=hparams.lr_critic)

    @torch.no_grad()
    def act(self, local_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Sample actions for all agents given local observations.
        """

        obs_t = torch.as_tensor(local_obs, dtype=torch.float32, device=self.device)
        flat = obs_t.reshape(-1, self.obs_dim)
        a, logp = self.policy.sample(flat)

        a = a.reshape(*obs_t.shape[:-1], self.act_dim)
        logp = logp.reshape(*obs_t.shape[:-1])

        return a.cpu().numpy(), logp.cpu().numpy()

    @torch.no_grad()
    def value(self, global_state: np.ndarray) -> np.ndarray:
        """Evaluate the centralized value function V(s) without gradient tracking.
        """
        s = torch.as_tensor(global_state, dtype=torch.float32, device=self.device)
        v = self.critic(s)
        return v.cpu().numpy()

    def update(
        self,
        batch: RolloutBatch,
        bc_obs: Optional[torch.Tensor] = None,
        bc_act: Optional[torch.Tensor] = None,
        bc_coef: float = 0.0,
        bc_batch_size: int = 1024,
        bc_loss_mode: str = "action",
        skip_actor: bool = False,
    ) -> Dict[str, float]:
        hp = self.hparams

        # --- Advantage / return ---
        adv, ret = self._compute_gae(batch.rewards, batch.dones, batch.values, batch.last_value)

        T, E = adv.shape
        adv_flat = adv.reshape(-1)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        # --- Flatten actor tensors ---
        local_obs = batch.local_obs.to(self.device)
        actions = batch.actions.to(self.device)
        logp_old = batch.logp.to(self.device)

        N = int(local_obs.shape[2])

        local_obs_f = local_obs.reshape(T * E * N, self.obs_dim)
        actions_f = actions.reshape(T * E * N, self.act_dim)
        logp_old_f = logp_old.reshape(T * E * N)
        # Log-probability consistency verification.
        with torch.no_grad():
            logp_recalc, _ = self.policy.log_prob_and_entropy(local_obs_f, actions_f)
            logp_consistency_mae = (logp_recalc - logp_old_f).abs().mean().item()


        adv_agent = adv_flat.repeat_interleave(N)

        # --- Flatten critic tensors ---
        global_state = batch.global_state.to(self.device)
        global_state_f = global_state.reshape(T * E, self.state_dim)
        ret_f = ret.reshape(T * E).to(self.device)
        values_f = batch.values.to(self.device).reshape(T * E)

        # --- BC tensors ---
        if bc_coef > 0.0 and (bc_obs is not None) and (bc_act is not None):
            bc_obs = bc_obs.to(self.device)
            bc_act = bc_act.to(self.device)
            bc_batch_size = int(max(1, bc_batch_size))
        else:
            bc_obs = None
            bc_act = None
            bc_coef = 0.0

        # --- PPO minibatch update ---
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        total_kl_signed = 0.0
        total_bc_loss = 0.0
        n_actor_mb = 0
        n_critic_mb = 0
        n_bc_mb = 0

        actor_idx = torch.randperm(T * E * N, device=self.device)
        critic_idx = torch.randperm(T * E, device=self.device)

        mb = int(hp.minibatch_size)

        stop_actor = False
        for epoch in range(int(hp.epochs)):
            # Re-shuffle each epoch for SGD
            actor_idx = actor_idx[torch.randperm(actor_idx.numel(), device=self.device)]
            critic_idx = critic_idx[torch.randperm(critic_idx.numel(), device=self.device)]

            # ---------------- Actor update ----------------
            if not stop_actor and not skip_actor:
                for start in range(0, actor_idx.numel(), mb):
                    end = start + mb
                    idx = actor_idx[start:end]
                    if idx.numel() == 0:
                        continue

                    obs_mb = local_obs_f[idx]
                    act_mb = actions_f[idx]
                    logp_old_mb = logp_old_f[idx]
                    adv_mb = adv_agent[idx]

                    logp_new, entropy = self.policy.log_prob_and_entropy(obs_mb, act_mb)
                    ratio = torch.exp(logp_new - logp_old_mb)

                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps) * adv_mb
                    ppo_obj = torch.min(surr1, surr2)

                    actor_loss = -(ppo_obj).mean() - hp.ent_coef * entropy.mean()

                    # Optional BC regularization
                    if bc_obs is not None and bc_act is not None and bc_coef > 0.0:
                        k = min(bc_batch_size, bc_obs.shape[0])
                        idx_bc = torch.randint(0, bc_obs.shape[0], (k,), device=self.device)
                        obs_bc = bc_obs[idx_bc]
                        act_bc = bc_act[idx_bc]

                        mu_bc, _ = self.actor(obs_bc)
                        if str(bc_loss_mode).lower() in {"atanh", "mu"}:
                            # NOTE: atanh-based BC can overweight saturated actions.
                            mu_tgt = self.policy._atanh(act_bc, self.policy.eps)
                            bc_loss = F.mse_loss(mu_bc, mu_tgt)
                        else:
                            # Default: compute BC loss directly in the squashed action space.
                            pred_a = torch.tanh(mu_bc)
                            bc_loss = F.mse_loss(pred_a, act_bc)

                        actor_loss = actor_loss + float(bc_coef) * bc_loss

                        total_bc_loss += float(bc_loss.detach().cpu().item())
                        n_bc_mb += 1

                    self.opt_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), hp.max_grad_norm)
                    self.opt_actor.step()

                    # Diagnostics (KL approximations)
                    log_ratio = (logp_old_mb - logp_new)
                    approx_kl_signed = log_ratio.mean()
                    approx_kl = 0.5 * (log_ratio.pow(2)).mean()  

                    total_actor_loss += float(actor_loss.item())
                    total_entropy += float(entropy.mean().item())
                    total_kl += float(approx_kl.item())
                    total_kl_signed += float(approx_kl_signed.item())
                    n_actor_mb += 1

                    # Early stopping based on *unsigned* KL
                    if hp.target_kl is not None and float(approx_kl.item()) > 1.5 * float(hp.target_kl):
                        stop_actor = True
                        break

            # ---------------- Critic update ----------------
            for start in range(0, critic_idx.numel(), mb):
                end = start + mb
                idx = critic_idx[start:end]
                if idx.numel() == 0:
                    continue

                s_mb = global_state_f[idx]
                ret_mb = ret_f[idx]
                v_old_mb = values_f[idx]

                v = self.critic(s_mb)

                if hp.use_value_clip:
                    # PPO-style value function clipping (slows critic when returns shift).
                    v_clipped = v_old_mb + torch.clamp(v - v_old_mb, -hp.clip_eps, hp.clip_eps)
                    loss_unclipped = (v - ret_mb).pow(2)
                    loss_clipped = (v_clipped - ret_mb).pow(2)
                    critic_loss = 0.5 * torch.max(loss_unclipped, loss_clipped).mean()
                else:
                    # Plain MSE: critic tracks returns quickly when curriculum difficulty shifts.
                    critic_loss = 0.5 * (v - ret_mb).pow(2).mean()

                self.opt_critic.zero_grad(set_to_none=True)
                (hp.vf_coef * critic_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), hp.max_grad_norm)
                self.opt_critic.step()

                total_critic_loss += float(critic_loss.item())
                n_critic_mb += 1

        metrics = {
            "actor_loss": total_actor_loss / float(max(1, n_actor_mb)),
            "critic_loss": total_critic_loss / float(max(1, n_critic_mb)),
            "entropy": total_entropy / float(max(1, n_actor_mb)),
            # KL metrics
            "approx_kl": total_kl / float(max(1, n_actor_mb)),
            "approx_kl_signed": total_kl_signed / float(max(1, n_actor_mb)),
            "logp_consistency_mae": logp_consistency_mae,
            "bc_loss": total_bc_loss / float(max(1, n_bc_mb)),
            "actor_early_stop": 1.0 if stop_actor else 0.0,
        }
        return metrics

    def _compute_gae(
        self,
        rewards: torch.Tensor,   # (T,E)
        dones: torch.Tensor,     # (T,E)
        values: torch.Tensor,    # (T,E)
        last_value: torch.Tensor # (E,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute generalized advantage estimates (GAE-λ) and discounted returns.
        """
        hp = self.hparams

        T, E = rewards.shape
        adv = torch.zeros((T, E), dtype=torch.float32, device=self.device)

        last_adv = torch.zeros((E,), dtype=torch.float32, device=self.device)
        last_val = last_value.to(self.device)

        for t in reversed(range(T)):
            mask = 1.0 - dones[t].to(self.device)
            delta = rewards[t].to(self.device) + hp.gamma * last_val * mask - values[t].to(self.device)
            last_adv = delta + hp.gamma * hp.gae_lambda * last_adv * mask
            adv[t] = last_adv
            last_val = values[t].to(self.device)

        ret = adv + values.to(self.device)
        return adv.detach(), ret.detach()

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "hparams": self.hparams.__dict__,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
