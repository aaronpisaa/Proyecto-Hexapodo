# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 256), activation=nn.ELU):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GaussianActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(256, 256)):
        super().__init__()
        self.backbone = MLP(obs_dim, hidden=hidden)
        self.actor_mean = nn.Linear(hidden[-1], act_dim)
        self.critic = nn.Linear(hidden[-1], 1)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor):
        feat = self.backbone(obs)
        mean = self.actor_mean(feat)
        value = self.critic(feat).squeeze(-1)
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)
        return dist, value

    @torch.no_grad()
    def act(self, obs: torch.Tensor):
        dist, value = self(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor):
        dist, value = self(obs)
        action = dist.mean
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    epochs: int = 5
    minibatch_size: int = 4096
    max_grad_norm: float = 1.0


class RolloutBuffer:
    def __init__(self):
        self.data = {
            "obs": [],
            "actions": [],
            "log_probs": [],
            "rewards": [],
            "dones": [],
            "values": [],
        }

    def add(self, obs, actions, log_probs, rewards, dones, values):
        self.data["obs"].append(obs)
        self.data["actions"].append(actions)
        self.data["log_probs"].append(log_probs)
        self.data["rewards"].append(rewards)
        self.data["dones"].append(dones)
        self.data["values"].append(values)

    def clear(self):
        for k in self.data:
            self.data[k] = []

    def stack(self) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in self.data.items():
            out[k] = torch.stack(v, dim=0)
        return out


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
):
    """
    rewards, dones, values: (T, N)
    last_value: (N,)
    """
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros(N, device=rewards.device)
    next_value = last_value

    for t in reversed(range(T)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        last_adv = delta + gamma * gae_lambda * not_done * last_adv
        advantages[t] = last_adv
        next_value = values[t]

    returns = advantages + values
    return advantages, returns


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    rollout: Dict[str, torch.Tensor],
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
):
    obs = rollout["obs"]      # (T,N,obs)
    actions = rollout["actions"]
    old_log_probs = rollout["log_probs"]
    old_values = rollout["values"]

    T, N = obs.shape[:2]
    batch_size = T * N

    obs = obs.reshape(batch_size, -1)
    actions = actions.reshape(batch_size, -1)
    old_log_probs = old_log_probs.reshape(batch_size)
    old_values = old_values.reshape(batch_size)
    advantages = advantages.reshape(batch_size)
    returns = returns.reshape(batch_size)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    idx = torch.randperm(batch_size, device=obs.device)

    for _ in range(cfg.epochs):
        for start in range(0, batch_size, cfg.minibatch_size):
            mb_idx = idx[start:start + cfg.minibatch_size]

            dist, values = model(obs[mb_idx])
            new_log_probs = dist.log_prob(actions[mb_idx]).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            ratio = torch.exp(new_log_probs - old_log_probs[mb_idx])
            adv_mb = advantages[mb_idx]

            surr1 = ratio * adv_mb
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
            policy_loss = -torch.min(surr1, surr2).mean()

            value_pred = values
            value_loss = 0.5 * ((returns[mb_idx] - value_pred) ** 2).mean()

            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()