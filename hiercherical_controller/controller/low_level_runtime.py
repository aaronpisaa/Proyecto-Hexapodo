# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
from skrl.models.torch import GaussianMixin, Model

from ..envs.hexapod_lowlevel_6phase_env_cfg import HexapodLowLevel6PhaseEnvCfg
from ..models.lowlevel import Policy as LowLevelPolicy





class LowLevelRuntime:
    """
    Wrapper para usar el low-level entrenado dentro del env high-level.
    """

    def __init__(self, env, checkpoint: str, device: str):
        self.env = env
        self.device = device

        obs_dim = getattr(env.cfg, "lowlevel_observation_space", env.cfg.observation_space)
        act_dim = getattr(env.cfg, "lowlevel_action_space", env.cfg.action_space)

        # Espacios ficticios mínimos para skrl model
        class DummySpace:
            def __init__(self, shape):
                self.shape = (shape,)

        self.policy = LowLevelPolicy(DummySpace(obs_dim), DummySpace(act_dim), device)
        self.policy.load(checkpoint)
        self.policy.eval()

        for p in self.policy.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self.policy.compute({"states": obs}, role="policy")
        return torch.tanh(mean)
