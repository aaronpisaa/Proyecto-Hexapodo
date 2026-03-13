
import torch

from skrl.models.torch import DeterministicMixin, GaussianMixin, Model

class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(
            self,
            clip_actions=clip_actions,
            clip_log_std=True,
            min_log_std=-20.0,
            max_log_std=2.0,
        )

        obs_dim = self.num_observations
        act_dim = self.num_actions

        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 256),
            torch.nn.ELU(),
        )
        self.mean_layer = torch.nn.Linear(256, act_dim)
        self.log_std = torch.nn.Parameter(torch.zeros(act_dim))

    def compute(self, inputs, role=""):
        x = self.net(inputs["states"])
        return self.mean_layer(x), self.log_std, {}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions=clip_actions)

        obs_dim = self.num_observations
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 1),
        )

    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}