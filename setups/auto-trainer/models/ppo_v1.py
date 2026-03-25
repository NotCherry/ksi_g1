import torch
from torch import nn
import numpy as np

from skrl.models.torch import GaussianMixin, DeterministicMixin, Model


class ResBlock(nn.Module):
    def __init__(self, size):
        super().__init__()

        # bottleneck residual block (more stable)
        self.fc1 = nn.Linear(size, size // 2)
        self.fc2 = nn.Linear(size // 2, size)

        self.activation = nn.SiLU()

    def forward(self, x):
        residual = x

        out = self.activation(self.fc1(x))
        out = self.fc2(out)

        return self.activation(out + residual)


# ========================
# Policy
# ========================

class Policy(GaussianMixin, Model):

    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self)

        hidden = 256

        self.fc_in = nn.Linear(self.num_observations, hidden)
        self.norm = nn.LayerNorm(hidden)

        self.res1 = ResBlock(hidden)
        self.res2 = ResBlock(hidden)
        self.res3 = ResBlock(hidden)

        self.fc_out = nn.Linear(hidden, self.num_actions)

        # better exploration initialization
        self.log_std = nn.Parameter(torch.ones(self.num_actions) * -1.0)

        self.activation = nn.SiLU()

        self._init_weights()

    def _init_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)

        # small output initialization (standard PPO trick)
        nn.init.orthogonal_(self.fc_out.weight, gain=0.01)

    def compute(self, inputs, role):

        states = inputs["states"]

        # sometimes SKRL sends list
        if isinstance(states, (list, tuple)):
            states = states[0]

        # flatten if needed
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)

        x = self.activation(self.norm(self.fc_in(states)))

        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)

        mean = self.fc_out(x)

        # clamp std for stability
        log_std = torch.clamp(self.log_std, -5, 2)

        return mean, log_std, {}


# ========================
# Value network
# ========================

class Value(DeterministicMixin, Model):

    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self)

        hidden = 256

        self.fc_in = nn.Linear(self.num_observations, hidden)
        self.norm = nn.LayerNorm(hidden)

        self.res1 = ResBlock(hidden)
        self.res2 = ResBlock(hidden)
        self.res3 = ResBlock(hidden)

        self.fc_out = nn.Linear(hidden, 1)

        self.activation = nn.SiLU()

        self._init_weights()

    def _init_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)

        nn.init.orthogonal_(self.fc_out.weight, gain=1.0)

    def compute(self, inputs, role):

        states = inputs["states"]

        if isinstance(states, (list, tuple)):
            states = states[0]

        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)

        x = self.activation(self.norm(self.fc_in(states)))

        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)

        value = self.fc_out(x)

        return value, {}