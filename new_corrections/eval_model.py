import gymnasium as gym
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.trainers.torch import SequentialTrainer
from skrl.models.torch import GaussianMixin, DeterministicMixin, Model
from train_env import UnitreeG1StandingEnv
from gymnasium.envs.registration import EnvSpec
import torch
import torch.nn as nn
import numpy as np

env_spec = EnvSpec(
    id="UnitreeG1StandEnv-v0",  # Arbitrary unique ID (required)
    entry_point=UnitreeG1StandingEnv,  # Your env class (it's callable)
    # Add other optional attributes if needed, like max_episode_steps=1000
)

env = gym.make(env_spec, render_mode="human")
env = wrap_env(env)

device = env.device


memory = RandomMemory(
    memory_size=2048,
    num_envs=env.num_envs,
    device=device
)
class ResBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.fc1 = nn.Linear(size, size)
        self.fc2 = nn.Linear(size, size)
        self.activation = nn.SiLU()

    def forward(self, x):
        residual = x
        out = self.activation(self.fc1(x))
        out = self.fc2(out)
        return self.activation(out + residual)


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self)

        hidden = 512

        self.fc_in = nn.Linear(self.num_observations, hidden)
        self.res1 = ResBlock(hidden)
        self.res2 = ResBlock(hidden)
        self.res3 = ResBlock(hidden)
        self.fc_out = nn.Linear(hidden, self.num_actions)

        self.log_std = nn.Parameter(torch.ones(self.num_actions) * -0.5)

        self.activation = nn.SiLU()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.fc_out.weight, gain=0.01)

    def compute(self, inputs, role):
        states = inputs["states"]

        # SKRL czasem daje listę
        if isinstance(states, (list, tuple)):
            states = states[0]

        # ujednolicenie kształtu: [batch, obs_dim]
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)

        x = self.activation(self.fc_in(states))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)

        raw_mean = self.fc_out(x)
        mean = torch.tanh(raw_mean)

        return mean, self.log_std, {}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self)

        hidden = 512

        self.fc_in = nn.Linear(self.num_observations, hidden)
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

        x = self.activation(self.fc_in(states))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        return self.fc_out(x), {}

models = {}
models["policy"] = Policy(env.observation_space, env.action_space, device)
models["value"] = Value(env.observation_space, env.action_space, device)


cfg = PPO_DEFAULT_CONFIG.copy()
cfg["rollouts"] = 2048
cfg["learning_epochs"] = 10
cfg["mini_batches"] = 32
cfg["discount_factor"] = 0.99
cfg["lambda"] = 0.95


agent = PPO(
    models=models,
    memory=memory,
    cfg=cfg,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device,
)
trainer = SequentialTrainer(
    cfg={
        "timesteps": 100000,
        "experiment": {
            "directory": "./g1stand",  # use ./ for relative; or "/full/path/to/g1stand"
            "experiment_name": "g1stand",
            "checkpoint_interval": 10000
        }
    },
    env=env,
    agents=agent
)
# agent.load("./runs/26-03-11_21-17-15-230829_PPO/checkpoints/agent_10000.pt")  # Adjust path as needed
# trainer.eval()
# trainer.train()

agent.load("./runs/26-03-11_21-54-20-663070_PPO/checkpoints/agent_60000.pt")  # Adjust path as needed
trainer.eval()
# trainer.train()
