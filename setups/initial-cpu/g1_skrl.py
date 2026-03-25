import gymnasium as gym
from gymnasium.envs.mujoco import mujoco_env
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.trainers.torch import SequentialTrainer
from skrl.models.torch import GaussianMixin, DeterministicMixin, Model
from unitree_g1_env import UnitreeG1StandingEnv
from gymnasium.envs.mujoco import MujocoEnv 
from gymnasium.envs.registration import EnvSpec
import torch
import torch.nn as nn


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


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, self.num_actions)
        )

        self.log_std = nn.Parameter(torch.ones(self.num_actions) * -0.5)

    def compute(self, inputs, role):
        raw_mean = self.net(inputs["states"])
        mean = torch.tanh(raw_mean)   # <-- IMPORTANT FIX
        return mean, self.log_std, {}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self)
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 1)
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}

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
import os
os.makedirs("./g1stand", exist_ok=True)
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
agent.load("runs/26-03-11_20-29-57-691296_PPO/checkpoints/agent_100000.pt")  # Adjust path as needed
trainer.eval()
# trainer.train()
