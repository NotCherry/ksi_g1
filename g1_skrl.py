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
        GaussianMixin.__init__(self)  # defaults are usually fine; can add clip_actions=True later if needed
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, self.num_actions)
        )
        self.log_std = nn.Parameter(torch.zeros(self.num_actions))  # consider init ≈ -0.5 or -1.0 for std ≈ 0.6–0.3

    def compute(self, inputs, role):
        mean = self.net(inputs["states"])
        # Optional but very common: squash mean to roughly match action bounds via tanh
        # mean = torch.tanh(mean)   # ← uncomment if your env actions are expected in [-1,1] range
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

trainer = SequentialTrainer(
    cfg={"timesteps": 1_000_000},
    env=env,
    agents=agent
)

trainer.train()
# models = {}
# models["policy"] = Shared(env.observation_space, env.action_space, device)
# models["value"] = models["policy"]  # same instance: shared model

# # configure and instantiate the agent (visit its documentation to see all the options)
# # https://skrl.readthedocs.io/en/latest/api/agents/ppo.html#configuration-and-hyperparameters
# cfg = PPO_DEFAULT_CONFIG.copy()
# cfg["learning_rate"] = 3e-4  # Slightly lower for stability on standing task
# cfg["learning_rate_scheduler"] = KLAdaptiveRL
# cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.008}
# cfg["random_timesteps"] = 0
# cfg["learning_starts"] = 0
# cfg["grad_norm_clip"] = 1.0
# cfg["ratio_clip"] = 0.2
# cfg["value_clip"] = 0.2
# cfg["clip_predicted_values"] = True
# cfg["entropy_loss_scale"] = 0.01  # Encourage exploration for balance
# cfg["value_loss_scale"] = 1.0  # Balance with policy loss
# cfg["kl_threshold"] = 0
# cfg["rewards_shaper"] = lambda rewards, timestep, timesteps: rewards * (1 - timestep / timesteps)  # Curriculum: decay over time for harder starts
# cfg["state_preprocessor"] = RunningStandardScaler
# cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
# cfg["value_preprocessor"] = RunningStandardScaler
# cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
# # logging to TensorBoard and write checkpoints (in timesteps)
# cfg["experiment"]["write_interval"] = 160
# cfg["experiment"]["checkpoint_interval"] = 1600
# cfg["experiment"]["directory"] = "runs/torch/UnitreeG1Stand"

# agent = PPO(models=models,
#             memory=memory,
#             cfg=cfg,
#             observation_space=env.observation_space,
#             action_space=env.action_space,
#             device=device)

# # configure and instantiate the RL trainer
# cfg_trainer = {"timesteps": 1000000, "headless": True}  # Increase timesteps for convergence
# trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)

# # start training
# trainer.train()
# # ... (your eval/inference code remains similar, but use the new env)