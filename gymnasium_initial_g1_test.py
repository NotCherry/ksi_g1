from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.envs.registration import EnvSpec
from gymnasium.spaces import Box
import numpy as np

class UnitreeG1StandEnv(MujocoEnv):
    def __init__(self, xml_file='./models/g1_29dof.xml', frame_skip=5, **kwargs):
        observation_space = Box(low=-np.inf, high=np.inf, shape=(self._get_obs_dim(xml_file),))  # Placeholder; compute actual dim
        super().__init__(xml_file, frame_skip, observation_space=observation_space, **kwargs)
        self.target_torso_height = 0.9  # Adjust based on G1 specs (standing height ~1.0m, but scaled)
        self.target_pose = np.zeros(self.model.nq)  # Target qpos for standing (straight joints); customize

    def _get_obs_dim(self, xml_file):
        # Temporary load to get dims (run once or hardcode after checking)
        from mujoco import MjModel
        model = MjModel.from_xml_path(xml_file)
        return model.nq + model.nv  # qpos + qvel; add more if needed (e.g., + model.nbody * 10 for cfrc_ext)

    def step(self, action):
        self.do_simulation(action, self.frame_skip)
        obs = self._get_obs()
        reward = self._get_reward(action)  # Pass action here
        terminated = self._is_terminated()
        truncated = False  # Or based on time limit
        info = {}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        return np.concatenate([self.data.qpos.flat, self.data.qvel.flat])  # Add cfrc_ext if needed: + self.data.cfrc_ext.flat

    def _get_reward(self, action):  # Accept action as parameter
        # Standing-focused: height bonus, pose alignment, low velocity/ctrl, alive
        torso_height = self.data.qpos[2]  # Assuming z-up
        height_reward = np.exp(-3.0 * (torso_height - self.target_torso_height)**2)  # Gaussian around target
        pose_diff = np.linalg.norm(self.data.qpos - self.target_pose)
        pose_reward = -0.1 * pose_diff
        vel_penalty = -0.01 * np.linalg.norm(self.data.qvel)
        ctrl_cost = -0.001 * np.square(action).sum()  # Your original ctrl_cost_weight=0.1, scaled down
        alive_bonus = 1.0 if torso_height > 0.5 else -1.0  # Prevent falling
        return height_reward + pose_reward + vel_penalty + ctrl_cost + alive_bonus

    def _is_terminated(self):
        return self.data.qpos[2] < 0.2  # Fallen if torso too low

    def reset_model(self):
        qpos = self.init_qpos + self.np_random.uniform(size=self.model.nq, low=-0.1, high=0.1)  # Noisy start near standing
        qvel = self.init_qvel + self.np_random.uniform(size=self.model.nv, low=-0.1, high=0.1)
        self.set_state(qpos, qvel)
        return self._get_obs()

# import isaacgym  # Keep commented if not using
import gymnasium as gym
import torch
import torch.nn as nn
# import the skrl components to build the RL system
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
# from skrl.envs.loaders.torch import load_isaacgym_env_preview4  # Commented
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

# seed for reproducibility
set_seed()  # e.g. `set_seed(42)` for fixed seed

# define shared model (stochastic and deterministic models) using mixins
class Shared(GaussianMixin, DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False,
                 clip_log_std=True, min_log_std=-20, max_log_std=2, reduction="sum"):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions, clip_log_std, min_log_std, max_log_std, reduction)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(nn.Linear(self.num_observations, 512),  # Increased for G1 complexity
                                 nn.ELU(),
                                 nn.Linear(512, 256),
                                 nn.ELU(),
                                 nn.Linear(256, 128),
                                 nn.ELU())
        self.mean_layer = nn.Linear(128, self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))
        self.value_layer = nn.Linear(128, 1)

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role)
        elif role == "value":
            return DeterministicMixin.act(self, inputs, role)

    def compute(self, inputs, role):
        if role == "policy":
            self._shared_output = self.net(inputs["states"])
            return self.mean_layer(self._shared_output), self.log_std_parameter, {}
        elif role == "value":
            shared_output = self.net(inputs["states"]) if self._shared_output is None else self._shared_output
            self._shared_output = None
            return self.value_layer(shared_output), {}

env_spec = EnvSpec(
    id="UnitreeG1StandEnv-v0",  # Arbitrary unique ID (required)
    entry_point=UnitreeG1StandEnv,  # Your env class (it's callable)
    # Add other optional attributes if needed, like max_episode_steps=1000
)

# load and wrap the environment (use custom UnitreeG1StandEnv)
env = gym.make_vec(env_spec, num_envs=1, vectorization_mode="sync", render_mode="human")  # Increase num_envs for speed; add render_mode="human" for 1 env
env = wrap_env(env)

device = env.device

# instantiate a memory as rollout buffer (any memory can be used for this)
memory = RandomMemory(memory_size=32, num_envs=env.num_envs, device=device)

# instantiate the agent's models (function approximators).
# PPO requires 2 models, visit its documentation for more details
# https://skrl.readthedocs.io/en/latest/api/agents/ppo.html#models
models = {}
models["policy"] = Shared(env.observation_space, env.action_space, device)
models["value"] = models["policy"]  # same instance: shared model

# configure and instantiate the agent (visit its documentation to see all the options)
# https://skrl.readthedocs.io/en/latest/api/agents/ppo.html#configuration-and-hyperparameters
cfg = PPO_DEFAULT_CONFIG.copy()
cfg["rollouts"] = 32  # memory_size
cfg["learning_epochs"] = 5
cfg["mini_batches"] = max(1, env.num_envs * cfg["rollouts"] // 32768)
cfg["discount_factor"] = 0.99
cfg["lambda"] = 0.95
cfg["learning_rate"] = 3e-4  # Slightly lower for stability on standing task
cfg["learning_rate_scheduler"] = KLAdaptiveRL
cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.008}
cfg["random_timesteps"] = 0
cfg["learning_starts"] = 0
cfg["grad_norm_clip"] = 1.0
cfg["ratio_clip"] = 0.2
cfg["value_clip"] = 0.2
cfg["clip_predicted_values"] = True
cfg["entropy_loss_scale"] = 0.01  # Encourage exploration for balance
cfg["value_loss_scale"] = 1.0  # Balance with policy loss
cfg["kl_threshold"] = 0
cfg["rewards_shaper"] = lambda rewards, timestep, timesteps: rewards * (1 - timestep / timesteps)  # Curriculum: decay over time for harder starts
cfg["state_preprocessor"] = RunningStandardScaler
cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
cfg["value_preprocessor"] = RunningStandardScaler
cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
# logging to TensorBoard and write checkpoints (in timesteps)
cfg["experiment"]["write_interval"] = 160
cfg["experiment"]["checkpoint_interval"] = 1600
cfg["experiment"]["directory"] = "runs/torch/UnitreeG1Stand"

agent = PPO(models=models,
            memory=memory,
            cfg=cfg,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

# configure and instantiate the RL trainer
cfg_trainer = {"timesteps": 1000000, "headless": True}  # Increase timesteps for convergence
trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)

# start training
# trainer.train()
# ... (your eval/inference code remains similar, but use the new env)

agent.load(r".\runs\torch\UnitreeG1Stand\26-03-07_09-52-39-798781_PPO\checkpoints\agent_118400.pt")
trainer.eval()