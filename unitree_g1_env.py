import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box


def mass_center(model, data):
    mass = np.expand_dims(model.body_mass, axis=1)
    xpos = data.xipos
    return (np.sum(mass * xpos, axis=0) / np.sum(mass))[0:2]


class UnitreeG1Env(MujocoEnv, utils.EzPickle):

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        xml_file="./models/scene.xml",
        frame_skip=10,
        forward_reward_weight=0.0,
        ctrl_cost_weight=0.001,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        healthy_z_range=(0.5, 2),
        reset_noise_scale=0.05,
        **kwargs,
    ):

        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            forward_reward_weight,
            ctrl_cost_weight,
            healthy_reward,
            terminate_when_unhealthy,
            healthy_z_range,
            reset_noise_scale,
            **kwargs,
        )

        self._forward_reward_weight = forward_reward_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward

        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range

        self._reset_noise_scale = reset_noise_scale

        observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(71,),
            dtype=np.float64,
        )

        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=observation_space,
            **kwargs,
        )

        # actuator ranges
        self.actuator_low = self.model.actuator_ctrlrange[:, 0]
        self.actuator_high = self.model.actuator_ctrlrange[:, 1]

        # action space normalized
        self.action_space = Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32,
        )

    # --------------------------------------------------

    @property
    def healthy_reward(self):
        return (
            self.is_healthy or not self._terminate_when_unhealthy
        ) * self._healthy_reward

    @property
    def is_healthy(self):
        z = self.data.qpos[2]
        min_z, max_z = self._healthy_z_range
        return min_z < z < max_z

    @property
    def terminated(self):
        return (not self.is_healthy) if self._terminate_when_unhealthy else False

    # --------------------------------------------------

    def control_cost(self, action):
        return self._ctrl_cost_weight * np.sum(np.square(action))

    # --------------------------------------------------

    def step(self, action):

        # scale action [-1,1] → actuator ctrlrange
        ctrl = self.actuator_low + (action + 1.0) * 0.5 * (
            self.actuator_high - self.actuator_low
        )

        xy_before = mass_center(self.model, self.data)

        self.do_simulation(ctrl, self.frame_skip)

        xy_after = mass_center(self.model, self.data)

        xy_velocity = (xy_after - xy_before) / self.dt
        x_velocity = xy_velocity[0]

        forward_reward = self._forward_reward_weight * x_velocity
        healthy_reward = self.healthy_reward

        ctrl_cost = self.control_cost(action)

        reward = forward_reward + healthy_reward - ctrl_cost

        observation = self._get_obs()

        terminated = self.terminated
        truncated = False

        info = {
            "reward_forward": forward_reward,
            "reward_ctrl": -ctrl_cost,
            "reward_survive": healthy_reward,
            "x_position": xy_after[0],
            "y_position": xy_after[1],
            "x_velocity": x_velocity,
        }

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    # --------------------------------------------------

    def _get_obs(self):

        position = self.data.qpos.flat.copy()
        velocity = self.data.qvel.flat.copy()

        return np.concatenate([position, velocity])

    # --------------------------------------------------

    def reset_model(self):

        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        qpos = self.init_qpos + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
        )

        qvel = self.init_qvel + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nv
        )

        self.set_state(qpos, qvel)

        return self._get_obs()