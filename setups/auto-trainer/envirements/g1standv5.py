import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco


class UnitreeG1StandingEnv(MujocoEnv, utils.EzPickle):

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        xml_file="./robot_models/scene.xml",
        frame_skip=10,
        ctrl_cost_weight=0.1,
        reset_noise_scale=0.1,
        terminate_when_unhealthy=True,
        survival_scale=0.05,   # <---- NEW
        impact_cost_weight=0.5e-1,
        impact_cost_range=(-np.inf, 10.0),
        **kwargs,
    ):
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self.ctrl_cost_weight = ctrl_cost_weight
        self.reset_noise_scale = reset_noise_scale
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.survival_scale = survival_scale

        self.episode_step = 0

        MujocoEnv.__init__(self, xml_file, frame_skip, observation_space=None, **kwargs)

        assert self.model.nu == 29

        self.action_space = Box(
            low=-1.0,
            high=1.0,
            shape=(29,),
            dtype=np.float32
        )

        self._ctrl_cost_weight = ctrl_cost_weight
        self._impact_cost_weight = impact_cost_weight
        self._impact_cost_range = impact_cost_range

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0]
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1]

        self.torso_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        self.left_foot_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"
        )
        self.right_foot_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"
        )

        self.imu_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat"
        )

        # Observation size computation
        obs_size = self.data.qpos.size + self.data.qvel.size
        obs_size -= 2                          # skipped qpos
        obs_size += self.data.cinert[1:].size  # com inertia (excluding root)
        obs_size += self.data.cvel[1:].size    # com velocity (excluding root)
        obs_size += (self.data.qvel.size - 6)  # actuator forces
        obs_size += self.data.cfrc_ext[1:].size  # external contact forces

        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32,
        )

        self.observation_structure = {
            "skipped_qpos": 2,
            "qpos": self.data.qpos.size - 2,
            "qvel": self.data.qvel.size,
            "cinert": self.data.cinert[1:].size,
            "cvel": self.data.cvel[1:].size,
            "qfrc_actuator": (self.data.qvel.size - 6),
            "cfrc_ext": self.data.cfrc_ext[1:].size,
            "ten_length": 0,
            "ten_velocity": 0,
        }

        # Optional sanity check (you can comment this out once stable)
        assert self.observation_space.shape[0] == self._get_obs().shape[0], (
            f"Obs space size {self.observation_space.shape[0]} "
            f"!= actual obs size {self._get_obs().shape[0]}"
        )

    def quat_to_euler(self, q):
        w, x, y, z = q
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(2 * (w * y - z * x))
        return pitch, roll

    def step(self, action):
        # Clip action to [-1, 1] to be safe
        action = np.clip(action, self.action_space.low, self.action_space.high)

        scaled = self.ctrl_low + (action + 1) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.do_simulation(scaled, self.frame_skip)

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_sensor_id:self.imu_sensor_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        reward = self._get_reward(torso_height)

        terminated = False
        if self.terminate_when_unhealthy:
            if torso_height < 0.55:
                terminated = True
            if abs(pitch) > 0.8:
                terminated = True
            if abs(roll) > 0.8:
                terminated = True
            # if self.episode_step >= 500:
            #     terminated = True

        truncated = False
        obs = self._get_obs()
        return obs, reward, terminated, truncated, {}

    def _get_reward(self, pos_after):
        uph_cost = (pos_after - 0) / self.model.opt.timestep
        quad_ctrl_cost = self._ctrl_cost_weight * np.square(self.data.ctrl).sum()
        quad_impact_cost = (
            self._impact_cost_weight * np.square(self.data.cfrc_ext).sum()
        )
        min_impact_cost, max_impact_cost = self._impact_cost_range
        quad_impact_cost = np.clip(quad_impact_cost, min_impact_cost, max_impact_cost)
        return uph_cost - quad_ctrl_cost - quad_impact_cost + 1

    def _get_obs(self):
        position = self.data.qpos.flatten()
        velocity = self.data.qvel.flatten()
        com_inertia = self.data.cinert[1:].flatten()
        com_velocity = self.data.cvel[1:].flatten()
        actuator_forces = self.data.qfrc_actuator[6:].flatten()
        external_contact_forces = self.data.cfrc_ext[1:].flatten()

        # Skip first 2 qpos elements
        position = position[2:]

        obs = np.concatenate(
            (
                position,
                velocity,
                com_inertia,
                com_velocity,
                actuator_forces,
                external_contact_forces,
            )
        )

        # Force float32 to match observation_space
        return obs.astype(np.float32)

    # Gymnasium-specific reset: must return (obs, info)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.reset_model()
        info = {}
        return obs, info

    def reset_model(self):
        noise_low = -self.reset_noise_scale
        noise_high = self.reset_noise_scale

        qpos = self.init_qpos + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
        )
        qvel = self.init_qvel + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nv
        )
        self.set_state(qpos, qvel)

        observation = self._get_obs()
        return observation
