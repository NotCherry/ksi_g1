import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco
from pathlib import Path


def _default_xml_path() -> str:
    return str(Path(__file__).resolve().parents[1] / "models" / "scene.xml")


class UnitreeG1StandingEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        xml_file=None,
        frame_skip=10,
        ctrl_cost_weight=0.01,
        reset_noise_scale=0.1,
        terminate_when_unhealthy=True,
        curriculum_level=0,
        **kwargs,
    ):
        if xml_file is None:
            xml_file = _default_xml_path()
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self._ctrl_cost_weight = ctrl_cost_weight
        self._reset_noise_scale = reset_noise_scale
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._curriculum_level = curriculum_level

        MujocoEnv.__init__(self, xml_file, frame_skip, observation_space=None, **kwargs)

        assert self.model.nu == 29

        self.action_space = Box(low=-1.0, high=1.0, shape=(29,), dtype=np.float32)

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0]
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1]

        self.torso_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        self.imu_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat"
        )

        obs_dim = self.model.nq + self.model.nv + 29 + 3

        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.prev_action = np.zeros(29, dtype=np.float32)
        self.episode_step = 0

        self.height_target = 0.78
        self.healthy_height_range = (0.55, 1.0)
        self.healthy_angle_limit = 0.8

    def quat_to_euler(self, q):
        w, x, y, z = q
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(2 * (w * y - z * x))
        return pitch, roll

    def _is_healthy(self, torso_height, pitch, roll):
        height_ok = (
            self.healthy_height_range[0] < torso_height < self.healthy_height_range[1]
        )
        angle_ok = (
            abs(pitch) < self.healthy_angle_limit
            and abs(roll) < self.healthy_angle_limit
        )
        return height_ok and angle_ok

    def _get_curriculum_reward(self, torso_height, pitch, roll, action, standing):
        height_error = abs(torso_height - self.height_target)
        tilt = abs(pitch) + abs(roll)
        ctrl_cost = self._ctrl_cost_weight * np.square(action).sum()

        if self._curriculum_level == 0:
            # Stage 1: Heavy shaping - learn to stand
            reward = 1.0 - 2.0 * height_error - 0.5 * tilt - 0.01 * ctrl_cost
        elif self._curriculum_level == 1:
            # Stage 2: Medium shaping - refine balance
            reward = 1.0 - 1.0 * height_error - 0.2 * tilt - 0.005 * ctrl_cost
        else:
            # Stage 3: Near-binary - only standing matters
            if standing:
                reward = 1.0 - 0.1 * ctrl_cost
            else:
                reward = 0.0

        return reward

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)

        scaled = self.ctrl_low + (action + 1) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.do_simulation(scaled, self.frame_skip)

        self.episode_step += 1

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_sensor_id : self.imu_sensor_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        standing = self._is_healthy(torso_height, pitch, roll)
        reward = self._get_curriculum_reward(
            torso_height, pitch, roll, action, standing
        )

        terminated = False
        if self._terminate_when_unhealthy and not standing:
            terminated = True

        self.prev_action = action.copy()

        truncated = False
        obs = self._get_obs()
        return obs, reward, terminated, truncated, {"standing": standing}

    def _get_obs(self):
        qpos = self.data.qpos.flat.copy()
        qvel = self.data.qvel.flat.copy()
        imu = self.data.sensordata[self.imu_sensor_id : self.imu_sensor_id + 4]

        return np.concatenate([qpos, qvel, self.prev_action, imu[:3]]).astype(
            np.float32
        )

    def set_curriculum_level(self, level):
        self._curriculum_level = max(0, min(level, 2))

    def get_curriculum_level(self):
        return self._curriculum_level

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.reset_model()
        info = {"curriculum_level": self._curriculum_level}
        return obs, info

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

        self.prev_action[:] = 0
        self.episode_step = 0

        return self._get_obs()
