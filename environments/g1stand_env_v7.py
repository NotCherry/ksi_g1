import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco
from pathlib import Path


def _default_xml_path() -> str:
    return str(Path(__file__).resolve().parents[1] / "models" / "scene.xml")


class UnitreeG1StandingEnvV7(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        xml_file=None,
        frame_skip=10,
        ctrl_cost_weight=0.01,
        reset_noise_scale=0.05,
        terminate_when_unhealthy=True,
        curriculum_level=0,
        reward_config=None,
        **kwargs,
    ):
        if xml_file is None:
            xml_file = _default_xml_path()
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self._ctrl_cost_weight = ctrl_cost_weight
        self._reset_noise_scale = reset_noise_scale
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._curriculum_level = curriculum_level

        self._reward_config = reward_config or {
            "height_target": 0.75,
            "height_weight": 2.0,
            "height_scale": 2.5,
            "tilt_weight": 1.5,
            "tilt_scale": 3.0,
            "alive_bonus": 0.1,
            "action_smooth_weight": 0.005,
            "joint_vel_weight": 0.0001,
            "feet_contact_weight": 0.2,
            "stand_threshold": 0.70,
            "feet_air_penalty": -0.05,
        }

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

        self.height_target = self._reward_config["height_target"]
        self.healthy_height_range = (0.65, 0.90)
        self.healthy_angle_limit = 0.3
        self.stand_threshold = self._reward_config["stand_threshold"]

        self.init_qpos_standing = self.init_qpos.copy()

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

    def _check_feet_contact(self):
        left_contact = False
        right_contact = False
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 in [1, 2] or contact.geom2 in [1, 2]:
                left_contact = True
            if contact.geom1 in [3, 4] or contact.geom2 in [3, 4]:
                right_contact = True
        return left_contact, right_contact

    def _compute_reward(self, torso_height, pitch, roll, action, action_delta):
        cfg = self._reward_config

        height_error = abs(torso_height - self.height_target)
        height_reward = cfg["height_weight"] * np.exp(
            -cfg["height_scale"] * height_error
        )

        tilt = abs(pitch) + abs(roll)
        tilt_reward = cfg["tilt_weight"] * np.exp(-cfg["tilt_scale"] * tilt)

        ctrl_cost = cfg["action_smooth_weight"] * np.square(action).sum()

        action_delta_cost = (
            cfg["action_smooth_weight"] * 0.3 * np.square(action_delta).sum()
        )

        joint_vel_cost = cfg["joint_vel_weight"] * np.sum(np.abs(self.data.qvel))

        left_contact, right_contact = self._check_feet_contact()
        both_feet = left_contact and right_contact
        feet_contact_reward = cfg["feet_contact_weight"] * (1.0 if both_feet else 0.0)

        feet_air_penalty = 0.0
        if cfg.get("feet_air_penalty", 0) < 0:
            if not (left_contact or right_contact):
                feet_air_penalty = cfg["feet_air_penalty"]

        alive_bonus = cfg["alive_bonus"]

        standing = (
            torso_height > self.stand_threshold
            and abs(pitch) < 0.25
            and abs(roll) < 0.25
        )
        stand_reward = 2.0 if standing else 0.0

        total = (
            height_reward
            + tilt_reward
            + ctrl_cost
            + action_delta_cost
            + joint_vel_cost
            + feet_contact_reward
            + feet_air_penalty
            + alive_bonus
            + stand_reward
        )

        reward_breakdown = {
            "height": height_reward,
            "tilt": tilt_reward,
            "ctrl": ctrl_cost,
            "action_delta": action_delta_cost,
            "joint_vel": joint_vel_cost,
            "feet_contact": feet_contact_reward,
            "feet_air": feet_air_penalty,
            "alive": alive_bonus,
            "stand": stand_reward,
        }

        return total, reward_breakdown, standing

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)

        action_delta = action - self.prev_action

        scaled = self.ctrl_low + (action + 1) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.do_simulation(scaled, self.frame_skip)

        self.episode_step += 1

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_sensor_id : self.imu_sensor_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        standing = self._is_healthy(torso_height, pitch, roll)

        if self._curriculum_level == 0:
            reward, breakdown, _ = self._compute_reward(
                torso_height, pitch, roll, action, action_delta
            )
        elif self._curriculum_level == 1:
            reward, breakdown, _ = self._compute_reward(
                torso_height, pitch, roll, action, action_delta
            )
            reward = reward * 0.7 + 0.3 * (1.0 if standing else 0.0)
        else:
            reward = 1.0 if standing else 0.0
            breakdown = {"stand": reward}

        terminated = False
        if self._terminate_when_unhealthy and not standing:
            terminated = True

        self.prev_action = action.copy()

        truncated = False
        obs = self._get_obs()
        info = {
            "standing": standing,
            "torso_height": torso_height,
            "pitch": pitch,
            "roll": roll,
            "reward_breakdown": breakdown,
            "curriculum_level": self._curriculum_level,
        }
        return obs, reward, terminated, truncated, info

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

    def get_reward_config(self):
        return self._reward_config.copy()

    def set_reward_config(self, config):
        self._reward_config.update(config)
        self.height_target = config.get("height_target", self.height_target)
        self.stand_threshold = config.get("stand_threshold", self.stand_threshold)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.reset_model()
        info = {
            "curriculum_level": self._curriculum_level,
            "reward_config": self._reward_config.copy(),
        }
        return obs, info

    def reset_model(self):
        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        qpos = self.init_qpos_standing + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
        )
        qvel = self.init_qvel + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nv
        )
        self.set_state(qpos, qvel)

        self.prev_action[:] = 0
        self.episode_step = 0

        return self._get_obs()
