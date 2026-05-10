import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco


class UnitreeG1StandingEnvV11(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        xml_file="/home/cherrry/Documents/ksi_g1/models/scene.xml",
        frame_skip=10,
        reset_noise_scale=0.0,
        terminate_when_unhealthy=True,
        reward_config=None,
        **kwargs,
    ):
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self._reset_noise_scale = reset_noise_scale
        self._terminate_when_unhealthy = terminate_when_unhealthy

        self._reward_config = reward_config or {
            "leg_weight": 3.0,
            "waist_weight": 1.0,
            "arm_weight": 0.3,
            "height_weight": 50.0,
            "height_target": 0.75,
            "height_scale": 10.0,
            "tilt_weight": 1.5,
            "balance_max_bonus": 5.0,
            "balance_growth_rate": 0.1,
            "balance_decay_rate": 2,
            "balance_threshold": 0.05,
            "alive_bonus": 0.1,
            "action_smooth_weight": 0.005,
            "joint_vel_weight": 0.0001,
        }

        MujocoEnv.__init__(self, xml_file, frame_skip, observation_space=None, **kwargs)

        assert self.model.nu == 29

        self.action_space = Box(low=-1.0, high=1.0, shape=(29,), dtype=np.float32)

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0]
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1]

        self.torso_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        self.imu_quat_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat"
        )
        self.imu_gyro_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro"
        )
        self.imu_acc_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc"
        )

        obs_dim = 29 + 29 + 4 + 3 + 3

        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.prev_action = np.zeros(29, dtype=np.float32)
        self.episode_step = 0
        self._balance_streak = 0

        self.healthy_height_range = (0.50, 0.95)
        self.healthy_angle_limit = 0.5

        self.target_qpos = self._build_target_qpos()
        self.init_qpos_standing = self.target_qpos.copy()

        self._joint_groups = self._build_joint_groups()

    def _build_joint_groups(self):
        leg_joints = list(range(12))
        waist_joints = list(range(12, 15))
        arm_joints = list(range(15, 29))
        return {
            "leg": leg_joints,
            "waist": waist_joints,
            "arm": arm_joints,
        }

    def _build_target_qpos(self):
        qpos = self.init_qpos.copy()
        qpos[7:] = 0.0
        qpos[7 + 3] = 0.1
        qpos[7 + 10] = 0.1
        return qpos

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

    def _compute_balance_bonus(self, joint_error, standing_factor, cfg):
        threshold = cfg["balance_threshold"]
        avg_error = np.mean(joint_error)

        if avg_error < threshold and standing_factor > 0.8:
            self._balance_streak += 1
        else:
            self._balance_streak = max(
                0, self._balance_streak - cfg["balance_decay_rate"]
            )

        bonus = min(
            cfg["balance_max_bonus"], cfg["balance_growth_rate"] * self._balance_streak
        )
        return bonus

    def _compute_reward(self, torso_height, pitch, roll, action, action_delta):
        cfg = self._reward_config

        qpos = self.data.qpos.flat.copy()
        joint_qpos = qpos[7:]

        target_joint = self.target_qpos[7:]
        joint_error = np.abs(joint_qpos - target_joint)

        leg_weight = cfg["leg_weight"]
        waist_weight = cfg["waist_weight"]
        arm_weight = cfg["arm_weight"]

        weights = np.zeros(29)
        weights[self._joint_groups["leg"]] = leg_weight
        weights[self._joint_groups["waist"]] = waist_weight
        weights[self._joint_groups["arm"]] = arm_weight

        scale = 5.0
        joint_reward = np.sum(weights * np.exp(-scale * joint_error))

        height_error = abs(torso_height - cfg["height_target"])
        height_reward = cfg["height_weight"] * np.exp(
            -cfg["height_scale"] * height_error
        )

        tilt = abs(pitch) + abs(roll)
        tilt_reward = cfg["tilt_weight"] * np.exp(-3.0 * tilt)

        height_factor = np.clip((torso_height - 0.45) / 0.30, 0.0, 1.0)
        tilt_factor = np.exp(-5.0 * (abs(pitch) + abs(roll)))
        standing_factor = height_factor * tilt_factor

        balance_bonus = self._compute_balance_bonus(joint_error, standing_factor, cfg)

        ctrl_cost = -cfg["action_smooth_weight"] * np.square(action).sum()

        action_delta_cost = (
            -cfg["action_smooth_weight"] * 0.3 * np.square(action_delta).sum()
        )

        joint_vel_cost = -cfg["joint_vel_weight"] * np.sum(np.abs(self.data.qvel))

        alive_bonus = cfg["alive_bonus"]

        total = (
            joint_reward
            + height_reward
            + tilt_reward
            + balance_bonus
            + ctrl_cost
            + action_delta_cost
            + joint_vel_cost
            + alive_bonus
        )

        total = total * standing_factor

        reward_breakdown = {
            "joint": joint_reward,
            "height": height_reward,
            "tilt": tilt_reward,
            "balance": balance_bonus,
            "ctrl": ctrl_cost,
            "action_delta": action_delta_cost,
            "joint_vel": joint_vel_cost,
            "alive": alive_bonus,
            "standing_factor": standing_factor,
        }

        return total, reward_breakdown

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)

        action_delta = action - self.prev_action

        scaled = self.ctrl_low + (action + 1) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.do_simulation(scaled, self.frame_skip)

        self.episode_step += 1

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        standing = self._is_healthy(torso_height, pitch, roll)

        reward, breakdown = self._compute_reward(
            torso_height, pitch, roll, action, action_delta
        )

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
            "balance_streak": self._balance_streak,
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        joint_pos = self.data.qpos[7:].flat.copy()
        joint_vel = self.data.qvel[6:].flat.copy()
        imu_quat = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        imu_gyro = self.data.sensordata[self.imu_gyro_id : self.imu_gyro_id + 3]
        imu_acc = self.data.sensordata[self.imu_acc_id : self.imu_acc_id + 3]

        return np.concatenate(
            [joint_pos, joint_vel, imu_quat, imu_gyro, imu_acc]
        ).astype(np.float32)

    def get_reward_config(self):
        return self._reward_config.copy()

    def set_reward_config(self, config):
        self._reward_config.update(config)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.reset_model()
        info = {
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
        self._balance_streak = 0

        return self._get_obs()
