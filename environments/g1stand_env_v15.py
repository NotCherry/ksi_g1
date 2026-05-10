import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco


class UnitreeG1StandingEnvV15(MujocoEnv, utils.EzPickle):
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
        healthy_height_range=(0.40, 1.0),
        healthy_angle_limit=0.8,
        **kwargs,
    ):
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self._reset_noise_scale = reset_noise_scale
        self._terminate_when_unhealthy = terminate_when_unhealthy

        self._healthy_config = {
            "height_range": healthy_height_range,
            "angle_limit": healthy_angle_limit,
        }

        self._healthy_reward = 5.0
        self._forward_reward_weight = 0.0
        self._ctrl_cost_weight = 0.1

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

    @property
    def is_healthy(self):
        height_range = self._healthy_config["height_range"]
        angle_limit = self._healthy_config["angle_limit"]

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        height_ok = height_range[0] < torso_height < height_range[1]
        angle_ok = abs(pitch) < angle_limit and abs(roll) < angle_limit

        return height_ok and angle_ok

    @property
    def healthy_reward(self):
        return (
            float(self.is_healthy or self._terminate_when_unhealthy)
            * self._healthy_reward
        )

    def control_cost(self, action):
        return self._ctrl_cost_weight * np.sum(np.square(action))

    def _get_obs(self):
        joint_pos = self.data.qpos[7:].flat.copy()
        joint_vel = self.data.qvel[6:].flat.copy()
        imu_quat = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        imu_gyro = self.data.sensordata[self.imu_gyro_id : self.imu_gyro_id + 3]
        imu_acc = self.data.sensordata[self.imu_acc_id : self.imu_acc_id + 3]

        return np.concatenate(
            [joint_pos, joint_vel, imu_quat, imu_gyro, imu_acc]
        ).astype(np.float32)

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)

        scaled = self.ctrl_low + (action + 1) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.do_simulation(scaled, self.frame_skip)

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        ctrl_cost = self.control_cost(action)

        healthy_r = self.healthy_reward

        qpos = self.data.qpos.flat.copy()
        joint_qpos = qpos[7:]
        target_joint = self.target_qpos[7:]
        joint_error = np.abs(joint_qpos - target_joint)
        posture_reward = np.sum(np.exp(-5.0 * joint_error))

        height_error = abs(torso_height - 0.75)
        height_reward = 1.0 * np.exp(-10.0 * height_error)

        tilt = abs(pitch) + abs(roll)
        tilt_reward = 1.0 * np.exp(-3.0 * tilt)

        xy_velocity = np.linalg.norm(self.data.qvel[0:2])
        velocity_penalty = -0.1 * xy_velocity

        imu_gyro = self.data.sensordata[self.imu_gyro_id : self.imu_gyro_id + 3]
        gyro_penalty = -0.01 * np.linalg.norm(imu_gyro)

        rewards = (
            healthy_r
            + posture_reward
            + height_reward
            + tilt_reward
            + velocity_penalty
            + gyro_penalty
        )
        reward = rewards - ctrl_cost

        observation = self._get_obs()
        terminated = (not self.is_healthy) if self._terminate_when_unhealthy else False
        truncated = False

        info = {
            "standing": self.is_healthy,
            "torso_height": torso_height,
            "pitch": pitch,
            "roll": roll,
            "healthy_reward": healthy_r,
            "posture_reward": posture_reward,
            "height_reward": height_reward,
            "tilt_reward": tilt_reward,
            "velocity_penalty": velocity_penalty,
            "gyro_penalty": gyro_penalty,
            "ctrl_cost": -ctrl_cost,
        }

        self.prev_action = action.copy()

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.reset_model()
        info = {}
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

        return self._get_obs()
