import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco


class UnitreeG1StandingEnvV99(MujocoEnv, utils.EzPickle):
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
        healthy_height_range=(0.70, 0.86),
        healthy_angle_limit=1.6,
        **kwargs,
    ):
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self._reset_noise_scale = reset_noise_scale
        self._terminate_when_unhealthy = terminate_when_unhealthy

        self._healthy_config = {
            "height_range": healthy_height_range,
            "angle_limit": healthy_angle_limit,
        }

        self._reward_config = {
            "alive": 0.15,
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 0.5,
            "lin_vel_z": -2.0,
            "ang_vel_xy": -0.05,
            "orientation": -1.0,
            "base_height": -10.0,
            "posture": 1.0,
            "tilt": 1.0,
            "contact": 0.18,
            "feet_swing_height": -20.0,
            "dof_acc": -2.5e-7,
            "dof_vel": -1e-3,
            "ctrl": -0.1,
            "action_rate": -0.01,
            "hip_pos": -1.0,
            "contact_no_vel": -0.2,
            "collision": 0.0,
            # speed penalty config: joint-speed above `speed_threshold` is penalized
            # penalty uses squared excess: -speed_penalty_weight * sum(max(0, |v|-threshold)^2)
            "speed_threshold": 2.0,
            "speed_penalty_weight": -1.0,
        }

        MujocoEnv.__init__(self, xml_file, frame_skip, observation_space=None, **kwargs)

        assert self.model.nu == 29

        # build joint groups and identify leg actuators (only these will accept actions)
        self._joint_groups = self._build_joint_groups()
        self.leg_actuators = np.array(self._joint_groups["leg"], dtype=int)

        # action space only for leg actuators
        n_leg_actions = int(self.leg_actuators.size)
        self.action_space = Box(low=-1.0, high=1.0, shape=(n_leg_actions,), dtype=np.float32)

        # full actuator control ranges (for expanding leg actions to full actuator vector)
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

        self.current_step = 0

        # previous actions are stored for the reduced (leg-only) action vector
        self.prev_action = np.zeros(n_leg_actions, dtype=np.float32)
        self.prev_prev_action = np.zeros(n_leg_actions, dtype=np.float32)

        self.target_qpos = self._build_target_qpos()
        self.init_qpos_standing = self.target_qpos.copy()

    def _build_joint_groups(self):
        leg_joints = list(range(12))
        waist_joints = list(range(12, 15))
        arm_joints = list(range(15, 29))
        hip_joints = [1, 2, 7, 8]
        return {
            "leg": leg_joints,
            "waist": waist_joints,
            "arm": arm_joints,
            "hip": hip_joints,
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
        height_range = self._healthy_config["height_range"]
        angle_limit = self._healthy_config["angle_limit"]

        height_ok = height_range[0] < torso_height < height_range[1]
        angle_ok = abs(pitch) < angle_limit and abs(roll) < angle_limit

        return height_ok and angle_ok

    def _reward_alive(self):
        return self._reward_config["alive"]

    def _reward_posture(self):
        qpos = self.data.qpos.flat.copy()
        joint_qpos = qpos[7:]
        target_joint = self.target_qpos[7:]
        joint_error = np.abs(joint_qpos - target_joint)
        return np.sum(np.exp(-5.0 * joint_error))

    def _reward_height(self):
        torso_height = self.data.xpos[self.torso_body_id][2]
        height_error = abs(torso_height - 0.78)
        return self._reward_config["base_height"] * height_error

    def _reward_tilt(self):
        imu = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        pitch, roll = self.quat_to_euler(imu)
        total_tilt = abs(pitch) + abs(roll)
        return self._reward_config["orientation"] * total_tilt

    def _reward_ang_vel(self):
        imu_gyro = self.data.sensordata[self.imu_gyro_id : self.imu_gyro_id + 3]
        return self._reward_config["ang_vel_xy"] * (abs(imu_gyro[0]) + abs(imu_gyro[1]))

    def _reward_lin_vel_z(self):
        lin_vel_z = self.data.qvel[2]
        return self._reward_config["lin_vel_z"] * abs(lin_vel_z)

    def _reward_dof_vel(self):
        joint_vel = np.abs(self.data.qvel[6:])
        return self._reward_config["dof_vel"] * np.sum(joint_vel)

    def _reward_dof_acc(self):
        joint_acc = np.abs(self.data.qacc[6:])
        return self._reward_config["dof_acc"] * np.sum(joint_acc)

    def _reward_ctrl(self, action):
        return self._reward_config["ctrl"] * np.sum(np.square(action))

    def _reward_action_rate(self):
        action_delta = self.prev_action - self.prev_prev_action
        return self._reward_config["action_rate"] * np.sum(np.square(action_delta))

    def _reward_hip_pos(self):
        qpos = self.data.qpos.flat.copy()
        joint_qpos = qpos[7:]
        hip_pos = joint_qpos[self._joint_groups["hip"]]
        return self._reward_config["hip_pos"] * np.sum(np.square(hip_pos))

    def _reward_dof_pos_limits(self):
        qpos = self.data.qpos.flat.copy()
        joint_qpos = qpos[7:]
        out_of_limits = -(joint_qpos - self.ctrl_low) * (joint_qpos < self.ctrl_low)
        out_of_limits += (joint_qpos - self.ctrl_high) * (joint_qpos > self.ctrl_high)
        return self._reward_config.get("dof_pos_limits", -5.0) * np.sum(out_of_limits)

    def _reward_contact(self):
        return self._reward_config["contact"]

    def _reward_speed_penalty(self):
        """Penalize joints that move faster than a configured threshold.

        Uses joint velocities (qvel[6:]) which correspond to actuated joints in this env.
        The penalty is: weight * sum(max(0, |v|-threshold)^2).
        Configure via `self._reward_config['speed_threshold']` and
        `self._reward_config['speed_penalty_weight']`.
        """
        joint_vel = np.abs(self.data.qvel[6:])
        thresh = float(self._reward_config.get("speed_threshold", 2.0))
        weight = float(self._reward_config.get("speed_penalty_weight", -1.0))
        excess = np.maximum(joint_vel - thresh, 0.0)
        penalty = weight * np.sum(excess ** 2)
        return penalty

    def _compute_reward(self, action):
        cfg = self._reward_config

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        breakdown = {
            "pelwis": torso_height,
            "pitch": pitch,
            "roll": roll
        }
        
        
        angle_limit = self._healthy_config["angle_limit"]

        # total = 1 - abs(torso_height - 0.76) * 2.0 - abs(pitch - angle_limit) * 0.05 - abs(roll - angle_limit) * 0.05
        total = 1 - abs(torso_height - 0.76) * 2.0
        
        # total += self.current_step * 0.005 if self._is_healthy(torso_height, pitch, roll) else 0.0
        return total, breakdown, total > 0
    def step(self, action):
        self.current_step += 1
        # clip reduced (leg-only) action vector
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # scale only leg actuators into actuator control range
        ctrl_range = (self.ctrl_high - self.ctrl_low)
        scaled_leg = self.ctrl_low[self.leg_actuators] + (
            action + 1.0
        ) * 0.5 * ctrl_range[self.leg_actuators]

        # expand to full actuator vector (other actuators receive zero command)
        full_scaled = np.zeros(self.model.nu, dtype=float)
        full_scaled[self.leg_actuators] = scaled_leg

        self.do_simulation(full_scaled, self.frame_skip)

        reward, breakdown, is_healthy = self._compute_reward(action)

        torso_height = self.data.xpos[self.torso_body_id][2]
        imu = self.data.sensordata[self.imu_quat_id : self.imu_quat_id + 4]
        pitch, roll = self.quat_to_euler(imu)

        terminated = (not is_healthy) if self._terminate_when_unhealthy else False
        truncated = False

        observation = self._get_obs()
        info = {
            "standing": is_healthy,
            "torso_height": torso_height,
            "pitch": pitch,
            "roll": roll,
            "reward_breakdown": breakdown,
        }

        self.prev_prev_action = self.prev_action.copy()
        self.prev_action = action.copy()

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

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
        self.prev_prev_action[:] = 0

        return self._get_obs()
