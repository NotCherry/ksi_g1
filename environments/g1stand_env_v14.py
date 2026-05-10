import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco


class UnitreeG1StandingEnvV14(MujocoEnv, utils.EzPickle):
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
        initial_max_steps=40,
        max_step_growth=10,
        survival_threshold=0.25,
        improvement_threshold=0.6,
        max_steps_cap=1000,
        curriculum_update_interval=50,
        alive_bonus_max=5.0,
        alive_bonus_growth=0.01,
        completion_bonus=50.0,
        fall_penalty=-10.0,
        healthy_height_range=(0.40, 1.0),
        healthy_angle_limit=0.8,
        **kwargs,
    ):
        utils.EzPickle.__init__(self, xml_file, frame_skip, **kwargs)

        self._reset_noise_scale = reset_noise_scale
        self._terminate_when_unhealthy = terminate_when_unhealthy

        self._curriculum_config = {
            "initial_max_steps": initial_max_steps,
            "max_step_growth": max_step_growth,
            "survival_threshold": survival_threshold,
            "improvement_threshold": improvement_threshold,
            "max_steps_cap": max_steps_cap,
            "curriculum_update_interval": curriculum_update_interval,
            "current_max_steps": initial_max_steps,
        }

        self._alive_config = {
            "max": alive_bonus_max,
            "growth": alive_bonus_growth,
        }

        self._bonus_config = {
            "completion": completion_bonus,
            "fall_penalty": fall_penalty,
        }

        self._healthy_config = {
            "height_range": healthy_height_range,
            "angle_limit": healthy_angle_limit,
        }

        # Enhanced balance reward config for v14
        self._reward_config = reward_config or {
            # Joint position rewards
            "leg_weight": 3.0,
            "waist_weight": 1.0,
            "arm_weight": 0.3,
            # Height reward
            "height_weight": 50.0,
            "height_target": 0.75,
            "height_scale": 10.0,
            # Tilt penalty
            "tilt_weight": 1.5,
            # ===== V14 BALANCE IMPROVEMENTS =====
            # Increased balance bonus (was 8.0 in v13)
            "balance_max_bonus": 20.0,
            # Faster growth rate (was 0.15 in v13)
            "balance_growth_rate": 0.25,
            # Stricter joint error threshold (was 0.08 in v13)
            "balance_threshold": 0.06,
            # Lower standing factor threshold for streak (was 0.5 in v13)
            "balance_standing_threshold": 0.6,
            # IMU stability bonus - directly reward low pitch/roll
            "imu_stability_weight": 8.0,
            "imu_stability_scale": 5.0,
            # Angular velocity penalty for stability
            "angular_vel_penalty_weight": 1.0,
            # ===== END V14 BALANCE IMPROVEMENTS =====
            # Action smoothness
            "action_smooth_weight": 0.005,
            "joint_vel_weight": 0.0001,
            # IMU velocity penalty
            "imu_vel_weight": 0.5,
            # Minimum height bonus
            "min_height_bonus": 2.0,
        }

        self._episode_stats = {
            "lengths": [],
            "survived": [],
            "lengths_smoothed": [],
        }

        self._smoothed_mean_length = None
        self._ema_alpha = 0.1
        self._episode_count = 0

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
        self._episode_survived = False
        self._prev_healthy = True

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
        height_range = self._healthy_config["height_range"]
        angle_limit = self._healthy_config["angle_limit"]

        height_ok = height_range[0] < torso_height < height_range[1]
        angle_ok = abs(pitch) < angle_limit and abs(roll) < angle_limit

        return height_ok and angle_ok

    def _compute_balance_bonus(self, joint_error, standing_factor, tilt, cfg):
        """
        V14 Enhanced balance bonus:
        - Stricter joint error threshold (0.06 vs 0.08)
        - Higher max bonus (20.0 vs 8.0)
        - Faster growth rate (0.25 vs 0.15)
        - Uses combined metric of joint error AND tilt for streak
        """
        threshold = cfg["balance_threshold"]
        standing_threshold = cfg["balance_standing_threshold"]
        avg_error = np.mean(joint_error)

        # V14: Use combined metric - both low joint error AND good standing factor
        combined_metric = avg_error + tilt  # Lower is better
        combined_threshold = threshold + 0.15  # Corresponding tilt threshold

        if avg_error < threshold and standing_factor > standing_threshold:
            self._balance_streak += 1
        else:
            self._balance_streak = max(0, self._balance_streak - 1)

        bonus = min(
            cfg["balance_max_bonus"], cfg["balance_growth_rate"] * self._balance_streak
        )
        return bonus

    def _compute_imu_stability_bonus(self, pitch, roll, cfg):
        """
        V14 NEW: Direct IMU stability reward
        Rewards keeping pitch and roll close to zero (stable standing)
        """
        total_tilt = abs(pitch) + abs(roll)
        # Exponential reward for low tilt - max out at very low tilt
        bonus = cfg["imu_stability_weight"] * np.exp(
            -cfg["imu_stability_scale"] * total_tilt
        )
        return bonus

    def _compute_angular_vel_penalty(self, cfg):
        """
        V14 NEW: Angular velocity penalty
        Penalizes high angular velocities - robot is unstable if spinning
        """
        imu_gyro = self.data.sensordata[self.imu_gyro_id : self.imu_gyro_id + 3]
        gyro_mag = np.linalg.norm(imu_gyro)
        # Penalize high angular velocities
        penalty = -cfg["angular_vel_penalty_weight"] * gyro_mag
        return penalty

    def _compute_imu_vel_penalty(self, cfg):
        imu_gyro = self.data.sensordata[self.imu_gyro_id : self.imu_gyro_id + 3]
        imu_acc = self.data.sensordata[self.imu_acc_id : self.imu_acc_id + 3]
        gyro_mag = np.linalg.norm(imu_gyro)
        acc_mag = np.linalg.norm(imu_acc) - 9.81
        penalty = -cfg["imu_vel_weight"] * (gyro_mag + abs(acc_mag))
        return penalty

    def _compute_min_height_bonus(self, torso_height, cfg):
        height_weight = cfg["min_height_bonus"]
        min_height = 0.45
        if torso_height >= min_height:
            return height_weight
        return 0.0

    def _compute_time_growing_alive_bonus(self):
        alive_max = self._alive_config["max"]
        growth = self._alive_config["growth"]
        bonus = min(alive_max, growth * self.episode_step)
        return bonus

    def _compute_reward(
        self, torso_height, pitch, roll, action, action_delta, is_healthy
    ):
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
        tilt_factor = np.exp(-5.0 * tilt)
        standing_factor = height_factor * tilt_factor

        # V14: Enhanced balance bonus with stricter thresholds
        balance_bonus = self._compute_balance_bonus(
            joint_error, standing_factor, tilt, cfg
        )

        # V14: NEW IMU stability bonus
        imu_stability_bonus = self._compute_imu_stability_bonus(pitch, roll, cfg)

        # V14: NEW angular velocity penalty
        angular_vel_penalty = self._compute_angular_vel_penalty(cfg)

        imu_vel_penalty = self._compute_imu_vel_penalty(cfg)

        min_height_bonus = self._compute_min_height_bonus(torso_height, cfg)

        ctrl_cost = -cfg["action_smooth_weight"] * np.square(action).sum()

        action_delta_cost = (
            -cfg["action_smooth_weight"] * 0.3 * np.square(action_delta).sum()
        )

        joint_vel_cost = -cfg["joint_vel_weight"] * np.sum(np.abs(self.data.qvel))

        alive_bonus = self._compute_time_growing_alive_bonus()

        recovery_bonus = 0.0
        if not self._prev_healthy and is_healthy:
            recovery_bonus = 5.0

        total = (
            joint_reward
            + height_reward
            + tilt_reward
            + balance_bonus
            + imu_stability_bonus  # V14: NEW
            + angular_vel_penalty  # V14: NEW
            + imu_vel_penalty
            + min_height_bonus
            + ctrl_cost
            + action_delta_cost
            + joint_vel_cost
            + alive_bonus
            + recovery_bonus
        )

        reward_breakdown = {
            "joint": joint_reward,
            "height": height_reward,
            "tilt": tilt_reward,
            "balance": balance_bonus,
            "imu_stability": imu_stability_bonus,  # V14: NEW
            "angular_vel": angular_vel_penalty,  # V14: NEW
            "imu_vel": imu_vel_penalty,
            "min_height": min_height_bonus,
            "ctrl": ctrl_cost,
            "action_delta": action_delta_cost,
            "joint_vel": joint_vel_cost,
            "alive": alive_bonus,
            "recovery": recovery_bonus,
            "standing_factor": standing_factor,
            "total": total,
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

        is_healthy = self._is_healthy(torso_height, pitch, roll)

        reward, breakdown = self._compute_reward(
            torso_height, pitch, roll, action, action_delta, is_healthy
        )

        terminated = False
        truncated = False

        if self._terminate_when_unhealthy and not is_healthy:
            terminated = True
            self._episode_survived = False
            reward += self._bonus_config["fall_penalty"]
        elif self.episode_step >= self._curriculum_config["current_max_steps"]:
            truncated = True
            self._episode_survived = True
            reward += self._bonus_config["completion"]

        self.prev_action = action.copy()
        self._prev_healthy = is_healthy

        if terminated or truncated:
            self.record_episode(self.episode_step, self._episode_survived)
            self._episode_count += 1
            update_interval = self._curriculum_config["curriculum_update_interval"]
            if self._episode_count >= update_interval:
                self._update_curriculum_auto()
                self._episode_count = 0

        obs = self._get_obs()
        info = {
            "standing": is_healthy,
            "torso_height": torso_height,
            "pitch": pitch,
            "roll": roll,
            "reward_breakdown": breakdown,
            "balance_streak": self._balance_streak,
            "current_max_steps": self._curriculum_config["current_max_steps"],
            "terminated": terminated,
            "truncated": truncated,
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

    def get_curriculum_config(self):
        return self._curriculum_config.copy()

    def set_curriculum_config(self, config):
        self._curriculum_config.update(config)

    def _update_curriculum_auto(self):
        lengths = self._episode_stats["lengths"]
        survived = self._episode_stats["survived"]

        if not lengths or len(lengths) < 10:
            return

        recent_lengths = lengths[
            -self._curriculum_config["curriculum_update_interval"] :
        ]
        recent_survived = survived[
            -self._curriculum_config["curriculum_update_interval"] :
        ]

        mean_length = np.mean(recent_lengths)
        if self._smoothed_mean_length is None:
            self._smoothed_mean_length = mean_length
        else:
            self._smoothed_mean_length = (
                self._ema_alpha * mean_length
                + (1 - self._ema_alpha) * self._smoothed_mean_length
            )

        survival_rate = np.mean(recent_survived) if recent_survived else 0.0

        current_max = self._curriculum_config["current_max_steps"]
        threshold = self._curriculum_config["survival_threshold"]
        improvement_thresh = self._curriculum_config["improvement_threshold"]
        growth = self._curriculum_config["max_step_growth"]
        cap = self._curriculum_config["max_steps_cap"]

        improved = self._smoothed_mean_length > (current_max * improvement_thresh)
        enough_survive = survival_rate >= threshold

        if enough_survive or improved:
            new_max = min(int(current_max + growth), cap)
            if new_max > current_max:
                self._curriculum_config["current_max_steps"] = new_max

    def update_curriculum(self, episode_lengths, survived_ratios):
        if not episode_lengths:
            return

        mean_length = np.mean(episode_lengths)
        if self._smoothed_mean_length is None:
            self._smoothed_mean_length = mean_length
        else:
            self._smoothed_mean_length = (
                self._ema_alpha * mean_length
                + (1 - self._ema_alpha) * self._smoothed_mean_length
            )

        survival_rate = np.mean(survived_ratios) if survived_ratios else 0.0

        current_max = self._curriculum_config["current_max_steps"]
        threshold = self._curriculum_config["survival_threshold"]
        growth = self._curriculum_config["max_step_growth"]
        cap = self._curriculum_config["max_steps_cap"]
        improvement_thresh = self._curriculum_config["improvement_threshold"]

        improved = self._smoothed_mean_length > (current_max * improvement_thresh)
        enough_survive = survival_rate >= threshold

        if enough_survive or improved:
            new_max = min(int(current_max + growth), cap)
            if new_max > current_max:
                self._curriculum_config["current_max_steps"] = new_max

    def record_episode(self, length, survived):
        self._episode_stats["lengths"].append(length)
        self._episode_stats["survived"].append(1.0 if survived else 0.0)

        if len(self._episode_stats["lengths"]) > 10000:
            self._episode_stats["lengths"] = self._episode_stats["lengths"][-10000:]
            self._episode_stats["survived"] = self._episode_stats["survived"][-10000:]

    def get_episode_stats(self):
        return self._episode_stats.copy()

    def set_healthy_thresholds(self, height_range=None, angle_limit=None):
        if height_range:
            self._healthy_config["height_range"] = height_range
        if angle_limit is not None:
            self._healthy_config["angle_limit"] = angle_limit

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.reset_model()
        info = {
            "reward_config": self._reward_config.copy(),
            "curriculum_config": self._curriculum_config.copy(),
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
        self._episode_survived = False
        self._prev_healthy = True

        return self._get_obs()
