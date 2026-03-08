import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

def mass_center(model, data):
    mass = np.expand_dims(model.body_mass, axis=1)
    xpos = data.xipos
    return (np.sum(mass * xpos, axis=0) / np.sum(mass))[0:2]

class UnitreeG1StandingEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        xml_file="./models/scene.xml",
        frame_skip=10,
        ctrl_cost_weight=0.05,
        healthy_reward=1.0,
        upright_bonus_weight=2.0,
        velocity_penalty_weight=0.1,
        terminate_when_unhealthy=True,
        healthy_z_range=(0.5, 2.0),
        reset_noise_scale=0.1,
        **kwargs,
    ):
        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            ctrl_cost_weight,
            healthy_reward,
            upright_bonus_weight,
            velocity_penalty_weight,
            terminate_when_unhealthy,
            healthy_z_range,
            reset_noise_scale,
            **kwargs,
        )

        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward
        self._upright_bonus_weight = upright_bonus_weight
        self._velocity_penalty_weight = velocity_penalty_weight
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._reset_noise_scale = reset_noise_scale

        # Temporary dummy observation space (will be overridden)
        dummy_observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(71,),
            dtype=np.float64,
        )

        # Initialize MuJoCo model & data FIRST
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=dummy_observation_space,
            **kwargs,
        )

        # NOW self.model exists → safe to access nu, actuator ranges, etc.
        num_actuators = self.model.nu  # total actuators (should be 27)

        # Lower body = first 15 actuators (legs 12 + waist 3), arms = the rest (12)
        self.lower_actuator_indices = list(range(15))
        self.arm_actuator_indices   = list(range(15, num_actuators))

        # Now define real action space (only lower body)
        self.action_space = Box(
            low=-1.0,
            high=1.0,
            shape=(len(self.lower_actuator_indices),),  # (15,)
            dtype=np.float32,
        )

        # Optional: override observation space if you want to confirm shape
        # self.observation_space = Box(low=-np.inf, high=np.inf, shape=(self.model.nq + self.model.nv,), dtype=np.float64)

        # Cache ranges (full, but we slice them later)
        self.actuator_low  = self.model.actuator_ctrlrange[:, 0]
        self.actuator_high = self.model.actuator_ctrlrange[:, 1]
    # --------------------------------------------------
    @property
    def is_healthy(self):
        z = self.data.qpos[2]  # root z (pelvis/torso base)
        min_z, max_z = self._healthy_z_range
        return min_z < z < max_z

    @property
    def healthy_reward(self):
        return (self.is_healthy or not self._terminate_when_unhealthy) * self._healthy_reward

    def control_cost(self, action):
        # Only penalize the actions we actually control (lower body)
        return self._ctrl_cost_weight * np.sum(np.square(action))

    def upright_bonus(self):
        # Use IMU quaternion (w component = uprightness, cos(θ/2))
        quat = self.data.sensor("imu_quat").data  # [w, x, y, z]
        upright = quat[0] ** 2  # w² → 1.0 = perfect upright, 0 = 180° tilt
        return self._upright_bonus_weight * upright

    def velocity_penalty(self):
        # Penalize COM xy velocity (swaying)
        xy_vel = (mass_center(self.model, self.data) - mass_center(self.model, self.data))  # wait – need before/after, but approx current
        com_vel = self.data.subtree_linvel[1]  # subtree 1 = torso? or use imu
        return self._velocity_penalty_weight * np.sum(np.square(com_vel[:2]))  # xy only

    # --------------------------------------------------
    def step(self, action):
        # action is now only lower-body (15 dims)
        full_ctrl = np.zeros(self.model.nu)  # zero all

        # Apply learned action to lower body actuators
        full_ctrl[self.lower_actuator_indices] = (
            self.actuator_low[self.lower_actuator_indices]
            + (action + 1.0) * 0.5 * (self.actuator_high[self.lower_actuator_indices] - self.actuator_low[self.lower_actuator_indices])
        )

        # Arms get ZERO torque → passive / backdrivable → can be moved by second policy / external force
        # full_ctrl[self.arm_actuator_indices] remains 0.0

        xy_before = mass_center(self.model, self.data)

        self.do_simulation(full_ctrl, self.frame_skip)

        xy_after = mass_center(self.model, self.data)
        xy_velocity = (xy_after - xy_before) / self.dt
        x_velocity = xy_velocity[0]

        forward_reward = 0.0  # no forward for standing

        healthy_reward = self.healthy_reward
        ctrl_cost = self.control_cost(action)
        upright_bonus = self.upright_bonus()
        vel_penalty = self.velocity_penalty()

        reward = (
            healthy_reward
            + upright_bonus
            - ctrl_cost
            - vel_penalty
            # + 0.1 * x_velocity if you later want gentle shifting, but keep 0 for pure stand
        )

        observation = self._get_obs()
        terminated = (not self.is_healthy) if self._terminate_when_unhealthy else False
        truncated = False

        info = {
            "reward_healthy": healthy_reward,
            "reward_upright": upright_bonus,
            "reward_ctrl": -ctrl_cost,
            "reward_vel_penalty": -vel_penalty,
            "x_velocity": x_velocity,
            "z_height": self.data.qpos[2],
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