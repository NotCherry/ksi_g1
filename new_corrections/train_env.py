import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco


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
        ctrl_cost_weight: float = 0.1,
        uph_cost_weight: float = 1,
        impact_cost_weight: float = 0.5e-6,
        impact_cost_range: tuple[float, float] = (-np.inf, 10.0),
        terminate_when_unhealthy=True,
        reset_noise_scale=0.1,
        use_stance_stability=True,
        **kwargs,
    ):
        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            ctrl_cost_weight,
            uph_cost_weight,
            impact_cost_weight,
            impact_cost_range,
            terminate_when_unhealthy,
            reset_noise_scale,
            use_stance_stability,
            **kwargs,
        )

        self._uph_cost_weight = uph_cost_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._impact_cost_weight = impact_cost_weight
        self._impact_cost_range = impact_cost_range
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._reset_noise_scale = reset_noise_scale
        self.use_stance_stability = use_stance_stability

        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=None,
            **kwargs,
        )

        # Observation space
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.model.nq + self.model.nv,),
            dtype=np.float64,
        )

        # Actuators
        num_actuators = self.model.nu
        assert num_actuators == 29, f"Expected 29 actuators, got {num_actuators}"

        self.action_space = Box(
            low=-1.0,
            high=1.0,
            shape=(num_actuators,),
            dtype=np.float32,
        )

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0]
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1]

        # Body IDs
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.left_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        self.imu_quat_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat"
        )

        # Actuator indices for foot load estimation
        self.left_ankle_pitch_id = 4
        self.left_ankle_roll_id = 5
        self.right_ankle_pitch_id = 10
        self.right_ankle_roll_id = 11

        self.prev_action = np.zeros(num_actuators, dtype=np.float32)

    # --------------------------------------------------
    def quat_to_euler(self, quat):
        w, x, y, z = quat
        roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = np.arcsin(2*(w*y - z*x))
        return pitch, roll

    # --------------------------------------------------
    def estimate_foot_contact(self, foot_body_id, ankle_pitch_id, ankle_roll_id):
        foot_height = self.data.xpos[foot_body_id][2]
        foot_vel = np.linalg.norm(self.data.cvel[foot_body_id])
        load = abs(self.data.actuator_force[ankle_pitch_id]) + abs(self.data.actuator_force[ankle_roll_id])

        HEIGHT_MARGIN = 0.1
        LOAD_THRESHOLD = 8.0
        VEL_THRESHOLD = 0.25

        return (
            foot_height < HEIGHT_MARGIN and
            load > LOAD_THRESHOLD and
            foot_vel < VEL_THRESHOLD
        )

    # --------------------------------------------------
    def _get_reward(self):
        torso_healthy = 0.65 < self.data.xpos[self.torso_body_id][2] < 0.85
        feet_healthy = self.data.xpos[self.left_foot_body_id][2] < 0.2 and self.data.xpos[self.right_foot_body_id][2] < 0.2
        print(f"Torso height: {self.data.xpos[self.torso_body_id][2]:.3f}, Left foot height: {self.data.xpos[self.left_foot_body_id][2]:.3f}, Right foot height: {self.data.xpos[self.right_foot_body_id][2]:.3f}", f"Healthy: {torso_healthy and feet_healthy}")
        return torso_healthy and feet_healthy

    @property
    def is_healthy(self):
        return self._get_reward()

    # --------------------------------------------------
    def step(self, action):

        # Scale action
        scaled_action = self.ctrl_low + (action + 1.0) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.do_simulation(scaled_action, self.frame_skip)

        pos_after = self.data.xpos[self.torso_body_id][2]
        body_range = [0.7, 0.9]

        quad_ctrl_cost = self._ctrl_cost_weight * np.square(self.data.ctrl).sum()

        if pos_after < body_range[0]:
            reward = 0.0
        elif pos_after > body_range[1]:
            reward = 0.0
        else:
            reward = 1.0 - quad_ctrl_cost

        # -----------------------------
        # Global action penalty
        # -----------------------------
        reward -= 0.5 * np.sum(np.square(action))

        # -----------------------------
        # Leg-specific penalties
        # -----------------------------
        left_leg_idx = np.arange(0, 6)
        right_leg_idx = np.arange(6, 12)

        reward -= 1.0 * np.sum(np.square(action[left_leg_idx]))
        reward -= 1.0 * np.sum(np.square(action[right_leg_idx]))

        # Torque penalty
        left_leg_torque = np.sum(np.abs(self.data.actuator_force[left_leg_idx]))
        right_leg_torque = np.sum(np.abs(self.data.actuator_force[right_leg_idx]))
        reward -= 0.002 * (left_leg_torque + right_leg_torque)

        # Asymmetry penalty
        reward -= 0.1 * np.sum(np.square(action[left_leg_idx] - action[right_leg_idx]))

        # -----------------------------
        # COM velocity penalty
        # -----------------------------
        com_vel = np.linalg.norm(self.data.cvel[self.torso_body_id])
        reward -= 0.1 * com_vel

        # -----------------------------
        # Action smoothness
        # -----------------------------
        reward -= 0.4 * np.sum(np.square(action - self.prev_action))
        self.prev_action = action.copy()

        # -----------------------------
        # FOOT CONTACT PENALTY
        # -----------------------------
        left_contact = self.estimate_foot_contact(
            self.left_foot_body_id,
            self.left_ankle_pitch_id,
            self.left_ankle_roll_id
        )

        right_contact = self.estimate_foot_contact(
            self.right_foot_body_id,
            self.right_ankle_pitch_id,
            self.right_ankle_roll_id
        )

        contact_score = int(left_contact) + int(right_contact)

        if contact_score == 2:
            foot_penalty = 0.0
        elif contact_score == 1:
            foot_penalty = 0.3
        else:
            foot_penalty = 1.5

        reward -= foot_penalty

        # -----------------------------
        # POSTURE STABILITY (pitch/roll)
        # -----------------------------
        imu_quat = self.data.sensordata[
            self.imu_quat_sensor_id : self.imu_quat_sensor_id + 4
        ]
        pitch, roll = self.quat_to_euler(imu_quat)


        posture_penalty = abs(pitch) + abs(roll)
        reward -= 1.0 * posture_penalty

        # -----------------------------
        # OPTIONAL: stance stability
        # -----------------------------
        if self.use_stance_stability:
            com_x, _ = mass_center(self.model, self.data)
            left_x = self.data.xpos[self.left_foot_body_id][0]
            right_x = self.data.xpos[self.right_foot_body_id][0]
            support_center = 0.5 * (left_x + right_x)
            reward -= 0.5 * abs(com_x - support_center)

        terminated = (not self.is_healthy) if self._terminate_when_unhealthy else False
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {}

    # --------------------------------------------------
    def _get_obs(self):
        return np.concatenate([self.data.qpos.flat.copy(), self.data.qvel.flat.copy()])

    # --------------------------------------------------
    def reset_model(self):
        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        qpos = self.init_qpos + self.np_random.uniform(low=noise_low, high=noise_high, size=self.model.nq)
        qvel = self.init_qvel + self.np_random.uniform(low=noise_low, high=noise_high, size=self.model.nv)

        self.set_state(qpos, qvel)
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        return self._get_obs()
