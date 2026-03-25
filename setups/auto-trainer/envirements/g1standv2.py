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
        ctrl_cost_weight=0.001,
        reset_noise_scale=0.1,
        terminate_when_unhealthy=True,
        survival_scale=0.002,   # <---- NEW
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

        self.ctrl_low = self.model.actuator_ctrlrange[:,0]
        self.ctrl_high = self.model.actuator_ctrlrange[:,1]

        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.left_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        self.imu_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")

        obs_dim = self.model.nq + self.model.nv + 29 + 3

        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.prev_action = np.zeros(29, dtype=np.float32)


    def quat_to_euler(self, q):

        w,x,y,z = q

        roll = np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch = np.arcsin(2*(w*y-z*x))

        return pitch,roll


    def step(self, action):

        self.episode_step += 1   # <---- NEW

        scaled = self.ctrl_low + (action+1)*0.5*(self.ctrl_high-self.ctrl_low)

        self.do_simulation(scaled, self.frame_skip)

        torso_height = self.data.xpos[self.torso_body_id][2]

        imu = self.data.sensordata[self.imu_sensor_id:self.imu_sensor_id+4]

        pitch,roll = self.quat_to_euler(imu)

        reward = 1.0

        height_target = 0.78
        reward -= 2.0 * abs(torso_height-height_target)

        reward -= 0.5*(abs(pitch)+abs(roll))

        ctrl_cost = self.ctrl_cost_weight*np.square(action).sum()
        reward -= ctrl_cost

        smooth_penalty = 0.01*np.square(action-self.prev_action).sum()
        reward -= smooth_penalty

        # ---- Survival reward ----
        survival_reward = self.survival_scale * self.episode_step
        reward += survival_reward

        self.prev_action = action.copy()

        terminated = False

        if self.terminate_when_unhealthy:

            if torso_height < 0.55:
                terminated = True

            if abs(pitch) > 0.8:
                terminated = True

            if abs(roll) > 0.8:
                terminated = True

        truncated = False

        return self._get_obs(), reward, terminated, truncated, {}


    def _get_obs(self):

        qpos = self.data.qpos.flat.copy()
        qvel = self.data.qvel.flat.copy()

        imu = self.data.sensordata[self.imu_sensor_id:self.imu_sensor_id+4]

        return np.concatenate([
            qpos,
            qvel,
            self.prev_action,
            imu[:3]
        ]).astype(np.float32)


    def reset_model(self):

        noise_low = -self.reset_noise_scale
        noise_high = self.reset_noise_scale

        qpos = self.init_qpos + self.np_random.uniform(noise_low,noise_high,self.model.nq)
        qvel = self.init_qvel + self.np_random.uniform(noise_low,noise_high,self.model.nv)

        self.set_state(qpos,qvel)

        self.prev_action[:] = 0
        self.episode_step = 0   # <---- RESET

        return self._get_obs()