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
            **kwargs,
        )

        self._uph_cost_weight = uph_cost_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._impact_cost_weight = impact_cost_weight
        self._impact_cost_range = impact_cost_range
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._reset_noise_scale = reset_noise_scale

        # Initialize MuJoCo model & data FIRST
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space = None,  # pass obs space to parent
            **kwargs,
        )
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(self.model.nq + self.model.nv,), dtype=np.float64)

        num_actuators = self.model.nu  # total actuators (should be 29: 12 legs + 3 waist + 14 arms)
        
        assert num_actuators == 29, f"Expected 29 actuators (12 legs + 3 waist + 14 arms), but got {num_actuators}"

        # Now define real action space (only lower body)
        self.action_space = Box(
            low=-0.4,
            high=0.4,
            shape=(self.model.nu,),  # (12,)
            dtype=np.float32,
        )

        # Optional: override observation space if you want to confirm shape
        
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        print(f"Torso body ID: {self.torso_body_id}")
    # --------------------------------------------------
    def _get_reward(self):
        return 0.6 < self.data.xpos[self.torso_body_id][2] < 1.1

    @property
    def is_healthy(self):
        return self._get_reward()

    # --------------------------------------------------
    def step(self, action):
        self.do_simulation(action, self.frame_skip)
        pos_after = self.data.xpos[self.torso_body_id][2]
        
        body_range = [0.7, 0.9]

        quad_ctrl_cost = self._ctrl_cost_weight * np.square(self.data.ctrl).sum()

        if pos_after < body_range[0]:
            reward = 0  # no reward if below 0.7m
        elif pos_after > body_range[1]:
            reward = 0
        else:
            reward = 1 - quad_ctrl_cost
        print(pos_after)    

        terminated = (not self.is_healthy) if self._terminate_when_unhealthy else False
        truncated = False

        info = {
            "z_height": pos_after,
        }

        if self.render_mode == "human":
            self.render()

        return  self._get_obs(), reward, terminated, truncated, info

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