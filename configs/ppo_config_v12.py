from skrl.agents.torch.ppo import PPO_DEFAULT_CONFIG
from skrl.resources.preprocessors.torch import RunningStandardScaler


def get_config(env):
    cfg = PPO_DEFAULT_CONFIG.copy()
    cfg["rollouts"] = 4096
    cfg["learning_epochs"] = 10
    cfg["mini_batches"] = 32
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95
    cfg["learning_rate"] = 3e-4
    cfg["entropy_loss_scale"] = 0.01
    cfg["clip_predicted_values"] = True
    cfg["clip_range"] = 0.2
    cfg["kl_threshold"] = 0.015
    cfg["grad_norm_clip"] = 0.5

    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space.shape[0]}

    cfg["experiment"] = {
        "directory": "./runs",
        "experiment_name": "G1_PPO_v12_curriculum_v2",
        "write_interval": 10000,
        "checkpoint_interval": 100000,
        "store_separately": False,
    }

    return cfg
