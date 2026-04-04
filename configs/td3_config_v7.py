from skrl.agents.torch.td3 import TD3_DEFAULT_CONFIG
from skrl.resources.preprocessors.torch import RunningStandardScaler


def get_config(env):
    cfg = TD3_DEFAULT_CONFIG.copy()

    cfg["rollouts"] = 4096
    cfg["learning_epochs"] = 10
    cfg["mini_batches"] = 256
    cfg["discount_factor"] = 0.99
    cfg["learning_rate"] = 3e-4
    cfg["actor_learning_rate"] = 3e-4
    cfg["critic_learning_rate"] = 3e-4

    cfg["tau"] = 0.005
    cfg["policy_noise"] = 0.2
    cfg["noise_clip"] = 0.5
    cfg["policy_update_freq"] = 2

    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space.shape[0]}

    cfg["experiment"] = {
        "directory": "./runs",
        "experiment_name": "Chester_TD3_v7",
        "write_interval": 10000,
        "checkpoint_interval": 10000,
        "store_separately": False,
    }

    return cfg
