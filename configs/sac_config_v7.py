from skrl.agents.torch.sac import SAC_DEFAULT_CONFIG
from skrl.resources.preprocessors.torch import RunningStandardScaler


def get_config(env):
    cfg = SAC_DEFAULT_CONFIG.copy()

    cfg["rollouts"] = 4096
    cfg["learning_epochs"] = 10
    cfg["mini_batches"] = 256
    cfg["discount_factor"] = 0.99
    cfg["learning_rate"] = 3e-4
    cfg["actor_learning_rate"] = 3e-4
    cfg["critic_learning_rate"] = 3e-4

    cfg["entropy_loss_scale"] = 0.01
    cfg["max_entropy"] = 0.5

    cfg["tau"] = 0.005
    cfg["initial_entropy"] = -1.0

    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space.shape[0]}

    cfg["experiment"] = {
        "directory": "./runs",
        "experiment_name": "Chester_SAC_v7",
        "write_interval": 10000,
        "checkpoint_interval": 10000,
        "store_separately": False,
    }

    return cfg
