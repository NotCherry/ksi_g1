from skrl.agents.torch.ppo import PPO_DEFAULT_CONFIG
from skrl.resources.preprocessors.torch import RunningStandardScaler

def get_config(env):
    cfg = PPO_DEFAULT_CONFIG.copy()
    cfg["rollouts"] = 4096
    cfg["learning_epochs"] = 8
    cfg["mini_batches"] = 32
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95
    cfg["learning_rate"] = 1e-4
    cfg["entropy_loss_scale"] = 0.01
    cfg["clip_predicted_values"] = True
    cfg["kl_threshold"] = 0.02

    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {
        "size": env.observation_space.shape[0]
    }

    # cfg["value_preprocessor"] = RunningStandardScaler
    # cfg["value_preprocessor_kwargs"] = {
    #     "size": 1
    # }

    return cfg