import os
import argparse
import importlib
from datetime import datetime
from runtime import configure_mujoco_gl, select_torch_device, missing_dependency_error


def load_env(env_name):
    module = importlib.import_module(f"environments.{env_name}")
    if env_name.endswith("_v7"):
        EnvClass = module.UnitreeG1StandingEnvV7
    elif env_name.endswith("_v6"):
        EnvClass = module.UnitreeG1StandingEnvV6
    else:
        EnvClass = module.UnitreeG1StandingEnv
    print(f"Loaded environment: {env_name}")
    print(f"{EnvClass.__name__} from {module.__name__}")
    return EnvClass


def load_model(model_name):
    module = importlib.import_module(f"models.{model_name}")
    Policy = module.Policy
    Value = module.Value
    return Policy, Value


def get_valid_runs():
    if not os.path.exists("./runs"):
        return []

    runs = []
    for r in os.listdir("./runs"):
        run_path = os.path.join("./runs", r)
        if not os.path.isdir(run_path):
            continue
        best = os.path.join(run_path, "checkpoints", "best_agent.pt")
        if os.path.exists(best):
            runs.append(r)
    return runs


def load_config(cfg_name, env):
    module = importlib.import_module(f"configs.{cfg_name}")
    return module.get_config(env)


def main(args):
    os.makedirs("./runs", exist_ok=True)
    selected_gl = configure_mujoco_gl(args.mujoco_gl)

    try:
        from skrl.memories.torch import RandomMemory
        from skrl.trainers.torch import SequentialTrainer
        from skrl.agents.torch.ppo import PPO
        from skrl.agents.torch.sac import SAC
        from skrl.agents.torch.td3 import TD3
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as e:
        missing = getattr(e, "name", "dependency")
        raise SystemExit(missing_dependency_error(missing)) from e

    try:
        import gymnasium as gym
        from gymnasium.envs.registration import EnvSpec
        from skrl.envs.wrappers.torch import wrap_env
    except ModuleNotFoundError as e:
        missing = getattr(e, "name", "dependency")
        raise SystemExit(missing_dependency_error(missing)) from e

    algorithms = {
        "ppo": PPO,
        "sac": SAC,
        "td3": TD3,
    }

    env_spec_id = (
        "UnitreeG1StandEnvV7-v0"
        if args.env.endswith("_v7")
        else "UnitreeG1StandEnvV6-v0"
    )
    if args.env.endswith("_v6"):
        env_spec_id = "UnitreeG1StandEnvV6-v0"

    env_spec = EnvSpec(id=env_spec_id, entry_point=load_env(args.env))

    render_mode = "human" if args.render else None
    env = gym.make(env_spec, render_mode=render_mode)
    env = wrap_env(env)
    device = select_torch_device(args.device)
    print(f"MUJOCO_GL={selected_gl}")
    print(f"Torch device: {device}")

    Policy, Value = load_model(args.model)
    models = {
        "policy": Policy(env.observation_space, env.action_space, device),
        "critic_1": Value(env.observation_space, env.action_space, device),
        "critic_2": Value(env.observation_space, env.action_space, device),
    }

    if args.alg in ["sac", "td3"]:
        from copy import deepcopy

        models["target_policy"] = deepcopy(models["policy"])
        models["target_critic_1"] = deepcopy(models["critic_1"])
        models["target_critic_2"] = deepcopy(models["critic_2"])

    memory = RandomMemory(memory_size=2048, num_envs=env.num_envs, device=device)

    cfg = load_config(args.conf, env)

    agent_class = algorithms.get(args.alg.lower())
    if not agent_class:
        print(f"Unknown algorithm: {args.alg}. Using PPO.")
        agent_class = PPO

    agent = agent_class(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    valid_runs = get_valid_runs()

    if args.eval:
        if not valid_runs:
            print("No valid runs with checkpoints found.")
            return

        from pyfzf.pyfzf import FzfPrompt

        fzf = FzfPrompt()
        selected = fzf.prompt(valid_runs)
        if not selected:
            print("No run selected")
            return
        run_name = selected[0]

    elif args.eval_last:
        if not valid_runs:
            print("No valid runs with checkpoints found.")
            return

        valid_runs.sort(
            key=lambda x: os.path.getmtime(os.path.join("./runs", x)), reverse=True
        )
        run_name = valid_runs[0]

    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"run_{timestamp}_{args.alg}_{args.model}_{args.env}"
        print(f"Starting new training run: {run_name}")
        print(f"Algorithm: {args.alg.upper()}")

        cfg["experiment"]["experiment_name"] = run_name

        if args.load:
            print(f"Loading checkpoint: {args.load}")
            agent.load(args.load)

    tb_writer = SummaryWriter(log_dir=f"./runs/{run_name}/tensorboard")

    total_timesteps = args.timesteps if args.timesteps else 2000000

    print(f"Training for {total_timesteps} steps...")

    trainer = SequentialTrainer(
        cfg={
            "timesteps": total_timesteps,
            "checkpoint_interval": 10000,
            "write_interval": 10000,
            "experiment": f"./runs/{run_name}",
            "experiment_mode": ["train"],
            "checkpoint_mode": "every",
            "summary_freq": 10000,
        },
        env=env,
        agents=agent,
    )
    trainer.train()

    tb_writer.close()
    print(f"TensorBoard: tensorboard --logdir ./runs/{run_name}/tensorboard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trainer for Unitree G1 Standing")
    parser.add_argument(
        "--alg",
        type=str,
        default="ppo",
        choices=["ppo", "sac", "td3"],
        help="Algorithm: ppo, sac, or td3",
    )
    parser.add_argument(
        "--model", type=str, default="ppo_v1_v6", help="Model architecture"
    )
    parser.add_argument("--env", type=str, default="g1stand_env_v7", help="Environment")
    parser.add_argument("--conf", type=str, default="ppo_config_v6", help="Config file")
    parser.add_argument("--load", type=str, help="Path to checkpoint")
    parser.add_argument("--eval", action="store_true", help="Run evaluation")
    parser.add_argument("--eval-last", action="store_true", help="Evaluate last model")
    parser.add_argument("--timesteps", type=int, default=None, help="Total steps")
    parser.add_argument("--num-envs", type=int, default=4096, help="Number of envs")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "auto"],
        help="Torch device selection",
    )
    parser.add_argument(
        "--mujoco-gl",
        type=str,
        default="auto",
        choices=["auto", "egl", "glfw", "osmesa"],
        help="MuJoCo OpenGL backend",
    )
    parser.add_argument("--render", action="store_true", help="Render during training")

    args = parser.parse_args()

    main(args)
