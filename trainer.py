import os
import argparse
import gymnasium as gym
from gymnasium.wrappers import TimeLimit
from gymnasium.vector import SyncVectorEnv
from gymnasium.envs.registration import EnvSpec
from skrl.memories.torch import RandomMemory
from skrl.trainers.torch import SequentialTrainer
from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO
from skrl.agents.torch.sac import SAC
from skrl.agents.torch.td3 import TD3
from torch.utils.tensorboard import SummaryWriter
# TimeLimit imported above; duplicate removed
import importlib
from datetime import datetime


ALGORITHMS = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
}


def load_env(env_name):
    module = importlib.import_module(f"environments.{env_name}")

    # derive class name from env suffix, e.g. 'g1stand_env_v100' -> 'UnitreeG1StandingEnvV100'
    suffix = env_name.split("_")[-1] if "_" in env_name else ""
    class_name = f"UnitreeG1StandingEnv{suffix.upper()}" if suffix else "UnitreeG1StandingEnv"

    EnvClass = getattr(module, class_name, None)
    if EnvClass is None:
        EnvClass = getattr(module, "UnitreeG1StandingEnv", None)
    if EnvClass is None:
        raise AttributeError(f"No suitable environment class found in module environments.{env_name}")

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
        checkpoints_dir = os.path.join(run_path, "checkpoints")
        if not os.path.isdir(checkpoints_dir):
            continue
        checkpoints = [f for f in os.listdir(checkpoints_dir) if f.startswith("agent_")]
        if checkpoints:
            runs.append(r)
    return runs


def find_latest_checkpoint(run_name):
    run_path = os.path.join("./runs", run_name, "checkpoints")
    if not os.path.exists(run_path):
        return None

    checkpoints = []
    for f in os.listdir(run_path):
        if f.startswith("agent_") and f.endswith(".pt"):
            try:
                step = int(f.replace("agent_", "").replace(".pt", ""))
                checkpoints.append((step, f))
            except ValueError:
                continue

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda x: x[0], reverse=True)
    return os.path.join(run_path, checkpoints[0][1])


def load_config(cfg_name, env):
    module = importlib.import_module(f"configs.{cfg_name}")
    return module.get_config(env)


def main(args):
    os.makedirs("./runs", exist_ok=True)

    # build env_spec id from env name suffix (supports _v100, _v17, etc.)
    parts = args.env.split("_")
    suffix = parts[-1] if len(parts) > 1 and parts[-1].startswith("v") else ""
    if suffix:
        env_spec_id = f"UnitreeG1StandEnv{suffix.upper()}-v0"
    else:
        env_spec_id = "UnitreeG1StandEnv-v0"

    env_spec = EnvSpec(id=env_spec_id, entry_point=load_env(args.env))

    # Create a vectorized set of headless environments (SyncVectorEnv)
    EnvClass = load_env(args.env)

    def make_thunk(i):
        def _thunk():
            # create headless envs that support render calls by returning frames
            e = EnvClass(render_mode="rgb_array")
            return TimeLimit(e, max_episode_steps=args.time_limit)

        return _thunk

    num_envs = args.num_envs
    env = SyncVectorEnv([make_thunk(i) for i in range(num_envs)])
    env = wrap_env(env)
    # disable rendering during training to avoid per-step frame overhead
    env.render = lambda *a, **kw: None
    device = env.device

    Policy, Value = load_model(args.model)

    if args.alg == "ppo":
        models = {
            "policy": Policy(env.observation_space, env.action_space, device),
            "value": Value(env.observation_space, env.action_space, device),
        }
    else:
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

    agent_class = ALGORITHMS.get(args.alg.lower())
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

    elif args.resume:
        if not os.path.exists(os.path.join("./runs", args.resume)):
            print(f"Run '{args.resume}' not found in ./runs/")
            return
        checkpoint = find_latest_checkpoint(args.resume)
        if not checkpoint:
            print(f"No checkpoints found in run '{args.resume}'")
            return
        print(f"Resuming from run: {args.resume}")
        print(f"Loading checkpoint: {checkpoint}")

        if args.run_name:
            run_name = args.run_name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{args.resume}_{timestamp}"

        print(f"New run name: {run_name}")
        print(f"Algorithm: {args.alg.upper()}")
        cfg["experiment"]["experiment_name"] = run_name
        agent.load(checkpoint)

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

    checkpoint_interval = cfg["experiment"].get("checkpoint_interval", 10000)
    write_interval = cfg["experiment"].get("write_interval", 10000)

    trainer = SequentialTrainer(
        cfg={
            "timesteps": total_timesteps,
            "checkpoint_interval": checkpoint_interval,
            "write_interval": write_interval,
            "experiment": f"./runs/{run_name}",
            "experiment_mode": ["train"],
            "checkpoint_mode": "every",
            "summary_freq": write_interval,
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
    parser.add_argument(
        "--resume", type=str, help="Resume from a previous run (run folder name)"
    )
    parser.add_argument(
        "--run-name", type=str, help="Custom name for new run (used with --resume)"
    )
    parser.add_argument("--eval", action="store_true", help="Run evaluation")
    parser.add_argument("--eval-last", action="store_true", help="Evaluate last model")
    parser.add_argument("--timesteps", type=int, default=None, help="Total steps")
    parser.add_argument("--num-envs", type=int, default=3, help="Number of envs")
    parser.add_argument("--time-limit", type=int, default=100, help="Max episode steps (TimeLimit)")

    args = parser.parse_args()
    main(args)
