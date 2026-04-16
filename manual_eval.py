#!/usr/bin/env python3
import argparse
import os
import numpy as np
import importlib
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


def manual_eval(env, agent, num_episodes=5, max_steps=1000, render=True):
    """Manual evaluation with detailed metrics"""
    results = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        total_reward = 0
        standing_steps = 0
        heights = []
        pitches = []
        rolls = []

        print(f"\n=== Episode {ep + 1}/{num_episodes} ===")

        for step in range(max_steps):
            if render:
                env.render()

            action, _ = agent.get_action(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward

            if "standing" in info and info["standing"]:
                standing_steps += 1

            if "torso_height" in info:
                heights.append(info["torso_height"])
            if "pitch" in info:
                pitches.append(info["pitch"])
            if "roll" in info:
                rolls.append(info["roll"])

            if terminated or truncated:
                break

        avg_height = np.mean(heights) if heights else 0
        avg_pitch = np.mean(pitches) if pitches else 0
        avg_roll = np.mean(rolls) if rolls else 0

        results.append(
            {
                "episode": ep + 1,
                "total_reward": total_reward,
                "steps": step + 1,
                "standing_steps": standing_steps,
                "standing_pct": standing_steps / (step + 1) * 100,
                "avg_height": avg_height,
                "avg_pitch": avg_pitch,
                "avg_roll": avg_roll,
            }
        )

        print(f"  Total Reward: {total_reward:.2f}")
        print(f"  Steps: {step + 1}")
        print(
            f"  Standing: {standing_steps}/{step + 1} ({standing_steps / (step + 1) * 100:.1f}%)"
        )
        print(f"  Avg Height: {avg_height:.3f}m")
        print(f"  Avg Pitch: {np.degrees(avg_pitch):.2f} deg")
        print(f"  Avg Roll: {np.degrees(avg_roll):.2f} deg")

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)

    avg_standing = np.mean([r["standing_pct"] for r in results])
    avg_reward = np.mean([r["total_reward"] for r in results])

    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Standing: {avg_standing:.1f}%")

    return results


def main(args):
    selected_gl = configure_mujoco_gl(args.mujoco_gl)
    try:
        from skrl.agents.torch.ppo import PPO
        from skrl.agents.torch.sac import SAC
        from skrl.agents.torch.td3 import TD3
        from skrl.memories.torch import RandomMemory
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

    from skrl.agents.torch.ppo import PPO_DEFAULT_CONFIG
    from skrl.agents.torch.sac import SAC_DEFAULT_CONFIG
    from skrl.agents.torch.td3 import TD3_DEFAULT_CONFIG

    default_configs = {
        "ppo": PPO_DEFAULT_CONFIG,
        "sac": SAC_DEFAULT_CONFIG,
        "td3": TD3_DEFAULT_CONFIG,
    }

    cfg = default_configs.get(args.alg.lower(), PPO_DEFAULT_CONFIG).copy()
    cfg["learning_rate"] = 1e-4

    agent_class = algorithms.get(args.alg.lower())
    agent = agent_class(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        agent.load(args.checkpoint)
    else:
        valid_runs = get_valid_runs()
        if not valid_runs:
            print("No checkpoints found. Use --checkpoint to specify one.")
            return

        valid_runs.sort(
            key=lambda x: os.path.getmtime(os.path.join("./runs", x)), reverse=True
        )
        run_name = valid_runs[0]
        checkpoint = os.path.join("./runs", run_name, "checkpoints", "best_agent.pt")

        if os.path.exists(checkpoint):
            print(f"Loading latest: {checkpoint}")
            agent.load(checkpoint)
        else:
            print(f"No checkpoint in {run_name}")
            return

    print(f"\nRunning manual evaluation for {args.episodes} episodes...")
    manual_eval(
        env, agent, num_episodes=args.episodes, max_steps=args.steps, render=args.render
    )

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Manual evaluation for Unitree G1 standing"
    )
    parser.add_argument(
        "--alg",
        type=str,
        default="ppo",
        choices=["ppo", "sac", "td3"],
        help="Algorithm",
    )
    parser.add_argument(
        "--model", type=str, default="ppo_v1_v6", help="Model architecture"
    )
    parser.add_argument("--env", type=str, default="g1stand_env_v7", help="Environment")
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint")
    parser.add_argument(
        "--episodes", type=int, default=5, help="Number of eval episodes"
    )
    parser.add_argument("--steps", type=int, default=1000, help="Max steps per episode")
    parser.add_argument("--render", action="store_true", help="Render the simulation")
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

    args = parser.parse_args()
    main(args)
