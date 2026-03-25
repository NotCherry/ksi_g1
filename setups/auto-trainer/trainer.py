import os
import argparse
from pyfzf.pyfzf import FzfPrompt
import gymnasium as gym
from gymnasium.wrappers import TimeLimit
from gymnasium.envs.registration import EnvSpec
from skrl.memories.torch import RandomMemory
from skrl.trainers.torch import SequentialTrainer
from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO
from torch.utils.tensorboard import SummaryWriter
import importlib
from datetime import datetime

def load_env(env_name):
    module = importlib.import_module(f"envirements.{env_name}")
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

def get_trainer(env_spec, agents, timesteps, max_episode_steps=1000, experiment_name="default"):
    # Create experiment directory
    os.makedirs(f"./runs/{experiment_name}", exist_ok=True)
    
    env_stage = gym.make(env_spec, render_mode="human")
    env_stage = TimeLimit(env_stage, max_episode_steps)
    env_stage = wrap_env(env_stage)
    
    trainer_stage = SequentialTrainer(
        cfg={
            "timesteps": timesteps,
            "checkpoint_interval": 10000,  # Save checkpoint every 10k steps
            "write_interval": 10000,       # Log to TensorBoard every 10k steps
            "experiment": f"./runs/{experiment_name}",
            "experiment_mode": ["train"],
            "checkpoint_mode": "every",    # Save every checkpoint_interval
            "checkpoint_interval": 10000,
            "write_interval": 10000,
        },
        env=env_stage,
        agents=agents
    )
    return trainer_stage

def main(args):
    # Create runs directory
    os.makedirs("./runs", exist_ok=True)
    
    env_spec = EnvSpec(
        id="UnitreeG1StandEnv-v0",
        entry_point=load_env(args.env)
    )
    
    env = gym.make(env_spec, render_mode="human")
    env = wrap_env(env)
    device = env.device
    
    # Load models
    Policy, Value = load_model(args.model)
    models = {
        "policy": Policy(env.observation_space, env.action_space, device),
        "value": Value(env.observation_space, env.action_space, device)
    }
    
    # Memory
    memory = RandomMemory(
        memory_size=2048,
        num_envs=env.num_envs,
        device=device
    )
    
    # Load config
    cfg = load_config(args.conf, env)
    
    # Create agent with TensorBoard logging
    agent = PPO(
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
        
        valid_runs.sort(key=lambda x: os.path.getmtime(os.path.join("./runs", x)), reverse=True)
        run_name = valid_runs[0]
        
    else:
        # Training mode - create new run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"run_{timestamp}_{args.model}_{args.env}"
        print(f"Starting new training run: {run_name}")
        
        if args.load:
            print(f"Loading checkpoint: {args.load}")
            agent.load(args.load)
    
    # Set up TensorBoard writer for all modes
    tb_writer = SummaryWriter(log_dir=f"./runs/{run_name}/tensorboard")
    
    if args.train_mode == 'single':
        # Single training run with full checkpoints and TensorBoard
        trainer = SequentialTrainer(
            cfg={
                "timesteps": 10000000,
                "checkpoint_interval": 10000,  # Every 10k steps
                "write_interval": 10000,       # TensorBoard every 10k steps
                "experiment": f"./runs/{run_name}",
                "experiment_mode": ["train"],
                "checkpoint_mode": "every",
                "summary_freq": 10000,
            },
            env=env,
            agents=agent
        )
        trainer.train()
        
    elif args.train_mode == 'multi':
        # Multi-stage training
        for i in range(4):
            stage_name = f"{run_name}_stage_{i}"
            print(f"Training stage {i+1}/4: {stage_name}")
            
            trainer_stage = get_trainer(
                env_spec, 
                agent, 
                timesteps=100000, 
                max_episode_steps=200 + i*100,
                experiment_name=stage_name
            )
            trainer_stage.train()
    
    else:  # eval modes
        checkpoint = os.path.join("./runs", run_name, "checkpoints", "best_agent.pt")
        if os.path.exists(checkpoint):
            print("Loading:", checkpoint)
            agent.load(checkpoint)
        else:
            # Try to find any recent checkpoint
            checkpoint_dir = os.path.join("./runs", run_name, "checkpoints")
            if os.path.exists(checkpoint_dir):
                checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
                if checkpoints:
                    latest_ckpt = max(checkpoints, key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)))
                    checkpoint = os.path.join(checkpoint_dir, latest_ckpt)
                    print("Loading latest checkpoint:", checkpoint)
                    agent.load(checkpoint)
                else:
                    print("No checkpoints found in", checkpoint_dir)
                    return
        
        trainer = SequentialTrainer(
            cfg={
                "timesteps": 10000,
                "experiment": f"./runs/{run_name}",
                "experiment_mode": ["eval"],
                "summary_freq": 1000,
            },
            env=env,
            agents=agent
        )
        trainer.eval()
    
    tb_writer.close()
    print(f"TensorBoard logs available at: tensorboard --logdir ./runs/{run_name}/tensorboard")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto Trainer for Machine Learning Models")
    parser.add_argument('--train-mode', type=str, default='single', 
                       choices=['single', 'multi'], 
                       help='Training mode: single or multi')
    parser.add_argument('--model', type=str, default='ppo_v1', 
                       help='Model architecture (e.g., ppo_v1)')
    parser.add_argument('--env', type=str, default='g1standv2', 
                       help='Environment (e.g., g1standv2)')
    parser.add_argument('--conf', type=str, default='ppo_config_v1', 
                       help='Configuration file')
    parser.add_argument('--load', type=str, 
                       help='Path to checkpoint for continued training')
    parser.add_argument('--eval', action='store_true', 
                       help='Run evaluation with fzf run selection')
    parser.add_argument('--eval-last', action='store_true', 
                       help='Evaluate the last trained model')
    
    args = parser.parse_args()
    main(args)
