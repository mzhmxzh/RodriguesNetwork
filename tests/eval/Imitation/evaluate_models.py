import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.append(os.path.realpath('.'))

import argparse
import torch

from src.utils.config import load_config, set_seed, load_model, load_checkpoint
from src.utils.datasets.imitation_env import make_eval_envs, evaluate


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, 
        default='franka', choices=['franka'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--env_id', type=str, default='PickCube-v1', 
        choices=['PushCube-v1', 'PickCube-v1', 'StackCube-v1', 'PegInsertionSide-v1', 'PlugCharger-v1'])
    parser.add_argument('--model_type', type=str, default='RodriguesImitation',
        choices=['UNetImitation', 'TrImitation', 'RodriguesImitation'])
    parser.add_argument('--exp_name', type=str, default='exp_1')
    parser.add_argument('--ckpt_iter', type=str, default='final')
    parser.add_argument('--capture_video', action='store_true')
    parser.add_argument('--num_eval_envs', type=int, default=10)
    parser.add_argument('--num_eval_episodes', type=int, default=100)
    parser.add_argument('--sim_backend', type=str, default='cpu', choices=['cpu'])
    args = parser.parse_args()
    
    set_seed(seed=args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    
    # robot model
    robot_config_path = os.path.join('configs/robots', f'{args.robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    
    # dataset
    dataset_config_path = os.path.join('configs/datasets/Imitation', f'{args.env_id}.yaml')
    dataset_config = load_config(dataset_config_path)
    
    # env setup
    exp_path = os.path.join('experiments', robot_config.robot_name, args.model_type, args.exp_name)
    env_kwargs = dict(control_mode=dataset_config.control_mode, reward_mode="sparse", obs_mode="state", render_mode="rgb_array")
    if dataset_config.max_episode_steps is not None:
        env_kwargs["max_episode_steps"] = dataset_config.max_episode_steps
    other_kwargs = dict(obs_horizon=dataset_config.obs_horizon)
    envs = make_eval_envs(args.env_id, args.num_eval_envs, args.sim_backend, env_kwargs, other_kwargs, video_dir=f'{exp_path}/eval_videos' if args.capture_video else None)
    
    # load model
    model, description = load_model(args.robot_name, args.model_type, args.exp_name, env=envs)
    model = model.to(device)
    print(description)
    
    # load checkpoint
    checkpoint_path, checkpoint = load_checkpoint(
        args.robot_name, args.model_type, args.exp_name, args.ckpt_iter)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f'model_path: {checkpoint_path}, iter: {checkpoint["iter"]}')
    
    # evaluate model
    eval_metrics = evaluate(args.num_eval_episodes, model, envs, device, args.sim_backend)

    # print results
    for k in eval_metrics.keys():
        print(f"{k}: {eval_metrics[k].mean():.2f}")
    
    print('\n')
