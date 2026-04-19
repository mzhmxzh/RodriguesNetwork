import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.realpath('.'))

import argparse
import random
import numpy as np
import torch

from src.utils.config import load_config, set_seed
from src.utils.trainers.motion_trainer import MotionTrainer as Trainer


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # experiment parameters
    parser.add_argument('--entity', type=str, required=True)
    parser.add_argument('--robot_name', type=str, 
        default='ur5', choices=['ur5'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--exp_name', type=str, default='exp_tmp')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--model_type', type=str, default='MLPMotion',
        choices=['MLPMotion', 'GCNMotion', 'BoTMotion', 'TrMotion', 'RodriguesMotion'])  
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--profile', action='store_true')
    # config files
    parser.add_argument('--training_config',
        type=str, default='configs/training/default.yaml')
    parser.add_argument('--trainset_config', 
        type=str, default='train_saved.yaml')
    parser.add_argument('--testset_config', 
        type=str, default='test_saved.yaml')
    
    args = parser.parse_args()
    
    # confirm overwrite
    experiment_name = f'{args.robot_name}/{args.model_type}/{args.exp_name}'
    if os.path.exists(f'experiments/{experiment_name}'):
        if args.overwrite:
            print(f'Overwriting experiment {experiment_name}')
            if not args.exp_name == 'exp_tmp':
                input('Press Enter to continue...')
        else:
            raise ValueError(f'Experiment {experiment_name} exists')
    
    device = torch.device(f'cuda:{args.gpu}')
    
    # load configs
    robot_config_path = os.path.join('configs/robots', f'{args.robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    training_config_path = os.path.join('configs/training', args.training_config)
    training_config = load_config(training_config_path)
    trainset_config_path = os.path.join('configs/datasets/Motion', args.robot_name, args.trainset_config)
    trainset_config = load_config(trainset_config_path)
    testset_config_path = os.path.join('configs/datasets/Motion', args.robot_name, args.testset_config)
    testset_config = load_config(testset_config_path)
    network_config = load_config(f'configs/networks/{args.model_type}.yaml')
    
    # set random seed
    set_seed(seed=args.seed)
    
    # trainer
    trainer = Trainer(
        project_name='Motion',
        entity=args.entity,
        config=training_config,
        device=device,
        robot_config=robot_config, 
        trainset_config=trainset_config,
        testset_config=testset_config,
        network_config=network_config,
        exp_name=args.exp_name,
        model_type=args.model_type,
        model_path=args.model_path,
        overwrite=args.overwrite,
        resume=args.resume,
        profile=args.profile,
    )
    trainer.train()
