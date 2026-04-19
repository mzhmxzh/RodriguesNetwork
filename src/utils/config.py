import os
import sys
import yaml
from os.path import dirname, join
import random
import numpy as np
import torch
from importlib import import_module


class DotDict(dict):
    def __getattr__(self, item):
        if item in self.keys():
            return self[item]
        return None
    
    def __setattr__(self, key, value):
        self[key] = value

def set_param(dic, key, value):
    for k in dic.keys():
        if type(dic[k]) == dict:
            if set_param(dic[k], key, value):
                return True
        if k == key:
            dic[k] = value
            return True

def to_dot_dict(dic):
    for k in dic.keys():
        if type(dic[k]) == dict:
            dic[k] = to_dot_dict(dic[k])
    return DotDict(dic)

def to_dict(args):
    result = dict()
    for k, v in args.items():
        if isinstance(v, dict):
            result[k] = to_dict(v)
        else:
            result[k] = v
    return result

def load_config(yaml_file, args=None, specific_key=None):
    with open(yaml_file, 'r') as f:
        if specific_key is not None:
            dic = yaml.load(f, Loader=yaml.FullLoader)[specific_key]
        else:
            dic = yaml.load(f, Loader=yaml.FullLoader)
    if args is not None:
        for arg_name, arg_value in (args if type(args) == DotDict else vars(args)).items():
            if arg_value is not None:
                found = set_param(dic, arg_name, arg_value)
                if not found:
                    dic[arg_name] = arg_value
    return to_dot_dict(dic)


def ckpt_to_config(ckpt_path):
    config_path = join(dirname(dirname(ckpt_path)), 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return to_dot_dict(config)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def load_model(robot_name, model_type, exp_name, dataset_config=None, env=None):
    robot_config_path = join('experiments', robot_name, model_type, 
        exp_name, 'code/configs/robots', f'{robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    network_config_path = join('experiments', robot_name, model_type, 
        exp_name, 'code/configs/networks', f'{model_type}.yaml')
    network_config = load_config(network_config_path)
    network_config.robot_config = robot_config
    network_config.dataset_config = dataset_config
    network_config.env = env
    module_path = '.'.join([
        'experiments', robot_name, model_type, exp_name, 'code', 
        'src.networks.base'])
    build_model = getattr(import_module(module_path), 'build_model')
    # set import path to experiment code folder: 
    old_path = os.getcwd()
    os.chdir(join('experiments', robot_name, model_type, exp_name, 'code'))
    sys.path.insert(0, os.path.abspath('.'))
    # sys.path.insert(0, os.path.abspath('./rodrigues_transform'))
    model, description = build_model(model_type, network_config)
    # sys.path.pop(0)
    sys.path.pop(0)
    os.chdir(old_path)
    return model, description

def load_checkpoint(robot_name, model_type, exp_name, use_best):
    if type(use_best) == int or type(use_best) == bool:
        checkpoint_path = join('experiments', robot_name, model_type, 
            exp_name, 'checkpoints', 'model_best_test.pt' if use_best else 'model_last.pt')
    elif type(use_best) == str:
        if use_best == 'last':
            checkpoint_path = join('experiments', robot_name, model_type, 
                exp_name, 'checkpoints', 'model_last.pt')
        elif use_best == 'best':
            checkpoint_path = join('experiments', robot_name, model_type, 
                exp_name, 'checkpoints', 'model_best_test.pt')
        elif use_best == 'final':
            checkpoint_path = join('experiments', robot_name, model_type, 
                exp_name, 'checkpoints', 'model_final.pt')
        else:
            checkpoint_path = join('experiments', robot_name, model_type, 
                exp_name, 'checkpoints', f'iter_{use_best}.pt')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    return checkpoint_path, checkpoint
