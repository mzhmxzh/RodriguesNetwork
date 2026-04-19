import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.append(os.path.realpath('.'))

import argparse
import torch
from rich.progress import track

from src.utils.config import load_config, set_seed, load_model, load_checkpoint
from src.utils.datasets.fk_dataset import FKDataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, 
        default='leap_hand', choices=['leap_hand'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset_config', type=str, default='test.yaml')
    parser.add_argument('--model_type', type=str, default='RodriguesFK',
        choices=['MLPFK', 'FKMLPFK', 'RodriguesFK'])
    parser.add_argument('--exp_name', type=str, default='exp_1')
    parser.add_argument('--ckpt_iter', type=str, default='50k')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_iters', type=int, default=1000)
    args = parser.parse_args()
    
    set_seed(seed=args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    
    # load model
    model, description = load_model(args.robot_name, args.model_type, args.exp_name)
    model = model.to(device)
    print(description)
    
    # load checkpoint
    checkpoint_path, checkpoint = load_checkpoint(
        args.robot_name, args.model_type, args.exp_name, args.ckpt_iter)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f'model_path: {checkpoint_path}, iter: {checkpoint["iter"]}')
    
    # dataset
    robot_config_path = os.path.join('configs/robots', f'{args.robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    dataset_config_path = os.path.join('configs/datasets/FK', args.robot_name, args.dataset_config)
    dataset_config = load_config(dataset_config_path)
    dataset_config.robot_config = robot_config
    if args.dataset_config.startswith('train_'):
        dataset_config.trainset_path = os.path.join('experiments', args.robot_name, 
            args.model_type, args.exp_name, 'data', 'trainset.pt')
    dataset = FKDataset(config=dataset_config)
    
    # evaluate model
    loss_lists = dict(loss=[], error=[])
    batch_size = args.batch_size
    with torch.no_grad():
        for _ in track(range(args.num_iters), 'evaluating', total=args.num_iters):
            # get data
            root_translation, root_rotation = dataset.sample_root_pose(
                batch_size, device)
            qpos = dataset.sample_qpos(batch_size, device)
            link_poses = dataset.cal_link_poses(root_translation, root_rotation, qpos)
            
            # compute loss
            link_poses_pred = model(root_translation, root_rotation, qpos)
            loss = torch.nn.functional.mse_loss(link_poses_pred, link_poses)
            error = torch.mean(torch.abs(link_poses - link_poses_pred))
            loss_lists['loss'].append(loss.item())
            loss_lists['error'].append(error.item())
    loss_dict = dict()
    for key in loss_lists:
        loss_dict[key] = sum(loss_lists[key]) / len(loss_lists[key])
    loss = loss_dict['loss']
    error = loss_dict['error']
    # print results
    print(f'loss: {loss}')
    print(f'error: {error}')
