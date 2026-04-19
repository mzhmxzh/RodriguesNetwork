import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.append(os.path.realpath('.'))

import argparse
import torch
from rich.progress import track

from src.utils.config import load_config, set_seed, load_model, load_checkpoint
from src.utils.robot_model import RobotModel
from src.utils.datasets.motion_dataset import (
    MotionDatasetSaved, 
    compare_qpos_traj, 
    compare_translation,
    compare_rotation,
)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, 
        default='ur5', choices=['ur5'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset_config', type=str, default='test_1e4_seed42.yaml')
    parser.add_argument('--model_type', type=str, default='RodriguesMotion',
        choices=['MLPMotion', 'GCNMotion', 'BoTMotion', 'TrMotion', 'RodriguesMotion'])  
    parser.add_argument('--exp_name', type=str, default='exp_1')
    parser.add_argument('--ckpt_iter', type=str, default='100k')
    parser.add_argument('--batch_size', type=int, default=1000)
    args = parser.parse_args()
    
    set_seed(seed=args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    
    # robot model
    robot_config_path = os.path.join('configs/robots', f'{args.robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    robot_model = RobotModel(config=robot_config)
    
    # dataset
    dataset_config_path = os.path.join('configs/datasets/Motion', args.robot_name, args.dataset_config)
    dataset_config = load_config(dataset_config_path)
    dataset_config.robot_config = robot_config
    dataset = MotionDatasetSaved(config=dataset_config)
    dataloader = dataset.get_iterator(args.batch_size)
    
    # load model
    model, description = load_model(args.robot_name, args.model_type, args.exp_name, dataset_config)
    model = model.to(device)
    print(description)
    
    # load checkpoint
    checkpoint_path, checkpoint = load_checkpoint(
        args.robot_name, args.model_type, args.exp_name, args.ckpt_iter)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f'model_path: {checkpoint_path}, iter: {checkpoint["iter"]}')
    
    # evaluate model
    metric_lists = dict(
        mse=[],
        error_qpos_traj=[],
        error_ee_trans=[],
        error_ee_rot=[],
    )
    with torch.no_grad():
        for qpos_traj in track(dataloader, 'evaluating', total=len(dataset) // args.batch_size):
            # get data
            qpos_traj = qpos_traj.to(device)
            qpos_traj_obs = qpos_traj[:, :dataset.num_frames_obs]
            qpos_traj_gt = qpos_traj[:, dataset.num_frames_obs:]
            # compute metrics
            qpos_traj_pred = model(qpos_traj_obs)
            mse = (qpos_traj_pred - qpos_traj_gt).pow(2).mean(dim=(1, 2))
            error_qpos_traj = compare_qpos_traj(qpos_traj_pred, qpos_traj_gt)
            ee_translation_pred, ee_rotation_pred = dataset.cal_end_effector_pose(
                qpos_traj_pred[:, -1])
            ee_translation_gt, ee_rotation_gt = dataset.cal_end_effector_pose(
                qpos_traj_gt[:, -1])
            error_ee_trans = compare_translation(ee_translation_pred, ee_translation_gt)
            error_ee_rot = compare_rotation(ee_rotation_pred, ee_rotation_gt)
            # log metrics
            metric_dict = dict(
                mse=mse.mean(), 
                error_qpos_traj=error_qpos_traj.mean(),
                error_ee_trans=error_ee_trans.mean(),
                error_ee_rot=error_ee_rot.mean(),
            )
            for key in metric_lists:
                metric_lists[key].append(metric_dict[key].item())
    
    # average metrics
    average_metrics = dict()
    for key in metric_lists:
        average_metrics[key] = sum(metric_lists[key]) / len(metric_lists[key])
    
    # print results
    print('average metrics:')
    for key in average_metrics:
        print(f'{key:20}: {average_metrics[key]:.10f}')
    print('done')
