import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.realpath('.'))

import argparse
import torch
from tqdm import tqdm

from src.utils.config import load_config, set_seed
from src.utils.robot_model import RobotModel
from src.utils.datasets.motion_dataset import MotionDataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, 
        default='ur5', choices=['ur5'])
    parser.add_argument('--mesh_type', type=str,
        default='visual', choices=['visual', 'collision'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--dataset_config', type=str, default='train_accel.yaml')
    parser.add_argument('--num_traj', type=int, default=10000)
    parser.add_argument('--filename', type=str, default='test_accel_1e4.pt')
    args = parser.parse_args()
    
    save_path = os.path.join('data', 'Motion', args.robot_name, args.filename)
    assert not os.path.exists(save_path), f"{save_path} already exists."
    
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
    dataset = MotionDataset(config=dataset_config)
    
    # get data
    qpos_traj_all = []
    num_traj = 0
    progress_bar = tqdm(total=args.num_traj)
    while num_traj < args.num_traj:
        qpos_traj, success = dataset.sample_motion(args.batch_size, device)
        num_traj += success.sum().item()
        qpos_traj_all.append(qpos_traj[success])
        progress_bar.update(success.sum().item())
    progress_bar.close()
    qpos_traj = torch.cat(qpos_traj_all, dim=0)
    qpos_traj = qpos_traj[:args.num_traj]
    qpos_traj_dict = { joint: qpos_traj[:, :, index]
        for index, joint in enumerate(robot_config.joint_names) }
    
    # save data
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(qpos_traj_dict, save_path)
    print(f"Saved to {save_path}")
