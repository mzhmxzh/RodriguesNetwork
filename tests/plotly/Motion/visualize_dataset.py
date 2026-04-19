import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.append(os.path.realpath('.'))

import argparse
import numpy as np
import torch
import plotly.graph_objects as go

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
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--dataset_config', type=str, default='train_sigmoid.yaml')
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
    dataset = MotionDataset(config=dataset_config)
    
    # get data
    qpos_traj, success = dataset.sample_motion(args.batch_size, device)
    print(f"Success: {success.sum().item()} / {args.batch_size}")
    if success.sum().item() == 0:
        print("No successful inverse kinematics solution found.")
        exit()
    
    # forward kinematics
    qpos_dict = { joint: qpos_traj[:, :, index].reshape(-1)
        for index, joint in enumerate(robot_config.joint_names) }
    local_translations, local_rotations = robot_model.forward_kinematics(qpos_dict=qpos_dict)
    local_translations_traj = { joint: local_translation.reshape(args.batch_size, -1, 3)
        for joint, local_translation in local_translations.items() }
    local_rotations_traj = { joint: local_rotation.reshape(args.batch_size, -1, 3, 3)
        for joint, local_rotation in local_rotations.items() }
    
    plotly_data = []
    
    # visualize robot model
    color_start = np.array([173, 216, 230], dtype=np.float32) / 255
    color_end = np.array([144, 238, 144], dtype=np.float32) / 255
    sample_index = success.nonzero(as_tuple=True)[0][0]
    global_translation = np.array([0, 0, 0], dtype=np.float32)
    global_rotation = np.eye(3, dtype=np.float32)
    for i in range(dataset_config.num_frames):
        color = (1 - i / (dataset_config.num_frames - 1)) * color_start + \
            (i / (dataset_config.num_frames - 1)) * color_end
        color_string = f'rgb({color[0] * 255:.0f}, {color[1] * 255:.0f}, {color[2] * 255:.0f})'
        robot_plotly = robot_model.get_plotly_data(
            global_translation=global_translation,
            global_rotation=global_rotation,
            local_translations={ link: translation[0, i].cpu().numpy() 
                for link, translation in local_translations_traj.items() }, 
            local_rotations={ link: rotation[0, i].cpu().numpy() 
                for link, rotation in local_rotations_traj.items() },
            mesh_type=args.mesh_type, 
            color=color_string, 
            opacity=1.)
        plotly_data += robot_plotly
    
    # figure
    fig = go.Figure(data=plotly_data)
    fig.show()