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
from src.utils.datasets.fk_dataset import FKDataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, 
        default='leap_hand', choices=['leap_hand'])
    parser.add_argument('--mesh_type', type=str,
        default='visual', choices=['visual', 'collision'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--dataset_config', type=str, default='fixed_root.yaml')
    args = parser.parse_args()
    
    set_seed(seed=args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    
    # robot model
    robot_config_path = os.path.join('configs/robots', f'{args.robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    robot_model = RobotModel(config=robot_config)
    
    # dataset
    dataset_config_path = os.path.join('configs/datasets/FK', args.robot_name, args.dataset_config)
    dataset_config = load_config(dataset_config_path)
    dataset_config.robot_config = robot_config
    dataset = FKDataset(config=dataset_config)
    
    # get data
    root_translation, root_rotation = dataset.sample_root_pose(1, device)
    qpos = dataset.sample_qpos(1, device)
    link_poses = dataset.cal_link_poses(root_translation, root_rotation, qpos)
    
    # forward kinematics
    qpos_dict = { joint: qpos[:, index]
        for index, joint in enumerate(robot_config.joint_names) }
    local_translations, local_rotations = robot_model.forward_kinematics(qpos_dict=qpos_dict)
    
    # visualize robot model
    global_translation = root_translation[0].cpu().numpy()
    global_rotation = root_rotation[0].cpu().numpy()
    robot_plotly = robot_model.get_plotly_data(
        global_translation=global_translation,
        global_rotation=global_rotation,
        local_translations={ link: translation[0].cpu().numpy() for link, translation in local_translations.items() }, 
        local_rotations={ link: rotation[0].cpu().numpy() for link, rotation in local_rotations.items() },
        mesh_type=args.mesh_type, 
        color='lightblue', 
        opacity=0.5)
    
    # visualize links
    links_plotly = robot_model.get_plotly_data(
        global_translation=np.array([0, 0, 0], dtype=np.float32),
        global_rotation=np.eye(3, dtype=np.float32),
        local_translations={ link: link_poses[0, index * 12: index * 12 + 3].cpu().numpy() 
                            for index, link in enumerate(robot_config.link_names) },
        local_rotations={ link: link_poses[0, index * 12 + 3: index * 12 + 12].reshape(3, 3).cpu().numpy() 
                         for index, link in enumerate(robot_config.link_names) },
        mesh_type=args.mesh_type,
        color='lightgreen',
        opacity=0.5)
    
    # figure
    plotly_data = robot_plotly + links_plotly
    fig = go.Figure(data=plotly_data)
    fig.show()
