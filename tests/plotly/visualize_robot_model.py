import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.realpath('.'))

import argparse
import torch
import plotly.graph_objects as go

from src.utils.config import load_config
from src.utils.robot_model import RobotModel


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, 
        default='ur5', choices=['leap_hand', 'ur5'])
    parser.add_argument('--mesh_type', type=str,
        default='collision', choices=['visual', 'collision'])
    args = parser.parse_args()
    
    # robot model
    robot_config_path = os.path.join('configs/robots', f'{args.robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    robot_model = RobotModel(config=robot_config)
    
    # forward kinematics
    global_translation = torch.tensor([0, 0, 0], dtype=torch.float32)
    global_rotation = torch.eye(3, dtype=torch.float32)
    qpos_dict = { joint: torch.zeros([1], dtype=torch.float32) 
        for joint in robot_model.joint_names }
    local_translations, local_rotations = robot_model.forward_kinematics(qpos_dict=qpos_dict)
    
    # visualize robot model
    robot_plotly = robot_model.get_plotly_data(
        global_translation=global_translation,
        global_rotation=global_rotation,
        local_translations={ link: translation[0] for link, translation in local_translations.items() }, 
        local_rotations={ link: rotation[0] for link, rotation in local_rotations.items() },
        mesh_type=args.mesh_type, 
        color='lightblue', 
        opacity=1.)
    fig = go.Figure(data=robot_plotly)
    fig.update_layout(scene_aspectmode='data')
    fig.show()
