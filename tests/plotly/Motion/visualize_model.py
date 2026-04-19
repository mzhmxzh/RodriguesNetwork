import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.append(os.path.realpath('.'))

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import plotly.graph_objects as go

from src.utils.config import load_config, set_seed, load_model, load_checkpoint
from src.utils.util import proper_svd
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
    parser.add_argument('--mesh_type', type=str,
        default='visual', choices=['visual', 'collision'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--dataset_config', type=str, default='test_1e3.yaml')
    parser.add_argument('--model_type', type=str, default='RodriguesMotion',
        choices=['MLPMotion', 'RodriguesMotion'])
    parser.add_argument('--exp_name', type=str, default='exp_1_24M_1e4')
    parser.add_argument('--use_best', type=str, default='best')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--show_obs', type=int, default=0)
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
    
    # get data
    qpos_traj = dataset.sample_motion(args.batch_size, device)
    qpos_traj_obs = qpos_traj[:, :dataset.num_frames_obs]
    qpos_traj_gt = qpos_traj[:, dataset.num_frames_obs:]
    
    # load model
    model, description = load_model(args.robot_name, args.model_type, args.exp_name, dataset_config)
    model = model.to(device)
    print(description)
    
    # load checkpoint
    checkpoint_path, checkpoint = load_checkpoint(
        args.robot_name, args.model_type, args.exp_name, args.use_best)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f'model_path: {checkpoint_path}, iter: {checkpoint["iter"]}')
    
    # model prediction
    with torch.no_grad():
        qpos_traj_pred = model(qpos_traj_obs)
    loss = (qpos_traj_pred - qpos_traj_gt).pow(2).mean(dim=(1, 2))
    error_qpos_traj = compare_qpos_traj(qpos_traj_pred, qpos_traj_gt)
    ee_translation_pred, ee_rotation_pred = dataset.cal_end_effector_pose(
        qpos_traj_pred[:, -1])
    ee_translation_gt, ee_rotation_gt = dataset.cal_end_effector_pose(
        qpos_traj_gt[:, -1])
    error_ee_trans = compare_translation(ee_translation_pred, ee_translation_gt)
    error_ee_rot = compare_rotation(ee_rotation_pred, ee_rotation_gt)
    
    # forward kinematics
    qpos_dict = { joint: qpos_traj[:, :, index].reshape(-1)
        for index, joint in enumerate(robot_config.joint_names) }
    local_translations, local_rotations = robot_model.forward_kinematics(qpos_dict=qpos_dict)
    local_translations_traj = { joint: local_translation.reshape(args.batch_size, -1, 3)
        for joint, local_translation in local_translations.items() }
    local_rotations_traj = { joint: local_rotation.reshape(args.batch_size, -1, 3, 3)
        for joint, local_rotation in local_rotations.items() }
    
    plotly_data = []
    
    # visualize gt
    color_start = np.array([173, 216, 230], dtype=np.float32) / 255
    color_end = np.array([144, 238, 144], dtype=np.float32) / 255
    sample_index = 0
    global_translation = np.array([0, 0, 0], dtype=np.float32)
    global_rotation = np.eye(3, dtype=np.float32)
    for i in range(dataset.num_frames) if args.show_obs else range(dataset.num_frames_obs, dataset.num_frames):
        if args.show_obs:
            color = (1 - i / (dataset.num_frames - 1)) * color_start + \
                (i / (dataset.num_frames - 1)) * color_end
        else:
            color = (1 - (i - dataset.num_frames_obs) / (dataset.num_frames_pred - 1)) * color_start + \
                ((i - dataset.num_frames_obs) / (dataset.num_frames_pred - 1)) * color_end
        color_string = f'rgb({color[0] * 255:.0f}, {color[1] * 255:.0f}, {color[2] * 255:.0f})'
        robot_plotly = robot_model.get_plotly_data(
            global_translation=global_translation,
            global_rotation=global_rotation,
            local_translations={ link: translation[sample_index, i].cpu().numpy() 
                for link, translation in local_translations_traj.items() }, 
            local_rotations={ link: rotation[sample_index, i].cpu().numpy() 
                for link, rotation in local_rotations_traj.items() },
            mesh_type=args.mesh_type, 
            color=color_string, 
            opacity=0.5)
        plotly_data += robot_plotly
    
    # visualize prediction
    qpos_dict_pred = { joint: qpos_traj_pred[:, :, index].reshape(-1)
        for index, joint in enumerate(robot_config.joint_names) }
    local_translations_pred, local_rotations_pred = robot_model.forward_kinematics(
        qpos_dict=qpos_dict_pred)
    local_translations_traj_pred = { joint: local_translation.reshape(args.batch_size, -1, 3)
        for joint, local_translation in local_translations_pred.items() }
    local_rotations_traj_pred = { joint: local_rotation.reshape(args.batch_size, -1, 3, 3)
        for joint, local_rotation in local_rotations_pred.items() }
    
    # visualize prediction
    for i in range(dataset.num_frames_pred):
        if args.show_obs:
            color = (1 - (i + dataset.num_frames_obs) / (dataset.num_frames - 1)) * color_start + \
                ((i + dataset.num_frames_obs) / (dataset.num_frames - 1)) * color_end
        else:
            color = (1 - i / (dataset.num_frames_pred - 1)) * color_start + \
                (i / (dataset.num_frames_pred - 1)) * color_end
        color_string = f'rgb({color[0] * 255:.0f}, {color[1] * 255:.0f}, {color[2] * 255:.0f})'
        robot_plotly = robot_model.get_plotly_data(
            global_translation=global_translation,
            global_rotation=global_rotation,
            local_translations={ link: translation[sample_index, i].cpu().numpy() 
                for link, translation in local_translations_traj_pred.items() }, 
            local_rotations={ link: rotation[sample_index, i].cpu().numpy() 
                for link, rotation in local_rotations_traj_pred.items() },
            mesh_type=args.mesh_type, 
            color=color_string, 
            opacity=1.)
        plotly_data += robot_plotly
    
    # figure
    fig = go.Figure(data=plotly_data)
    title = ' '.join([
        f'{args.model_type} {args.exp_name}:',
        f'loss {loss[sample_index]:.7f}',
        f'error_qpos_traj {error_qpos_traj[sample_index]:.3f}',
        f'error_ee_trans {error_ee_trans[sample_index]:.3f}',
        f'error_ee_rot {error_ee_rot[sample_index]:.3f}',
        f'iter {checkpoint["iter"]}',
        f'testset {args.dataset_config}',
    ])
    fig.update_layout(title=title)
    fig.update_layout(scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False),
        aspectmode='data'
    ))
    fig.show()
