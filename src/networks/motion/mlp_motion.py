import torch
import torch.nn as nn

from src.networks.backbones.mlp import MLP

class MLPMotion(nn.Module):
    """
    MLP-based motion prediction model
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        
        # network
        num_frames = config.dataset_config.num_frames
        num_frames_obs = config.dataset_config.num_frames_obs
        num_frames_pred = num_frames - num_frames_obs
        input_dim = num_frames_obs * len(config.robot_config.joint_names)
        output_dim = num_frames_pred * len(config.robot_config.joint_names)
        self.mlp = MLP(
            input_dim=input_dim,
            hidden_layers_dim=config.hidden_layers_dim,
            output_dim=output_dim,
            act=config.act,
            use_layer_norm=config.use_layer_norm,
            use_batch_norm=config.use_batch_norm)
    
    def forward(
        self, 
        qpos_traj_obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        compute root pose and joint angles from given link poses
        
        Args:
        - qpos_traj_obs: torch.Tensor[batch_size, num_frames_obs, num_joints], joint angles
        
        Returns: 
        - qpos_traj_pred: torch.Tensor[batch_size, num_frames_pred, num_joints], predicted joint angles
        """
        batch_size = qpos_traj_obs.size(0)
        num_joints = qpos_traj_obs.size(2)
        
        qpos_traj_pred = self.mlp(qpos_traj_obs.reshape(batch_size, -1))
        qpos_traj_pred = qpos_traj_pred.reshape(
            batch_size, -1, num_joints)
        
        return qpos_traj_pred
