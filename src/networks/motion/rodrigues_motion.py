import torch
import torch.nn as nn

from src.networks.backbones.mlp import MLPs
from src.networks.backbones.rodrigues_network import RodriguesNetwork

from src.utils.util import get_parent_lists


class RodriguesMotion(nn.Module):
    """
    Neural motion prediction with Rodrigues Network
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        
        self.joint_channels = config.joint_channels
        self.link_channels = config.link_channels
        
        link_parent, joint_parent = get_parent_lists(config.robot_config)
        self.link_parent = link_parent = torch.tensor(link_parent, dtype=torch.long)
        self.joint_parent = joint_parent = torch.tensor(joint_parent, dtype=torch.long)
        self.dof = dof = len(config.robot_config.joint_names)
        
        # initial embeddings
        num_frames_obs = config.dataset_config.num_frames_obs
        global_feat_dim = num_frames_obs * dof
        self.joint_feature_embed = nn.Linear(global_feat_dim, dof * config.joint_channels)
        self.link_feature_embed = nn.Linear(global_feat_dim, (dof + 1) * config.link_channels * 16)
        
        # rodrigues network
        self.rodrigues_network = RodriguesNetwork(
            link_parent=link_parent,
            joint_parent=joint_parent,
            num_layers=config.num_layers, 
            joint_channels=config.joint_channels,
            link_channels=config.link_channels,
            global_token_dim=0,
            use_global_token=False,
            use_rodrigues_layer=config.use_rodrigues_layer,
            use_joint_layer=config.use_joint_layer,
            use_self_attention_layer=config.use_self_attention_layer,
            attention_dim=config.attention_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )
        
        # qpos head
        num_frames = config.dataset_config.num_frames
        self.num_frames_pred = num_frames - num_frames_obs
        self.joint_heads = MLPs(
            num_mlp=dof,
            input_dim=config.joint_channels + config.link_channels * 16,
            hidden_layers_dim=[],
            output_dim=self.num_frames_pred,
        )
    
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
        
        B = qpos_traj_obs.size(0)
        
        # initial embeddings
        global_feature = qpos_traj_obs.reshape(B, -1)
        joint_features = self.joint_feature_embed(global_feature).reshape(B, self.dof, self.joint_channels)
        link_features = self.link_feature_embed(global_feature).reshape(B, self.dof + 1, self.link_channels, 4, 4)
        
        # Rodrigues Network
        joint_features, link_features, _ = self.rodrigues_network(
            joint_features, link_features, None)
        
        # decode qpos
        joint_outputs = torch.cat([
            joint_features,
            link_features[:, self.joint_parent].reshape(B, self.dof, -1)
        ], axis=-1)
        qpos_traj_pred = self.joint_heads(joint_outputs).transpose(1, 2)
        
        return qpos_traj_pred
