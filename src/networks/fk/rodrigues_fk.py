import torch
import torch.nn as nn

from src.networks.backbones.mlp import MLPs
from src.networks.backbones.rodrigues_network import RodriguesNetwork

from src.utils.util import get_parent_lists


class RodriguesFK(nn.Module):
    """
    Forward kinematics model with Rodrigues Network
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        
        self.joint_channels = config.joint_channels
        self.link_channels = config.link_channels
        
        self.dof = dof = len(config.robot_config.joint_names)
        
        # initial embeddings
        global_feat_dim = 12 + dof
        self.joint_feature_embed = nn.Linear(global_feat_dim, dof * config.joint_channels)
        self.link_feature_embed = nn.Linear(global_feat_dim, (dof + 1) * config.link_channels * 16)
        
        # rodrigues network
        link_parent, joint_parent = get_parent_lists(config.robot_config)
        link_parent = torch.tensor(link_parent, dtype=torch.long)
        joint_parent = torch.tensor(joint_parent, dtype=torch.long)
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
        
        # heads
        self.link_pose_heads = MLPs(
            num_mlp=dof + 1,
            input_dim=config.link_channels * 16,
            hidden_layers_dim=[],
            output_dim=12,
        )
    
    def forward(
        self, 
        root_translation: torch.Tensor,
        root_rotation: torch.Tensor,
        qpos: torch.Tensor, 
    ) -> torch.Tensor:
        """
        compute link pose vectors, cat[trans, rot_mat.flatten()], 
        ordered by config.robot_config.link_names
        
        Args:
        - root_translation: torch.Tensor[batch_size, 3], root translation
        - root_rotation: torch.Tensor[batch_size, 3, 3], root rotation
        - qpos: torch.Tensor[batch_size, num_joints], joint angles
        
        Returns: 
        - link_poses: torch.Tensor[batch_size, num_links * 12], link pose vectors
        """
        
        B = qpos.size(0)
        
        # initial embeddings
        global_feature = torch.cat([
            root_translation, 
            root_rotation.reshape(B, -1),
            qpos,
        ], dim=-1)
        joint_features = self.joint_feature_embed(global_feature).reshape(B, self.dof, self.joint_channels)
        link_features = self.link_feature_embed(global_feature).reshape(B, self.dof + 1, self.link_channels, 4, 4)
        
        # Rodrigues Network
        joint_features, link_features, _ = self.rodrigues_network(
            joint_features, link_features, None)
        
        # heads
        link_features = link_features.reshape(B, -1, self.link_channels * 16)
        link_poses = self.link_pose_heads(link_features)
        link_poses = link_poses.reshape(B, -1)
        
        return link_poses
