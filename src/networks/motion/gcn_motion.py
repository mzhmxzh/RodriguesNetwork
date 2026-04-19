import torch
import torch.nn as nn
from torch_geometric.nn import GCN

from src.networks.backbones.mlp import MLPs

from src.utils.util import get_parent_lists


class GCNMotion(nn.Module):
    """
    GCN-based motion prediction model
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        
        # preprocess edge_index
        src = []
        dst = []
        for link_name in config.robot_config.link_names:
            parent_joint_name = config.robot_config.link_parent_dict[link_name]
            if not parent_joint_name in config.robot_config.joint_names:
                continue
            parent_link_name = config.robot_config.joint_parent_dict[parent_joint_name]
            link_index = config.robot_config.link_names.index(link_name)
            parent_link_index = config.robot_config.link_names.index(parent_link_name)
            src.append(link_index)
            dst.append(parent_link_index)
            src.append(parent_link_index)
            dst.append(link_index)
        self.edge_index = torch.tensor([src, dst], dtype=torch.long)
        
        self.link_parent, self.joint_parent = get_parent_lists(config.robot_config)
        self.base_link_index = self.link_parent.index(-1)
        self.link_parent = torch.tensor(self.link_parent, dtype=torch.long)
        
        self.joint_child = torch.zeros(len(config.robot_config.joint_names), dtype=torch.long)
        for link_index, joint_index in enumerate(self.link_parent):
            if joint_index != -1:
                self.joint_child[joint_index] = link_index
        
        self.dof = dof = len(config.robot_config.joint_names)
        
        # joint encoders
        num_frames_obs = config.dataset_config.num_frames_obs
        self.joint_encoders = MLPs(
            num_mlp=dof + 1,
            input_dim=num_frames_obs * dof,
            hidden_layers_dim=config.joint_encoders_hidden,
            output_dim=config.embedding_dim,
            act=config.joint_encoders_act,
        )
        
        # gcn
        self.gcn = GCN(
            in_channels=config.embedding_dim,
            hidden_channels=config.embedding_dim, 
            num_layers=config.num_layers,
            out_channels=config.embedding_dim,
            act=config.act,
        )
        
        # joint heads
        num_frames = config.dataset_config.num_frames
        self.num_frames_pred = num_frames - num_frames_obs
        self.joint_heads = MLPs(
            num_mlp=dof,
            input_dim=config.embedding_dim,
            hidden_layers_dim=config.joint_heads_hidden,
            output_dim=self.num_frames_pred,
            act=config.joint_heads_act,
        )
    
    def _apply(self, fn):
        super()._apply(fn)
        self.edge_index = fn(self.edge_index)
        self.joint_child = fn(self.joint_child)
        return self
    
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
        
        # joint encoders
        joint_embeddings = qpos_traj_obs.reshape(B, -1).unsqueeze(1).expand(-1, self.dof + 1, -1)
        joint_embeddings = self.joint_encoders(joint_embeddings)
        
        # GCN
        link_features = self.gcn(joint_embeddings, self.edge_index)
        
        # joint heads
        joint_child_features = link_features[:, self.joint_child]
        qpos_traj_pred = self.joint_heads(joint_child_features).transpose(1, 2)
        
        return qpos_traj_pred
