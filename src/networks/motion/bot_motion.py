import torch
import torch.nn as nn
from src.networks.backbones.mlp import MLPs
from src.networks.backbones.bot import BodyTransformer
from src.networks.fk.bot_fk import build_adj_matrix

from src.utils.util import get_parent_lists


class BoTMotion(nn.Module):
    """
    BoT-based motion prediction model
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        
        self.dof = dof = len(config.robot_config.joint_names)
        link_parent, joint_parent = get_parent_lists(config.robot_config)
        self.link_parent = link_parent
        self.joint_parent = joint_parent
        joint_child = [-1] * len(joint_parent)
        for i, j in enumerate(link_parent):
            if j != -1:
                joint_child[j] = i
        self.joint_child = torch.tensor(joint_child)
        self.root_link_index = link_parent.index(-1)
        
        # joint encoders
        num_frames_obs = config.dataset_config.num_frames_obs
        self.joint_encoders = MLPs(
            num_mlp=dof + 1,
            input_dim=num_frames_obs * dof,
            hidden_layers_dim=config.joint_encoders_hidden,
            output_dim=config.embedding_dim,
            act=config.joint_encoders_act,
        )

        # BoT
        self.bot = BodyTransformer(
            dof + 1,
            build_adj_matrix(link_parent, joint_parent),
            config.embedding_dim,
            dim_feedforward=config.dim_feedforward,
            nhead=config.nheads,
            num_layers=config.nlayers,
            is_mixed=config.is_mixed,
            use_positional_encoding=config.use_positional_encoding,
            first_hard_layer=config.first_hard_layer,
            no_mask=config.no_mask,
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
        
        # BoT
        link_features = self.bot(joint_embeddings)
        
        # joint heads
        joint_child_features = link_features[:, self.joint_child]
        qpos_traj_pred = self.joint_heads(joint_child_features).transpose(1, 2)
        
        return qpos_traj_pred
