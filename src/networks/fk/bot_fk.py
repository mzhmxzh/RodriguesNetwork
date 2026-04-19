import torch
import torch.nn as nn
from src.networks.backbones.bot import BodyTransformer

from src.utils.util import get_parent_lists


def build_adj_matrix(link_parent, joint_parent):
    """
    build adjacency matrix from parent lists
    
    Args:
    - link_parent: list, parent joint index for each link
    - joint_parent: list, parent link index for each joint
    
    Returns:
    - adjacency_matrix: torch.Tensor[num_links, num_links], adjacency matrix for links only
    """
    
    num_links = len(link_parent)
    adjacency_matrix = torch.zeros([num_links, num_links], dtype=torch.bool)
    for i in range(num_links):
        if link_parent[i] != -1:
            adjacency_matrix[i, joint_parent[link_parent[i]]] = True
            adjacency_matrix[joint_parent[link_parent[i]], i] = True
        adjacency_matrix[i, i] = True
    return adjacency_matrix


class BoTFK(nn.Module):
    """
    Neural FK model with transformer / BoT
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

        # rodrigues net
        dof = len(config.robot_config.joint_names)
        link_parent, joint_parent = get_parent_lists(config.robot_config)
        joint_child = [-1] * len(joint_parent)
        for i, j in enumerate(link_parent):
            if j != -1:
                joint_child[j] = i
        self.joint_child = torch.tensor(joint_child)
        self.root_link_index = link_parent.index(-1)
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
        self.link_parent = link_parent
        self.joint_parent = joint_parent
        self.link_mlp = nn.ModuleList([
            nn.Sequential(
                torch.nn.Linear(1, 16),
                torch.nn.ReLU(),
                torch.nn.Linear(16, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, config.embedding_dim),
            ) for _ in range(dof)])
        self.root_mlp = nn.Sequential(
            torch.nn.Linear(12, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, config.embedding_dim),
        )
        self.dof = dof
        self.embedding_dim = config.embedding_dim
        self.out_lin = nn.Linear(config.embedding_dim, 12)
    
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
        
        batch_size = qpos.size(0)
        link_features = torch.zeros([batch_size, self.dof + 1, self.embedding_dim], dtype=torch.float32).to(qpos.device)
        for i in range(self.dof):
            lid = self.joint_child[i]
            link_features[:, lid, :] = self.link_mlp[i](qpos[:, i].unsqueeze(-1))
        
        root_feature = self.root_mlp(torch.cat([root_translation, root_rotation.reshape(-1, 9)], dim=-1))
        link_features[:, self.root_link_index, :] = root_feature
        
        out = self.bot(link_features)
        link_poses = self.out_lin(out).reshape(batch_size, -1)
        return link_poses
