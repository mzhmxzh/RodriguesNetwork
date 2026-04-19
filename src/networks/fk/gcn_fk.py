import torch
import torch.nn as nn
from torch_geometric.nn import GCN

# from src.networks.backbones.gcn import GCN
from src.networks.backbones.mlp import MLP, MLPs

from src.utils.util import get_parent_lists


class GCNFK(nn.Module):
    """
    GCN-based FK model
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
        
        # root pose encoder
        self.root_pose_encoder = MLP(
            input_dim=12,
            hidden_layers_dim=config.root_encoder_hidden,
            output_dim=config.embedding_dim,
            act=config.root_encoder_act)
        
        # qpos encoder
        self.qpos_encoder = MLPs(
            num_mlp=len(config.robot_config.joint_names),
            input_dim=1,
            hidden_layers_dim=config.qpos_encoder_hidden,
            output_dim=config.embedding_dim,
            act=config.qpos_encoder_act)
        
        
        # network
        self.gcn = GCN(
            in_channels=config.embedding_dim,
            hidden_channels=512, 
            num_layers=8,
            out_channels=12,
            act=config.act)
        
        # link pose decoder
        self.link_pose_decoder = MLPs(
            num_mlp=len(config.robot_config.link_names),
            input_dim=12,
            hidden_layers_dim=config.link_decoder_hidden,
            output_dim=12,
            act=config.link_decoder_act)
    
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
        device = qpos.device
        
        # encode root pose
        root_pose = torch.cat([root_translation, root_rotation.reshape(-1, 9)], dim=1)
        root_pose_embed = self.root_pose_encoder(root_pose)
        
        # encode qpos
        qpos_embeds = self.qpos_encoder(qpos.unsqueeze(-1))

        # input
        x = torch.empty([batch_size, len(self._config.robot_config.link_names), self._config.embedding_dim],
            dtype=torch.float32, device=device)
        not_base_link = self.link_parent != -1
        joint_index = self.link_parent[not_base_link]
        x[:, self.base_link_index] = root_pose_embed
        x[:, not_base_link] = qpos_embeds[:, joint_index]
        
        # gcn
        x = self.gcn(x, self.edge_index.to(device))
        x = self.link_pose_decoder(x)
        x = x.reshape(batch_size, -1)
        
        return x
