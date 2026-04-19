import torch
import torch.nn as nn

from src.networks.backbones.mlp import MLP

class MLPFK(nn.Module):
    """
    MLP-based FK model
    """
    
    def __init__(self, config):
        super().__init__()
        self._config = config
        
        # network
        input_dim = 3 + 9 + len(config.robot_config.joint_names)
        self.mlp = MLP(
            input_dim=input_dim,
            hidden_layers_dim=config.hidden_layers_dim,
            output_dim=len(config.robot_config.link_names) * 12,
            act=config.act,
            use_layer_norm=config.use_layer_norm,
            use_batch_norm=config.use_batch_norm)
    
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
        input = torch.cat([root_translation, root_rotation.reshape(-1, 9), qpos], dim=-1)
        link_poses = self.mlp(input)
        return link_poses
