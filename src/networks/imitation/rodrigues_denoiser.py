import math
import torch
import torch.nn as nn

from src.networks.backbones.mlp import MLPs
from src.networks.backbones.rodrigues_network import RodriguesNetwork


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class RodriguesDenoiser(nn.Module):
    
    def __init__(
        self, 
        input_dim: int,
        act_horizon: int,
        link_parent: list,
        joint_parent: list,
        global_cond_dim: int,
        diffusion_step_embed_dim: int,
        num_layers: int,
        link_channels: int,
        joint_channels: int,
        global_token_dim: int,
        use_rodrigues_layer: bool,
        use_joint_layer: bool,
        use_self_attention_layer: bool,
        attention_dim: int,
        num_heads: int,
        dropout: float,
    ):
        """
        initialize the rodrigues policy network
        
        Args:
        - input_dim: int, input dimension
        - act_horizon: int, action horizon
        - link_parent: list, the parent joint of each link
        - joint_parent: list, the parent link of each joint
        - global_cond_dim: int, conditional dimension
        - diffusion_step_embed_dim: int, diffusion step embedding dimension
        - num_layers: int, number of layers
        - link_channels: int, number of channels
        - joint_channels: int, number of qpos channels
        - global_token_dim: int, global token dimension
        - use_rodrigues_layer: bool, whether to use rodrigues layer
        - use_joint_layer: bool, whether to use joint layer
        - use_self_attention_layer: bool, whether to use self attention layer
        - attention_dim: int, attention dimension
        - num_heads: int, number of heads
        - dropout: float, dropout rate
        """
        
        super().__init__()
                
        dof = len(joint_parent)
        link_parent = torch.tensor(link_parent, dtype=torch.long)
        joint_parent = torch.tensor(joint_parent, dtype=torch.long)
        self.link_parent = link_parent
        self.joint_parent = joint_parent
        self.dof = dof
        self.link_channels = link_channels
        self.joint_channels = joint_channels
        self.global_token_dim = global_token_dim
        
        # diffusion step embedding
        dsed = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        
        # initial embeddings
        global_feat_dim = act_horizon * input_dim + dsed + global_cond_dim
        self.joint_feature_embed = nn.Linear(global_feat_dim, dof * joint_channels)
        self.link_feature_embed = nn.Linear(global_feat_dim, (dof + 1) * link_channels * 16)
        self.global_token_embed = nn.Linear(global_feat_dim, global_token_dim)
        
        # Rodrigues Network
        self.rodrigues_network = RodriguesNetwork(
            link_parent=link_parent,
            joint_parent=joint_parent,
            num_layers=num_layers,
            link_channels=link_channels,
            joint_channels=joint_channels,
            global_token_dim=global_token_dim,
            use_global_token=True,
            use_rodrigues_layer=use_rodrigues_layer,
            use_joint_layer=use_joint_layer,
            use_self_attention_layer=use_self_attention_layer,
            attention_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # heads
        self.joint_heads = MLPs(
            num_mlp=dof,
            input_dim=joint_channels + link_channels * 16,
            hidden_layers_dim=[],
            output_dim=act_horizon,
        )
        self.gripper_head = nn.Linear(global_token_dim, act_horizon)
        
    def forward(
        self, 
        sample: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor = None,
    ):
        """
        forward pass of Rodrigues Policy
        
        Args:
        - sample: torch.Tensor[batch_size, act_horizon, input_dim], input sample
        - timestep: torch.Tensor[batch_size], timestep
        - global_cond: torch.Tensor[batch_size, global_cond_dim], global conditional features
        
        Returns:
        - denoised_sample: torch.Tensor[batch_size, act_horizon, input_dim], denoised sample
        """
        
        B = sample.shape[0]
        T = sample.shape[1]
        device = sample.device
        
        # 1. time embedding
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(B)
        time_embed = self.diffusion_step_encoder(timesteps)
        
        # 2. concat global condition
        sample = sample.reshape(B, -1)
        if global_cond is not None:
            global_feature = torch.cat([
                sample, time_embed, global_cond
            ], axis=-1)
        else:
            global_feature = torch.cat([
                sample, time_embed
            ], axis=-1)
        
        # 3. initial embeddings
        joint_features = self.joint_feature_embed(global_feature).reshape(B, self.dof, self.joint_channels)
        link_features = self.link_feature_embed(global_feature).reshape(B, self.dof + 1, self.link_channels, 4, 4)
        global_token = self.global_token_embed(global_feature)
        
        # 4. Rodrigues Network
        joint_features, link_features, global_token = self.rodrigues_network(
            joint_features, link_features, global_token)
        
        # 5. heads
        joint_outputs = torch.cat([
            joint_features,
            link_features[:, self.joint_parent].reshape(B, self.dof, -1)
        ], axis=-1)
        joint_outputs = self.joint_heads(joint_outputs).reshape(B, self.dof, T).transpose(1, 2)
        gripper_output = self.gripper_head(global_token)
        
        # 6. concat outputs
        gripper_output = gripper_output.unsqueeze(-1)
        denoised_sample = torch.cat([joint_outputs, gripper_output], dim=-1)
        
        return denoised_sample
