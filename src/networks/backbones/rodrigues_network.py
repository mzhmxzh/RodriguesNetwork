from typing import Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from rodrigues_transform.rodrigues_transform import rodrigues_transform_multi

from src.networks.backbones.mlp import MLPs


class RodriguesLayer(nn.Module):
    def __init__(
        self,
        link_parent: torch.Tensor, 
        joint_parent: torch.Tensor,
        link_channels: int,
        joint_channels: int, 
    ):
        """
        initialize Rodrigues Layer
        
        Args:
        - link_parent: torch.Tensor[dof + 1], the parent joint of each link
        - joint_parent: torch.Tensor[dof], the parent link of each joint
        - link_channels: int, number of channels
        - joint_channels: int, number of qpos channels
        """
        super().__init__()
        
        self.dof = len(joint_parent)
        self.link_parent = link_parent
        self.joint_parent = joint_parent
        self.link_channels = link_channels
        self.joint_channels = joint_channels
        self.not_base_link = link_parent != -1
        self.base_link_index = torch.nonzero(link_parent == -1).item()
        self.joint_index = link_parent[self.not_base_link]
        self.link_degree = torch.zeros_like(link_parent)
        self.link_degree[self.not_base_link] = 1
        for link_index in joint_parent:
            self.link_degree[link_index] += 1
        
        # Rodrigues kernels
        kernel_channels = 4 * joint_channels + 2
        self.kernel = nn.Parameter(torch.zeros([
            self.dof, link_channels, link_channels, kernel_channels, 4, 4], dtype=torch.float32))
        
        # layer norm
        self.layer_norm = nn.LayerNorm([self.dof + 1, link_channels, 4, 4])
    
    def _apply(self, fn):
        super()._apply(fn)
        self.link_degree = fn(self.link_degree)
        return self
    
    def forward(
        self, 
        input_joint_features: torch.Tensor,
        input_link_features: torch.Tensor,
    ):
        """
        forward pass of Rodrigues Layer
        
        Args:
        - input_joint_features: torch.Tensor[batch_size, dof, joint_channels], input joint features
        - input_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], input link features
        
        Returns:
        - output_joint_features: torch.Tensor[batch_size, dof, joint_channels], output joint features
        - output_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], output link features
        """
        
        transformed_joint_features = torch.concat([
            torch.ones_like(input_joint_features[:, :, :1]), 
            torch.cos(input_joint_features), 
            torch.sin(input_joint_features), 
        ], dim=-1)
        
        # learnable Rodrigues' transformation
        input_joint_parent_features = input_link_features[:, self.joint_parent]
        transformed_features = rodrigues_transform_multi(
            input_joint_parent_features, transformed_joint_features, self.kernel)
        
        output_link_features = torch.zeros_like(input_link_features).to(transformed_features.dtype)
        output_link_features[:, self.not_base_link] = transformed_features[:, self.joint_index]
        
        # residual connection
        output_link_features = output_link_features + input_link_features
        
        # layer normalization
        output_link_features = self.layer_norm(output_link_features)
        
        return input_joint_features, output_link_features


class JointLayer(nn.Module):
    def __init__(
        self, 
        link_parent: torch.Tensor,
        joint_parent: torch.Tensor,
        link_channels: int,
        joint_channels: int, 
    ):
        """
        initialize Joint Layer
        
        Args:
        - link_parent: torch.Tensor[dof + 1], the parent joint of each link
        - joint_parent: torch.Tensor[dof], the parent link of each joint
        - link_channels: int, number of channels
        - joint_channels: int, number of qpos channels
        """
        super().__init__()
        
        self.dof = len(joint_parent)
        self.link_parent = link_parent
        self.joint_parent = joint_parent
        self.link_channels = link_channels
        self.joint_channels = joint_channels
        self.joint_child = torch.zeros_like(joint_parent)
        for link_index, joint_index in enumerate(link_parent):
            if joint_index != -1:
                self.joint_child[joint_index] = link_index
        
        # joint linear layers
        self.joint_linear_layers = MLPs(
            num_mlp=self.dof,
            input_dim=link_channels * 16,
            hidden_layers_dim=[],
            output_dim=joint_channels,
        )
    
    def forward(
        self, 
        input_joint_features: torch.Tensor,
        input_link_features: torch.Tensor,
    ):
        """
        forward pass of Joint Layer
        
        Args:
        - input_joint_features: torch.Tensor[batch_size, dof, joint_channels], input joint features
        - input_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], input link features
        
        Returns:
        - output_joint_features: torch.Tensor[batch_size, dof, joint_channels], output joint features
        - output_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], output link features
        """
        
        # predict delta joint features
        child_link_features = input_link_features[:, self.joint_child]
        child_link_features = child_link_features.reshape(-1, self.dof, self.link_channels * 16)
        delta_joint_features = self.joint_linear_layers(child_link_features)
        
        # residual connection
        output_joint_features = input_joint_features + delta_joint_features
        
        return output_joint_features, input_link_features


class SelfAttentionLayer(nn.Module):
    def __init__(
        self, 
        dof: int,
        link_channels: int,
        joint_channels: int,
        global_token_dim: int,
        use_global_token: bool,
        attention_dim: int,
        num_heads: int,
        dropout: float,
    ):
        """
        initialize Self Attention Layer
        
        Args:
        - dof: int, degree of freedom
        - link_channels: int, number of channels
        - joint_channels: int, number of qpos channels
        - global_token_dim: int, global token dimension
        - use_global_token: bool, whether to use global token
        - attention_dim: int, attention dimension
        - num_heads: int, number of heads
        - dropout: float, dropout rate
        """
        super().__init__()
        
        self.dof = dof
        self.link_channels = link_channels
        self.joint_channels = joint_channels
        self.global_token_dim = global_token_dim
        self.use_global_token = use_global_token
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.d_k = attention_dim // num_heads
        
        assert attention_dim % num_heads == 0, 'attention_dim must be divisible by num_heads'
        
        # embeddings
        self.link_embedding_k = nn.Linear(16 * link_channels, attention_dim)
        self.link_embedding_q = nn.Linear(16 * link_channels, attention_dim)
        self.link_embedding_v = nn.Linear(16 * link_channels, attention_dim)
        if use_global_token:
            self.global_token_embedding_k = nn.Linear(global_token_dim, attention_dim)
            self.global_token_embedding_q = nn.Linear(global_token_dim, attention_dim)
            self.global_token_embedding_v = nn.Linear(global_token_dim, attention_dim)
        
        # outputs
        self.link_output = nn.Linear(attention_dim, 16 * link_channels)
        if use_global_token:
            self.global_token_output = nn.Linear(attention_dim, global_token_dim)
        
        # dropout
        self.dropout = nn.Dropout(dropout)
        
        # layer normalization
        self.link_layer_norm = nn.LayerNorm([dof + 1, link_channels, 4, 4])
        if use_global_token:
            self.global_token_layer_norm = nn.LayerNorm([global_token_dim])
    
    def forward(
        self, 
        input_joint_features: torch.Tensor,
        input_link_features: torch.Tensor,
        input_global_token: Union[torch.Tensor, None],
    ):
        """
        forward pass of Self Attention Layer
        
        Args:
        - input_joint_features: torch.Tensor[batch_size, dof, joint_channels], input joint features
        - input_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], input link features
        - input_global_token: torch.Tensor[batch_size, global_token_dim], input global token
        
        Returns:
        - output_joint_features: torch.Tensor[batch_size, dof, joint_channels], output joint features
        - output_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], output link features
        - output_global_token: torch.Tensor[batch_size, global_token_dim], output global token
        """
        
        batch_size = input_joint_features.size(0)
        
        # embeddings
        
        link_k = self.link_embedding_k(input_link_features.reshape(batch_size, -1, 16 * self.link_channels))
        link_q = self.link_embedding_q(input_link_features.reshape(batch_size, -1, 16 * self.link_channels))
        link_v = self.link_embedding_v(input_link_features.reshape(batch_size, -1, 16 * self.link_channels))
        if self.use_global_token:
            global_token_k = self.global_token_embedding_k(input_global_token).unsqueeze(1)
            global_token_q = self.global_token_embedding_q(input_global_token).unsqueeze(1)
            global_token_v = self.global_token_embedding_v(input_global_token).unsqueeze(1)
        else:
            global_token_k = torch.zeros([batch_size, 0, self.attention_dim], dtype=link_k.dtype, device=link_k.device)
            global_token_q = torch.zeros([batch_size, 0, self.attention_dim], dtype=link_k.dtype, device=link_k.device)
            global_token_v = torch.zeros([batch_size, 0, self.attention_dim], dtype=link_k.dtype, device=link_k.device)
        k = torch.cat([link_k, global_token_k], dim=1)
        q = torch.cat([link_q, global_token_q], dim=1)
        v = torch.cat([link_v, global_token_v], dim=1)
        
        # self attention
        k = k.reshape(batch_size, -1, self.num_heads, self.d_k)
        q = q.reshape(batch_size, -1, self.num_heads, self.d_k)
        v = v.reshape(batch_size, -1, self.num_heads, self.d_k)
        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)
        attention = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        scores = F.softmax(attention, dim=-1)
        scores = self.dropout(scores)
        
        # output
        output = torch.matmul(scores, v)
        output = output.transpose(1, 2).reshape(batch_size, -1, self.attention_dim)
        
        # outputs
        output_link_features = self.link_output(
            output[:, :self.dof + 1])
        output_link_features = output_link_features.reshape(
            batch_size, self.dof + 1, self.link_channels, 4, 4)
        if self.use_global_token:
            output_global_token = self.global_token_output(
                output[:, -1:])
            output_global_token = output_global_token.squeeze(1)
        
        # add and layer normalization
        output_link_features = output_link_features + input_link_features
        output_link_features = self.link_layer_norm(output_link_features)
        if self.use_global_token:
            output_global_token = output_global_token + input_global_token
            output_global_token = self.global_token_layer_norm(output_global_token)
        else:
            output_global_token = None
        
        return input_joint_features, output_link_features, output_global_token


class RodriguesBlock(nn.Module):
    def __init__(
        self,
        link_parent: torch.Tensor, 
        joint_parent: torch.Tensor,
        link_channels: int,
        joint_channels: int,
        global_token_dim: int,
        use_global_token: bool,
        use_rodrigues_layer: bool,
        use_joint_layer: bool,
        use_self_attention_layer: bool,
        attention_dim: int,
        num_heads: int,
        dropout: float,
    ):
        """
        initialize Rodrigues Block
        
        Args:
        - link_parent: torch.Tensor, the parent joint of each link
        - joint_parent: torch.Tensor, the parent link of each joint
        - link_channels: int, number of channels
        - joint_channels: int, number of qpos channels
        - global_token_dim: int, global token dimension
        - use_global_token: bool, whether to use global token
        - use_rodrigues_layer: bool, whether to use rodrigues layer
        - use_joint_layer: bool, whether to use joint layer
        - use_self_attention_layer: bool, whether to use self attention layer
        - attention_dim: int, attention dimension
        - num_heads: int, number of heads
        - dropout: float, dropout rate
        """
        
        super().__init__()
        
        self.joint_channels = joint_channels
        self.link_channels = link_channels
        self.global_token_dim = global_token_dim
        self.use_global_token = use_global_token
        self.use_rodrigues_layer = use_rodrigues_layer
        self.use_joint_layer = use_joint_layer
        self.use_self_attention_layer = use_self_attention_layer
        
        # Rodrigues Layer
        if use_rodrigues_layer:
            self.rodrigues_layer = RodriguesLayer(
                link_parent=link_parent,
                joint_parent=joint_parent,
                link_channels=link_channels, 
                joint_channels=joint_channels,
            )
        
        # Joint Layer
        if use_joint_layer:
            self.joint_layer = JointLayer(
                link_parent=link_parent,
                joint_parent=joint_parent,
                link_channels=link_channels,
                joint_channels=joint_channels,
            )
        
        # Self Attention Layer
        if use_self_attention_layer:
            self.self_attention_layer = SelfAttentionLayer(
                dof=len(joint_parent),
                link_channels=link_channels,
                joint_channels=joint_channels,
                global_token_dim=global_token_dim,
                use_global_token=use_global_token,
                attention_dim=attention_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
    
    def forward(
        self, 
        input_joint_features: torch.Tensor,
        input_link_features: torch.Tensor,
        input_global_token: Union[torch.Tensor, None],
    ):
        """
        forward pass of Rodrigues Block
        
        Args:
        - input_joint_features: torch.Tensor[batch_size, dof, joint_channels], input joint features
        - input_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], input link features
        - input_global_token: torch.Tensor[batch_size, global_token_dim], input global token
        
        Returns:
        - output_joint_features: torch.Tensor[batch_size, dof, joint_channels], output joint features
        - output_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], output link features
        - output_global_token: torch.Tensor[batch_size, global_token_dim], output global token
        """
        
        j, l, g = input_joint_features, input_link_features, input_global_token
        
        # Rodrigues Layer
        if self.use_rodrigues_layer:
            j, l = self.rodrigues_layer(j, l)
        
        # Joint Layer
        if self.use_joint_layer:
            j, l = self.joint_layer(j, l)
        
        # Self Attention Layer
        if self.use_self_attention_layer:
            j, l, g = self.self_attention_layer(j, l, g)
        
        return j, l, g            


class RodriguesNetwork(nn.Module):
    
    def __init__(
        self,
        link_parent: torch.Tensor, 
        joint_parent: torch.Tensor,
        num_layers: int,
        link_channels: int,
        joint_channels: int,
        global_token_dim: int,
        use_global_token: bool,
        use_rodrigues_layer: bool,
        use_joint_layer: bool,
        use_self_attention_layer: bool,
        attention_dim: int,
        num_heads: int,
        dropout: float,
    ):
        """
        initialize Rodrigues Network
        
        Args:
        - link_parent: torch.Tensor, the parent joint of each link
        - joint_parent: torch.Tensor, the parent link of each joint
        - num_layers: int, number of layers
        - link_channels: int, number of channels
        - joint_channels: int, number of qpos channels
        - global_token_dim: int, global token dimension
        - use_global_token: bool, whether to use global token
        - use_rodrigues_layer: bool, whether to use rodrigues layer
        - use_joint_layer: bool, whether to use joint layer
        - use_self_attention_layer: bool, whether to use self attention layer
        - attention_dim: int, attention dimension
        - num_heads: int, number of heads
        - dropout: float, dropout rate
        """
        
        super().__init__()
        
        # Rodrigues Blocks
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            self.blocks.append(RodriguesBlock(
                link_parent=link_parent,
                joint_parent=joint_parent,
                link_channels=link_channels,
                joint_channels=joint_channels,
                global_token_dim=global_token_dim,
                use_global_token=use_global_token,
                use_rodrigues_layer=use_rodrigues_layer,
                use_joint_layer=use_joint_layer,
                use_self_attention_layer=use_self_attention_layer,
                attention_dim=attention_dim,
                num_heads=num_heads,
                dropout=dropout,
            ))
        
    def forward(
        self, 
        input_joint_features: torch.Tensor,
        input_link_features: torch.Tensor,
        input_global_token: Union[torch.Tensor, None],
    ):
        """
        forward pass of Rodrigues Network
        
        Args:
        - input_joint_features: torch.Tensor[batch_size, dof, joint_channels], input joint features
        - input_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], input link features
        - input_global_token: torch.Tensor[batch_size, global_token_dim], input global token
        
        Returns:
        - output_joint_features: torch.Tensor[batch_size, dof, joint_channels], output joint features
        - output_link_features: torch.Tensor[batch_size, dof + 1, link_channels, 4, 4], output link features
        - output_global_token: torch.Tensor[batch_size, global_token_dim], output global token
        """
        
        j, l, g = input_joint_features, input_link_features, input_global_token
        for block in self.blocks:
            j, l, g = block(j, l, g)
        return j, l, g
