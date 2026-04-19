"""
Last modified date: 2023.08.01
Author: Jialiang Zhang
Description: mlp
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

class Mish(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

class MLP(nn.Module):
    def __init__(
        self, 
        input_dim, 
        hidden_layers_dim, 
        output_dim, 
        act=None,
        use_layer_norm=False,
        use_batch_norm=False,
    ):
        super().__init__()
        act = 'leaky_relu' if act is None else act
        act_fn = dict(
            relu=nn.ReLU,
            leaky_relu=nn.LeakyReLU,
            mish=Mish, 
            elu=nn.ELU,
            tanh=nn.Tanh,
        )[act]
        # build mlp
        hidden_layers_dim = deepcopy(hidden_layers_dim)
        hidden_layers_dim.insert(0, input_dim)
        self.mlp = nn.Sequential()
        for i in range(1, len(hidden_layers_dim)):
            self.mlp.add_module(f'linear{i - 1}', nn.Linear(hidden_layers_dim[i - 1], hidden_layers_dim[i]))
            if use_batch_norm:
                self.mlp.add_module(f'bn{i - 1}', nn.BatchNorm1d(hidden_layers_dim[i]))
            if use_layer_norm:
                self.mlp.add_module(f'ln{i - 1}', nn.LayerNorm(hidden_layers_dim[i]))
            self.mlp.add_module(f'act{i - 1}', act_fn())
        self.mlp.add_module(f'linear{len(hidden_layers_dim) - 1}', nn.Linear(hidden_layers_dim[-1], output_dim))
        # initialize weights
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
    
    def forward(self, x):
        return self.mlp(x)


class MLPs(nn.Module):
    def __init__(
        self, 
        num_mlp,
        input_dim, 
        hidden_layers_dim, 
        output_dim, 
        act=None,
        use_layer_norm=False,
        use_batch_norm=False,
    ):
        super().__init__()
        assert not (use_layer_norm and use_batch_norm)
        act = 'leaky_relu' if act is None else act
        self.act_fn = dict(
            relu=nn.ReLU,
            leaky_relu=nn.LeakyReLU,
            mish=Mish, 
            elu=nn.ELU,
            tanh=nn.Tanh,
        )[act]()
        # build mlp
        self.weight_list = nn.ParameterList()
        self.bias_list = nn.ParameterList()
        self.norm_list = nn.ModuleList()
        hidden_layers_dim = deepcopy(hidden_layers_dim)
        hidden_layers_dim.insert(0, input_dim)
        for i in range(1, len(hidden_layers_dim)):
            self.weight_list.append(nn.Parameter(torch.zeros(
                num_mlp, hidden_layers_dim[i - 1], hidden_layers_dim[i], dtype=torch.float)))
            self.bias_list.append(nn.Parameter(torch.zeros(
                num_mlp, hidden_layers_dim[i], dtype=torch.float)))
            if use_batch_norm:
                self.norm_list.append(nn.BatchNorm1d(hidden_layers_dim[i]))
            elif use_layer_norm:
                self.norm_list.append(nn.LayerNorm(hidden_layers_dim[i]))
            else:
                self.norm_list.append(nn.Identity())
        self.weight_list.append(nn.Parameter(torch.zeros(
            num_mlp, hidden_layers_dim[-1], output_dim, dtype=torch.float)))
        self.bias_list.append(nn.Parameter(torch.zeros(
            num_mlp, output_dim, dtype=torch.float)))
        # initialize weights
        for weight in self.weight_list:
            nn.init.xavier_normal_(weight)
        for bias in self.bias_list:
            nn.init.zeros_(bias)
    
    def forward(self, x):
        """
        Args: 
        - x: torch.Tensor[batch_size, num_mlp, input_dim]
        
        Returns:
        - y: torch.Tensor[batch_size, num_mlp, output_dim]
        """
        for i in range(len(self.weight_list)):
            x = torch.einsum('bni,nio->bno', x, self.weight_list[i]) + self.bias_list[i]
            if i < len(self.weight_list) - 1:
                x = self.norm_list[i](x)
                x = self.act_fn(x)
        return x