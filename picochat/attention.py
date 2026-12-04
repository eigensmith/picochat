import torch
import torch.nn as nn

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
    
    def forward(self, x):
        return torch.zeros_like(x)