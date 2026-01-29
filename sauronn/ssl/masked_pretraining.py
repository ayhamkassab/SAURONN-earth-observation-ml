import torch
import torch.nn as nn


class MaskedPretrainer(nn.Module):
    
    #Self-supervised masked modeling for EO data.


    def __init__(self, encoder, mask_ratio=0.3):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio



    def forward(self, x):
        mask = torch.rand_like(x) > self.mask_ratio
        x_masked = x * mask
        z = self.encoder(x_masked)
        return z, mask
        
        
        
        
