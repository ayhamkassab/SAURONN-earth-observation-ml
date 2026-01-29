import torch
import torch.nn as nn
import torch.nn.functional as F






class DiffusionModel(nn.Module):
    def __init__(self, model, timesteps=1000):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.beta = torch.linspace(1e-4, 0.02, timesteps)

    def forward(self, x, t):
        noise = torch.randn_like(x)
        beta_t = self.beta[t].view(-1, 1, 1)
        x_noisy = x * torch.sqrt(1 - beta_t) + noise * torch.sqrt(beta_t)
        noise_pred = self.model(x_noisy)
        return F.mse_loss(noise_pred, noise)



    @torch.no_grad()
    def sample(self, shape):
        x = torch.randn(shape)
        for t in reversed(range(self.timesteps)):
            x = self.model(x)
        return x




