import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models.resnet as resnet
    
class LatentsExtractorSemSeg(nn.Module):
    def __init__(self, num_latents: int = 256):
        super().__init__()
        self.num_latents = num_latents
    
    def forward(self, x):
        B, C = x.shape[:2]
        x_down = F.interpolate(x, size=(self.num_latents, self.num_latents), mode="bilinear", align_corners=False)
        x_down_flat = x_down.permute(0, 2, 3, 1).view(B, self.num_latents * self.num_latents, C)
        return x_down_flat