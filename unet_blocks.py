from torch import nn
import torch

class DoubleConv(nn.Module):
    def __init__(self, in_chanels, out_chanels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_chanels, out_chanels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_chanels, out_chanels, kernel_size=3, padding=1),
            nn.ReLU()
            )
        
    def forward(self, x):
        x = self.features(x)
        return x

class BlockDown(nn.Module):
    def __init__(self, in_chanels, out_chanels):
        super().__init__()
        self.div2 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(in_chanels, out_chanels)
        self.in_chanels = in_chanels
        self.out_chanels = out_chanels

    def forward(self, x):
        features_before_pool = self.conv2(x)
        features_after_pool = self.div2(features_before_pool)
        return features_before_pool, features_after_pool

class BlockUp(nn.Module):
    def __init__(self, skip_chanels, in_chanels, out_chanels):
        super().__init__()
        self.x_chanels = in_chanels + skip_chanels
        self.out_chanels = out_chanels
        self.mult2 = nn.Upsample(scale_factor=2)
        self.conv2 = DoubleConv(self.x_chanels, self.out_chanels)
        
    def forward(self, x, skip):
        x = self.mult2(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv2(x)
        return x
    
