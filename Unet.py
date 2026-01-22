from torch import nn
import torch
from unet_blocks import DoubleConv, BlockDown, BlockUp

class Unet(nn.Module):
    def __init__(self, in_chanels, num_classes):
        super().__init__()

        self.down1 = BlockDown(in_chanels, in_chanels*2)
        self.down2 = BlockDown(in_chanels*2, in_chanels*4)
        self.down3 = BlockDown(in_chanels*4, in_chanels*8)
        self.down4 = BlockDown(in_chanels*8, in_chanels*16)
        self.bottle_neck =  DoubleConv(in_chanels*16, in_chanels*16)
        self.up4 = BlockUp(in_chanels*16, in_chanels*16, in_chanels*8)
        self.up3 = BlockUp(in_chanels*8, in_chanels*8, in_chanels*4)
        self.up2 = BlockUp(in_chanels*4, in_chanels*4, in_chanels*2)
        self.up1 = BlockUp(in_chanels*2, in_chanels*2, in_chanels)
        
        self.classifier = nn.Conv2d(in_chanels, num_classes, kernel_size=1, padding=0)
        """
        nn.Sequential(
            nn.Conv2d(in_chanels, num_classes, kernel_size=1, padding=0),
            nn.BatchNorm2d(num_classes) # A supprimmer
        )"""
        
    def forward(self, x):
        skip1, x = self.down1(x)
        skip2, x = self.down2(x)
        skip3, x = self.down3(x)
        skip4, x = self.down4(x)
        x = self.bottle_neck(x)
        x = self.up4(x, skip4)
        x = self.up3(x, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        x = self.classifier(x)
        return x


"""
x = torch.randn(1, 1, 512, 512)
model = Unet(1, 4)
y = model(x)
print(y.shape())
"""