import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class ScratchUNet(nn.Module):
    """Simple Custom U-Net built completely from scratch using pure PyTorch (Mandatory Requirement)."""
    def __init__(self, in_channels=1, out_channels=1):
        super(ScratchUNet, self).__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(2, 2)
        self.decoder_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, x):
        x1 = self.encoder_conv(x)
        x2 = self.decoder_conv(x1)
        # Resize output to match expected spatial dimensions if necessary using bilinear upsampling
        x2 = nn.functional.interpolate(x2, size=x.shape[2:], mode='bilinear', align_corners=False)
        return torch.sigmoid(x2)


def get_segmentation_model(architecture='unet', encoder_name='efficientnet-b3', in_channels=1, classes=1):
    """Factory function to instantiate models: Scratch, Pretrained U-Net, or UNet++."""
    if architecture == 'scratch':
        return ScratchUNet(in_channels=in_channels, out_channels=classes)
    elif architecture == 'unet':
        return smp.Unet(encoder_name=encoder_name, in_channels=in_channels, classes=classes)
    elif architecture == 'unetplusplus':
        return smp.UnetPlusPlus(encoder_name=encoder_name, in_channels=in_channels, classes=classes)
    else:
        raise ValueError(f"Unsupported model architecture: {architecture}")