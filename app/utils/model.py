import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_s


def ConvBlock(in_channels, out_channels, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
             nn.BatchNorm2d(out_channels),
             nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(4))
    return nn.Sequential(*layers)


# Model Architecture
class ResNet9(nn.Module):
    def __init__(self, in_channels, num_diseases):
        super().__init__()
        
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128, pool=True) # out_dim : 128 x 64 x 64 
        self.res1 = nn.Sequential(ConvBlock(128, 128), ConvBlock(128, 128))
        
        self.conv3 = ConvBlock(128, 256, pool=True) # out_dim : 256 x 16 x 16
        self.conv4 = ConvBlock(256, 512, pool=True) # out_dim : 512 x 4 x 44
        self.res2 = nn.Sequential(ConvBlock(512, 512), ConvBlock(512, 512))
        
        self.classifier = nn.Sequential(nn.MaxPool2d(4),
                                       nn.Flatten(),
                                       nn.Linear(512, num_diseases))
        
    def forward(self, xb): # xb is the loaded batch
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        out = self.classifier(out)
        return out


def load_disease_model(classes, folder='models'):
    """Load the transfer-learned model if it has been shipped, else ResNet9.

    Returns (model, info); info holds the input size, normalisation,
    confidence threshold and the layer Grad-CAM hooks into.
    """
    path = os.path.join(folder, 'disease_efficientnetv2s.pth')
    if os.path.exists(path):
        saved = torch.load(path, map_location='cpu')
        if list(saved['classes']) != list(classes):
            raise ValueError('Class order in {} does not match the app'.format(path))
        model = efficientnet_v2_s(weights=None, num_classes=len(classes))
        model.load_state_dict(saved['state_dict'])
        info = {'size': saved['size'], 'mean': saved['mean'], 'std': saved['std'],
                'threshold': saved['threshold'], 'pool': model.avgpool}
    else:
        model = ResNet9(3, len(classes))
        model.load_state_dict(torch.load(os.path.join(folder, 'plant_disease_model.pth'), map_location='cpu'))
        info = {'size': 256, 'mean': None, 'std': None, 'threshold': 0.7, 'pool': model.classifier[0]}
    model.eval()
    return model, info
