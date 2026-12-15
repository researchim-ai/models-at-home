"""Project spatial JEPA features into the consumer's existing image grid."""
from torch import nn
from torch.nn import functional as F
from backend.services.jepa.catalog import METHODS
from backend.services.jepa.model import Encoder


class VisionAdapter(nn.Module):
    def __init__(self, config, width, grid):
        super().__init__()
        ref = config['vision_component']
        self.encoder = Encoder(1, METHODS[ref['method']]['family'])
        self.encoder.requires_grad_(not ref['frozen'])
        self.grid = grid
        self.projection = nn.Conv2d(64, width, 1)

    def forward(self, images):
        rgb = F.interpolate(images, (64, 64), mode='bilinear', align_corners=False, antialias=True)
        tokens = self.encoder(rgb.unsqueeze(1) * 2 - 1, levels=True)[-1]
        features = tokens.transpose(1, 2).reshape(len(images), 64, 8, 8)
        return self.projection(F.adaptive_avg_pool2d(features, self.grid))
