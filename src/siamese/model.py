import torch
import torch.nn as nn
import torchvision.models as models

class SiameseResNet50(nn.Module):
    """Dual-stream shared ResNet-50 encoder for binary flood change detection."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Shared encoder stages
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # 256 ch, /4
        self.layer2 = resnet.layer2  # 512 ch, /8
        self.layer3 = resnet.layer3  # 1024 ch, /16

        # Lightweight decoder fusing |F_post - F_pre|
        self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(1024, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.up2 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True)
        )
        self.head = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)
        )

    def encode(self, x):
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return f1, f2, f3

    def forward(self, pre_img, post_img):
        pre_f1, pre_f2, pre_f3 = self.encode(pre_img)
        post_f1, post_f2, post_f3 = self.encode(post_img)

        d1 = torch.abs(post_f1 - pre_f1)
        d2 = torch.abs(post_f2 - pre_f2)
        d3 = torch.abs(post_f3 - pre_f3)

        x = self.up3(d3)
        x = self.dec2(torch.cat([x, d2], dim=1))
        x = self.up2(x)
        x = self.dec1(torch.cat([x, d1], dim=1))
        return self.head(x)
