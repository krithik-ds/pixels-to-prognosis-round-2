import torch
import torch.nn.functional as F
from torch import nn


class FP32InstanceNorm3d(nn.Module):
    def __init__(self, c, affine=True):
        super().__init__()
        self.norm = nn.InstanceNorm3d(c, affine=affine)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.norm(x.float()).to(x.dtype)


class SE3D(nn.Module):
    def __init__(self, c, reduction=8):
        super().__init__()
        h = max(1, c // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(c, h, 1),
            nn.ReLU(),
            nn.Conv3d(h, c, 1),
            nn.Sigmoid(),
        )
        for layer in (self.net[1], self.net[3]):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return x * self.net(x)


def conv(a, b, stride=1, k=3):
    m = nn.Conv3d(a, b, k, stride, k // 2, bias=False)
    nn.init.kaiming_normal_(m.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
    return m


class ResBlock3D(nn.Module):
    def __init__(self, cin, cout, se=True, stride=1, zero_init_norm2=True):
        super().__init__()
        self.conv1 = conv(cin, cout, stride)
        self.norm1 = FP32InstanceNorm3d(cout)
        self.conv2 = conv(cout, cout)
        self.norm2 = FP32InstanceNorm3d(cout)
        self.se = SE3D(cout) if se else nn.Identity()
        self.shortcut = (
            conv(cin, cout, stride, 1) if cin != cout or stride != 1 else nn.Identity()
        )
        if zero_init_norm2:
            nn.init.zeros_(self.norm2.norm.weight)

    def forward(self, x):
        y = F.leaky_relu(self.norm1(self.conv1(x)))
        return F.leaky_relu(self.shortcut(x) + self.se(self.norm2(self.conv2(y))))


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.proj = conv(cin, cout, k=1)
        self.block = nn.Sequential(
            conv(cout + cskip, cout), FP32InstanceNorm3d(cout), nn.LeakyReLU(0.01)
        )

    def forward(self, x, skip):
        x = F.interpolate(
            self.proj(x), scale_factor=2, mode="trilinear", align_corners=False
        )
        assert x.shape == skip.shape
        return self.block(torch.cat([x, skip], 1)) + x


class ResEncUNet(nn.Module):
    def __init__(
        self,
        in_ch=4,
        out_ch=3,
        channels=(32, 64, 128, 256, 320),
        se=True,
        ds=True,
        zero_init_norm2=True,
    ):
        super().__init__()
        c = channels
        assert len(c) in (4, 5)
        self.encoder = nn.ModuleList(
            ResBlock3D(c[i - 1] if i else in_ch, v, se, 2 if i else 1, zero_init_norm2)
            for i, v in enumerate(c)
        )
        self.decoder = nn.ModuleList(
            UpBlock(c[i + 1], c[i], c[i]) for i in reversed(range(len(c) - 1))
        )
        self.presence = nn.Linear(2 * c[-1], 1)
        self.head = nn.Conv3d(c[0], out_ch, 1)
        nn.init.zeros_(self.head.bias)
        self.ds = nn.Conv3d(c[1], out_ch, 1) if ds else None
        if ds:
            nn.init.zeros_(self.ds.bias)

    def forward(self, x):
        features = []
        aux = []
        for layer in self.encoder:
            x = layer(x)
            features.append(x)
        pooled = torch.cat([x.mean((2, 3, 4)), x.amax((2, 3, 4))], 1)
        presence = self.presence(pooled).flatten()
        for i, layer in enumerate(self.decoder):
            x = layer(x, features[-2 - i])
            if i == len(self.decoder) - 2 and self.ds is not None:
                aux.append(self.ds(x))
        return {"main": self.head(x), "ds": aux, "presence": presence}


def build_model_from_cfg(cfg):
    m = cfg.model
    return ResEncUNet(channels=m.channels, se=m.se, zero_init_norm2=m.zero_init_norm2)
