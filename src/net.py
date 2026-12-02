import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv(in_ch, out_ch):
    # Two 3x3x3 convs, each followed by InstanceNorm + ReLU.
    # InstanceNorm works with batch_size 1-2 (BatchNorm is unstable at that size).
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.ReLU(inplace=True),
    )


class UNet3D(nn.Module):
    """3D U-Net for CT segmentation.

    in_ch:     1 (single CT channel)
    n_class:   5 (background, sacrum, left hip, right hip, femur)
    base:      width of the first level; channels are base, 2*base, 4*base, 8*base, 16*base
               (16 -> 16/32/64/128/256, light enough for a Mac; use 32 on a big GPU)
    Input shape: (N, 1, D, H, W). D, H, W can be any size; skip connections are
    aligned automatically, so no output_padding hacks are needed.
    """

    def __init__(self, in_ch=1, n_class=5, base=16):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16

        # Encoder
        self.enc1 = double_conv(in_ch, c1)
        self.enc2 = double_conv(c1, c2)
        self.enc3 = double_conv(c2, c3)
        self.enc4 = double_conv(c3, c4)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = double_conv(c4, c5)

        # Decoder
        self.up4 = nn.ConvTranspose3d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = double_conv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = double_conv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = double_conv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = double_conv(c1 * 2, c1)

        # 1x1x1 conv -> one logit per class per voxel (no softmax; the loss applies it)
        self.out = nn.Conv3d(c1, n_class, kernel_size=1)

    @staticmethod
    def _match(x, ref):
        # If the input size isn't divisible by 16, pooling floors odd sizes.
        # Resize the upsampled map so it lines up with the skip connection.
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=False)
        return x

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self._match(self.up4(b), e4), e4], dim=1))
        d3 = self.dec3(torch.cat([self._match(self.up3(d4), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self._match(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self._match(self.up1(d2), e1), e1], dim=1))
        return self.out(d1)


if __name__ == "__main__":
    model = UNet3D(in_ch=1, n_class=5, base=16)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    for shape in [(1, 1, 96, 96, 96), (1, 1, 75, 101, 67)]:   # includes odd sizes
        y = model(torch.randn(*shape))
        print(shape, "->", tuple(y.shape))