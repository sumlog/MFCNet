import math
import os
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from nets.mamba import Mamba

bn_mom = 0.0003


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False,
                 activate_first=True, inplace=True):
        super(SeparableConv2d, self).__init__()
        self.relu0 = nn.ReLU(inplace=inplace)
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels,
                                   bias=bias)
        self.bn1 = nn.BatchNorm2d(in_channels, momentum=bn_mom)
        self.relu1 = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=bn_mom)
        self.relu2 = nn.ReLU(inplace=True)
        self.activate_first = activate_first

    def forward(self, x):
        if self.activate_first:
            x = self.relu0(x)
        x = self.depthwise(x)
        x = self.bn1(x)
        if not self.activate_first:
            x = self.relu1(x)
        x = self.pointwise(x)
        x = self.bn2(x)
        if not self.activate_first:
            x = self.relu2(x)
        return x


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, strides=1, atrous=None, grow_first=True, activate_first=True,
                 inplace=True):
        super(Block, self).__init__()
        if atrous is None:
            atrous = [1] * 3
        elif isinstance(atrous, int):
            atrous = [atrous] * 3

        # 跳跃连接
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters, momentum=bn_mom)
            self.head_relu = False
        else:
            self.skip = None

        self.grow_first = grow_first
        self.activate_first = activate_first
        if grow_first:
            mid_filters = out_filters
        else:
            mid_filters = in_filters

        # 输入适配
        if in_filters != mid_filters:
            self.input_conv = nn.Conv2d(in_filters, mid_filters, 1, bias=False)
            self.input_bn = nn.BatchNorm2d(mid_filters, momentum=bn_mom)
        else:
            self.input_conv = nn.Identity()
            self.input_bn = nn.Identity()

        self.mamba = Mamba(d_model=mid_filters)

        self.sepconv = SeparableConv2d(
            mid_filters, out_filters, 3, stride=strides,
            padding=1 * atrous[2], dilation=atrous[2],
            bias=False, activate_first=activate_first, inplace=inplace
        )

        self.hook_layer = None

    def forward(self, inp):
        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp

        x = inp
        if self.activate_first:
            x = nn.ReLU(inplace=True)(x)

        x = self.input_conv(x)
        x = self.input_bn(x)
        if not self.activate_first:
            x = nn.ReLU(inplace=True)(x)

        x = self.mamba(x)          # 形状: (B, mid_filters, H, W)
        self.hook_layer = x

        x = self.sepconv(x)
        x += skip
        return x


class Xception(nn.Module):
    def __init__(self, downsample_factor):
        super(Xception, self).__init__()

        if downsample_factor == 8:
            stride_list = [2, 1, 1]
        elif downsample_factor == 16:
            stride_list = [2, 2, 1]
        else:
            raise ValueError('xception.py: output stride=%d is not supported.' % downsample_factor)

        self.conv1 = nn.Conv2d(3, 32, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(32, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(64, momentum=bn_mom)

        self.block1 = Block(64, 128, 2)
        self.block2 = Block(128, 256, stride_list[0], inplace=False)
        self.block3 = Block(256, 728, stride_list[1])

        rate = 16 // downsample_factor
        self.block4 = Block(728, 728, 1, atrous=rate)
        self.block5 = Block(728, 728, 1, atrous=rate)
        self.block6 = Block(728, 728, 1, atrous=rate)
        self.block7 = Block(728, 728, 1, atrous=rate)
        self.block8 = Block(728, 728, 1, atrous=rate)
        self.block9 = Block(728, 728, 1, atrous=rate)
        self.block10 = Block(728, 728, 1, atrous=rate)
        self.block11 = Block(728, 728, 1, atrous=rate)


        self.block12 = Block(728, 1024, stride_list[2], atrous=rate, grow_first=False)

        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1 * rate, dilation=rate, activate_first=False)
        self.mamba_conv3 = Mamba(d_model=1536)

        self.conv4 = SeparableConv2d(1536, 1536, 3, 1, 1 * rate, dilation=rate, activate_first=False)
        self.mamba_conv4 = Mamba(d_model=1536)

        self.conv5 = SeparableConv2d(1536, 2048, 3, 1, 1 * rate, dilation=rate, activate_first=False)
        self.mamba_conv5 = Mamba(d_model=2048)

        self.layers = []

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, input):
        self.layers = []
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.block1(x)
        low_feature_layer_1 = self.block1.hook_layer   # 1/4 下采样

        x = self.block2(x)
        low_feature_layer_2 = self.block2.hook_layer   # 1/8 下采样

        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)

        x = self.conv3(x)
        x = self.mamba_conv3(x)
        x = self.conv4(x)
        x = self.mamba_conv4(x)
        x = self.conv5(x)
        low_feature_layer_3 = self.mamba_conv5(x)

        # 1/4 和 1/8 特征
        return low_feature_layer_1, low_feature_layer_2, low_feature_layer_3


def load_url(url, model_dir='./model_data', map_location=None):
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    filename = url.split('/')[-1]
    cached_file = os.path.join(model_dir, filename)
    if os.path.exists(cached_file):
        return torch.load(cached_file, map_location=map_location)
    else:
        return model_zoo.load_url(url, model_dir=model_dir)


def xception(pretrained=True, downsample_factor=16):
    model = Xception(downsample_factor=downsample_factor)
    if pretrained:
        model.load_state_dict(load_url(
            'https://github.com/bubbliiiing/deeplabv3-plus-pytorch/releases/download/v1.0/xception_pytorch_imagenet.pth'),
            strict=False)
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_tensor = torch.randn(1, 3, 512, 512).to(device)
    model = xception().to(device)
    f4, f8 = model(input_tensor)
    print("1/4 feature shape:", f4.shape)
    print("1/8 feature shape:", f8.shape)