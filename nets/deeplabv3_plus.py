import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile

from nets.xception import xception
from nets.mobilenetv2 import mobilenetv2
from nets.resnet import resnet101
from nets.vmamba import VSSM
from nets.VisionTransformer import MixVisionTransformer
from nets.swinTransformer import swin_tiny_patch4_window7_224
from mmcv.ops import ModulatedDeformConv2dPack


# from ptflops import get_model_complexity_info
# from thop import profile


class MobileNetV2(nn.Module):
    def __init__(self, downsample_factor=8, pretrained=True):
        super(MobileNetV2, self).__init__()
        from functools import partial

        model = mobilenetv2(pretrained)
        self.features = model.features[:-1]

        self.total_idx = len(self.features)
        self.down_idx = [2, 4, 7, 14]

        if downsample_factor == 8:
            for i in range(self.down_idx[-2], self.down_idx[-1]):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=4)
                )
        elif downsample_factor == 16:
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )

    def _nostride_dilate(self, m, dilate):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate // 2, dilate // 2)
                    m.padding = (dilate // 2, dilate // 2)
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x):
        low_level_features = self.features[:4](x)
        x = self.features[4:](low_level_features)
        return low_level_features, x

    # -----------------------------------------#
    
class SpatialAttention(nn.Module):  # Spatial Attention Module
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(4, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        avg_out_x = torch.mean(x, dim=1, keepdim=True)
        max_out_x, _ = torch.max(x, dim=1, keepdim=True)
        avg_out_y = torch.mean(y, dim=1, keepdim=True)
        max_out_y, _ = torch.max(y, dim=1, keepdim=True)
        out = torch.cat([avg_out_x, max_out_x, avg_out_y, max_out_y], dim=1)
        out = self.conv1(out)
        out = self.sigmoid(out)
        return out

# CA
class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h
        return out

# 定义MLP（这里简单示例为两层全连接层）
class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

class NormMLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.mlp = MLP(in_channels, hidden_channels, out_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)          # (B, H, W, C)
        x = self.norm(x)
        x = self.mlp(x)                    # (B, H, W, out_c)
        x = x.permute(0, 3, 1, 2)          # (B, out_c, H, W)
        return x

#   ASPP特征提取模块      (改)
#   利用不同膨胀率的膨胀卷积进行特征提取
# -----------------------------------------#
class CASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1, hidden_channels_mlp=512):
        super(CASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, kernel_size=(3, 1), padding=(6 * rate, 0), dilation=6 * rate, bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 6 * rate), dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3_1 = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=(3, 1), padding=(6 * rate, 0), dilation=6 * rate, bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 6 * rate), dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3_2 = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=(3, 1), padding=(12 * rate, 0), dilation=12 * rate,
                      bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 12 * rate), dilation=12 * rate, bias=True),
            nn.ReLU(inplace=True),
        )
        self.branch4_1 = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=(3, 1), padding=(6 * rate, 0), dilation=6 * rate,
                      bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 6 * rate), dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4_2 = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=(3, 1), padding=(12 * rate, 0), dilation=12 * rate,
                      bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 12 * rate), dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4_3 = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=(3, 1), padding=(18 * rate, 0), dilation=18 * rate,
                      bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 18 * rate), dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.cat = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 4, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.norm_mlp = NormMLP(in_channels=C, hidden_channels=C*2, out_channels=256)

    def forward(self, x):
        [b, c, row, col] = x.size()

        conv1 = self.branch1(x)
        conv2 = self.branch2(x)
        conv3_1 = self.branch3_1(self.cat(x, conv2))
        conv3_2 = self.branch3_2(conv3_1)
        conv4_1 = self.branch4_1(self.cat(x, conv3_2))
        conv4_2 = self.branch4_2(conv4_1)
        conv4_3 = self.branch4_3(conv4_2)

        feature_cat = torch.cat([conv1, conv2, conv3_2, conv4_3], dim=1)
        feature_cat = self.conv_cat(feature_cat)
        feature_out = self.norm_mlp(feature_cat)
        return feature_out


class DeepLab(nn.Module):
    def __init__(self, num_classes, backbone="xception", pretrained=True, downsample_factor=16):
        super(DeepLab, self).__init__()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        self.backbone = xception(downsample_factor=downsample_factor, pretrained=pretrained).to(device)
        in_channels = 2048
        low_level_channels1 = 128
        low_level_channels2 = 256
        low_level_channels3 = 728
        low_level_channels4 = 2048

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=6, dilation=6, bias=True),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.CA = CoordAtt(inp=in_channels, oup=in_channels)
        self.aspp = CASPP(dim_in=256, dim_out=256, rate=16 // downsample_factor)

        self.concat = nn.Sequential(
            nn.Conv2d(256 + 728, 256, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.aspp_conv = nn.Sequential(
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.cat = nn.Sequential(
            nn.Conv2d(256 * 2, 256, 3, 1, padding=1, bias=True),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.cls_conv = nn.Conv2d(256, num_classes, 1, stride=1)

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        low_feature_layer_1, low_feature_layer_2, low_feature_layer_3 = self.backbone(x)# xception

        feat1 = self.conv1(low_feature_layer_1)
        feat2 = F.interpolate(low_feature_layer_2, size=(128, 128), mode='bilinear', align_corners=True)
        feat2 = self.conv3(feat2)

        feat3 = self.conv1(self.aspp(self.CA(low_feature_layer_3)))
        feat3 = self.aspp_conv(feat3)
        feat3 = F.interpolate(feat3, size=(64, 64), mode='bilinear', align_corners=True)

        feat5 = torch.cat([feat1, feat2], dim=1)
        feat5 = self.concat(feat5)

        feat4 = self.concat(torch.cat([feat3, low_feature_layer_2],dim=1))
        feat4 = F.interpolate(feat4, size=(128, 128), mode='bilinear', align_corners=True)

        feature = self.cat(torch.cat([feat4, feat5], dim=1))
        x = self.cls_conv(feature)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)  # 256 -> 512
        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepLab(num_classes=3).to(device)
    # model = resnet50()
    x = torch.randn(4, 3, 512, 512).to(device)
    out = model(x)
    print(out.shape)
    # 计算参数量
    flops, params = profile(model, inputs=(x,))

    print("FLOPs=", str(flops / 1e9) + '{}'.format("G"))
    print("params=", str(params / 1e6) + '{}'.format("M"))
