import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.xception import xception
from nets.mobilenetv2 import mobilenetv2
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


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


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


#   ASPP特征提取模块      (改)
#   利用不同膨胀率的膨胀卷积进行特征提取
# -----------------------------------------#
class ASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):
        super(ASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            # nn.Conv2d(dim_out * 2, dim_out, 3, 1, padding=6 * rate, dilation=6 * rate, bias=True),
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=(3, 1), padding=(6 * rate, 0), dilation=6 * rate, bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 6 * rate), dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            # nn.Conv2d(dim_out * 2, dim_out, 3, 1, padding=12 * rate, dilation=12 * rate, bias=True),
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=(3, 1), padding=(12 * rate, 0), dilation=12 * rate, bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 12 * rate), dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            # nn.Conv2d(dim_out * 2, dim_out, 3, 1, padding=18 * rate, dilation=18 * rate, bias=True),
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=(3, 1), padding=(18 * rate, 0), dilation=18 * rate, bias=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=(1, 3), padding=(0, 18 * rate), dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.branch5 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True)
        )

        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.pre_conv = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        [b, c, row, col] = x.size()
        # -----------------------------------------#
        #   一共五个分支
        # -----------------------------------------#
        conv1x1 = self.branch1(x)
        conv_pre = self.pre_conv(x)
        conv3x3_1 = self.branch2(torch.cat([conv1x1, conv_pre], dim=1))
        conv3x3_2 = self.branch3(torch.cat([conv3x3_1, conv_pre], dim=1))
        conv3x3_3 = self.branch4(torch.cat([conv3x3_2, conv_pre], dim=1))

        # -----------------------------------------#
        #   第五个分支，全局平均池化+卷积
        # -----------------------------------------#
        global_feature = torch.mean(x, 2, True)
        global_feature = torch.mean(global_feature, 3, True)
        global_feature = self.branch5(global_feature)
        global_feature = F.interpolate(global_feature, (row, col), None, 'bilinear', True)

        # -----------------------------------------#
        #   将五个分支的内容堆叠起来
        #   然后1x1卷积整合特征。
        # -----------------------------------------#
        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        result = self.conv_cat(feature_cat)
        return result


class DeepLab(nn.Module):
    def __init__(self, num_classes, backbone="xception", pretrained=True, downsample_factor=16):
        super(DeepLab, self).__init__()

        if backbone == "xception":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征1    [256,256,128]
            #   浅层特征2    [128,128,256]
            #   浅层特征3    [64,64,728]
            #   浅层特征4    [32,32,2048]
            #   主干部分    [32,32,2048]
            # ----------------------------------#
            self.backbone = xception(downsample_factor=downsample_factor, pretrained=pretrained)
            in_channels = 2048
            low_level_channels1 = 128
            low_level_channels2 = 256
            low_level_channels3 = 728
            low_level_channels4 = 2048
        elif backbone == "mobilenet":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,24]
            #   主干部分    [30,30,320]
            # ----------------------------------#
            self.backbone = MobileNetV2(downsample_factor=downsample_factor, pretrained=pretrained)
            in_channels = 320
            low_level_channels = 24
        else:
            raise ValueError('Unsupported backbone - `{}`, Use mobilenet, xception.'.format(backbone))

        # -----------------------------------------#
        #   ASPP特征提取模块
        #   利用不同膨胀率的膨胀卷积进行特征提取
        # -----------------------------------------#

        self.CA = CoordAtt(inp=in_channels, oup=in_channels)
        self.aspp = ASPP(dim_in=in_channels, dim_out=256, rate=16 // downsample_factor)

        # cff模块
        self.cff = nn.Sequential(
            nn.Conv2d(low_level_channels3, 48, 3, 1, padding=6, dilation=6, bias=True),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        # ----------------------------------#
        #   浅层特征边
        # ----------------------------------#
        self.shortcut_conv1 = nn.Sequential(
            nn.Conv2d(low_level_channels1, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.shortcut_conv2 = nn.Sequential(
            nn.Conv2d(low_level_channels2, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.shortcut_conv3 = nn.Sequential(
            nn.Conv2d(low_level_channels3, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.shortcut_conv4 = nn.Sequential(
            nn.Conv2d(low_level_channels4, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        # self.cat_conv = nn.Sequential(
        #     nn.Conv2d(48 + 256, 256, 3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.5),
        #
        #     nn.Conv2d(256, 256, 3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #
        #     nn.Dropout(0.1),
        # )

        self.cff_conv = nn.Sequential(
            nn.Conv2d(48 + 48, 48, 3, stride=1, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        self.cat_conv = nn.Sequential(
            nn.Conv2d(48 + 256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        self.cat_conv1 = nn.Sequential(
            nn.Conv2d(48 + 256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        
            nn.Conv2d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        
            nn.Dropout(0.1),
        )
        self.cls_conv = nn.Conv2d(256, num_classes, 1, stride=1)

    def forward(self, x):
        H, W = x.size(2), x.size(3)
        # -----------------------------------------#
        #   获得两个特征层
        #   low_level_features: 浅层特征-进行卷积处理
        #   x : 主干部分-利用ASPP结构进行加强特征提取
        # -----------------------------------------#
        low_feature_layer_1, low_feature_layer_2, low_feature_layer_3, low_feature_layer_4, x = self.backbone(x)
        x = self.CA(x)
        x = self.aspp(x)

        # low_level_features1 = self.shortcut_conv1(low_feature_layer_1)
        low_level_features2 = self.shortcut_conv2(low_feature_layer_2)
        low_level_features3 = self.shortcut_conv3(low_feature_layer_3)
        # low_level_features4 = self.shortcut_conv4(low_feature_layer_4)

        cff = F.interpolate(low_feature_layer_3, size=(low_level_features2.size(2), low_level_features2.size(3)),
                            mode='bilinear', align_corners=True)
        cff = self.cff(cff)
        cff = self.cff_conv(torch.cat([low_level_features2, cff], dim=1))

        # -----------------------------------------#
        #   将加强特征边上采样
        #   与浅层特征堆叠后利用卷积进行特征提取
        # -----------------------------------------#


        x = F.interpolate(x, size=(low_level_features3.size(2), low_level_features3.size(3)), mode='bilinear',
                          align_corners=True)  # 32 -> 64
        
        x = self.cat_conv(torch.cat((x, low_level_features3), dim=1))
        
        x = F.interpolate(x, size=(low_level_features2.size(2), low_level_features2.size(3)), mode='bilinear',
                          align_corners=True)  # 128 -> 256
        x = self.cat_conv(torch.cat((x, cff), dim=1))
        
        x = self.cls_conv(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)  # 256 -> 512
        return x


if __name__ == "__main__":
    model = DeepLab(num_classes=3)
    # model = resnet50()
    x = torch.randn(4, 3, 512, 512)

    # 计算参数量
#     macs, params = profile(model, inputs=(x,))

#     print(f"macs = {macs / 1e9}G")
#     print(f"params = {params / 1e6}M")
    # out = model(x)
    # print(out.shape)
