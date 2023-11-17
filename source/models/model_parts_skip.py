import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models.resnet as resnet


class DecoderDeeplabV3p_skip(torch.nn.Module):
    def __init__(self, bottleneck_ch, skip_4x_ch, skip_features_ch_list, num_out_ch):
        super(DecoderDeeplabV3p_skip, self).__init__()
        
        self.skip_4x_1x1_conv = torch.nn.Conv2d(skip_4x_ch, 48, kernel_size=1, stride=1, bias=False)
        self.skip_4x_1x1_bn = torch.nn.BatchNorm2d(48)
        self.skip_4x_1x1_relu = torch.nn.ReLU()
        
        skip_1x1_conv_list=[]
        skip_1x1_bn_list=[]
        skip_1x1_relu_list=[]
        
        for i in range(len(skip_features_ch_list)):
            skip_1x1_conv_list.append(torch.nn.Conv2d(skip_features_ch_list[i], 48, kernel_size=1, stride=1, bias=False))
            skip_1x1_bn_list.append(torch.nn.BatchNorm2d(48))
            skip_1x1_relu_list.append(torch.nn.ReLU())
            
        self.skip_1x1_conv_list = torch.nn.ModuleList(skip_1x1_conv_list)
        self.skip_1x1_bn_list = torch.nn.ModuleList(skip_1x1_bn_list)
        self.skip_1x1_relu_list = torch.nn.ModuleList(skip_1x1_relu_list)
        
        self.concat_conv = torch.nn.Conv2d(bottleneck_ch + 48 + 48 * len(skip_features_ch_list), 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.concat_bn = torch.nn.BatchNorm2d(256)
        self.concat_relu = torch.nn.ReLU()
        
        self.concat_conv2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.concat_bn2 = nn.BatchNorm2d(256)
        self.concat_relu2 = nn.ReLU()
        
        self.final_1x1_conv = torch.nn.Conv2d(256, num_out_ch, kernel_size=1, stride=1, bias=False)


    def forward(self, features_bottleneck, features_skip_4x, features_skip_list):
        """
        DeepLabV3+ style decoder
        :param features_bottleneck: bottleneck features of scale > 4 (this should be the output of the ASPP module)
        :param features_skip_4x: features of encoder of scale == 4 (this should be the output of the encoder)
        :return: features with 256 channels and the final tensor of predictions
        """
        
        skip_features_4x = self.skip_4x_1x1_conv(features_skip_4x)
        skip_features_4x = self.skip_4x_1x1_bn(skip_features_4x)
        skip_features_4x = self.skip_4x_1x1_relu(skip_features_4x)
        
        skip_features_list = []
        for i in range(len(features_skip_list)):
            skip_features = self.skip_1x1_conv_list[i](features_skip_list[i])
            skip_features = self.skip_1x1_bn_list[i](skip_features)
            skip_features = self.skip_1x1_relu_list[i](skip_features)
            skip_features_list.append(skip_features)
        

        features_4x = F.interpolate(
            features_bottleneck, scale_factor=4, mode='bilinear', align_corners=False
        )
        
        for i in range(len(skip_features_list)):
            skip_features_list[i] = F.interpolate(
                skip_features_list[i], size=features_skip_4x.shape[2:], mode='bilinear', align_corners=False
            )

        features_concatenated = torch.cat([features_4x, skip_features_4x] + skip_features_list, dim=1)
        
        features_concatenated_3x3 = self.concat_conv(features_concatenated)
        features_concatenated_3x3 = self.concat_bn(features_concatenated_3x3)
        features_concatenated_3x3 = self.concat_relu(features_concatenated_3x3)
        
        features_concatenated_3x3 = self.concat_conv2(features_concatenated_3x3)
        features_concatenated_3x3 = self.concat_bn2(features_concatenated_3x3)
        features_concatenated_3x3 = self.concat_relu2(features_concatenated_3x3)

        
        final_features = self.final_1x1_conv(features_concatenated_3x3);

        return final_features, features_4x
