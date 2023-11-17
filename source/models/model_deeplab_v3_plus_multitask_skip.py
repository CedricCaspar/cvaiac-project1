import torch
import torch.nn.functional as F
import torch.nn as nn

from source.models.model_parts import Encoder, get_encoder_channel_counts, ASPP
from source.models.model_parts_skip import DecoderDeeplabV3p_skip

class ModelDeepLabV3PlusMultiTaskSKIP(torch.nn.Module):
    def __init__(self, cfg, outputs_desc):
        super().__init__()
        self.outputs_desc = outputs_desc

        self.encoder = Encoder(
            cfg.model_encoder_name,
            pretrained=cfg.pretrained,
            zero_init_residual=True,
            replace_stride_with_dilation=(False, False, True),
        )

        ch_out_encoder_bottleneck, ch_out_encoder_4x = get_encoder_channel_counts(cfg.model_encoder_name)
        aspps = {}
        decoders = {}
        
        ch_out_encoder_list = []
        ch_out_encoder_list.append(3)
        ch_out_encoder_list.append(64)
        ch_out_encoder_list.append(128)
        ch_out_encoder_list.append(512)
        
        for task, num_ch in self.outputs_desc.items():
            aspp = ASPP(ch_out_encoder_bottleneck, 256)
            decoder = DecoderDeeplabV3p_skip(256, ch_out_encoder_4x, ch_out_encoder_list, num_ch)
            aspps[task] = aspp
            decoders[task] = decoder
            
        self.aspps = nn.ModuleDict(aspps)
        self.decoders = nn.ModuleDict(decoders)
        

    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)
        #print("features[1].shape: ", features[1].shape)
        #print("features[2].shape: ", features[2].shape)
        #print("features[4].shape: ", features[4].shape)
        #print("features[8].shape: ", features[8].shape)
        #print("features[16].shape: ", features[16].shape)

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]
        
        # add all skip features to a list
        skip_features_list = []
        skip_features_list.append(features[1])
        skip_features_list.append(features[2])
        skip_features_list.append(features[8])
        skip_features_list.append(features[16])
        
        out = {}
        
        for task in self.outputs_desc.keys():
            features_aspp = self.aspps[task](features_lowest)
            predictions_4x, _ = self.decoders[task](features_aspp, features[4], skip_features_list)
            predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False)
            if(task == "depth"):
                predictions_1x = predictions_1x.exp().clamp(0.1, 300.0)
            out[task] = predictions_1x
        

        # TODO: implement the forward pass for each task as in the previous exercise.
        # However, now task's aspp and decoder need to be forwarded separately.
        
        return out
