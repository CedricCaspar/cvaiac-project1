import torch
import torch.nn.functional as F
import torch.nn as nn

from source.models.model_parts import Encoder, get_encoder_channel_counts, ASPP, DecoderDeeplabV3p, TransformerBlock, LatentsExtractor
from source.models.model_parts_selfsem import LatentsExtractorSemSeg

class ModelDeepLabV3PlusMultiTask_Selfsem(torch.nn.Module):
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
        conv3x3_dict = {}
        extract_latents_dict = {}
        transformer_blocks_dict = {}
        linear_dict = {}

        # TODO: Implement aspps and decoders for each task as a ModuleDict.
        
        
        for task, num_ch in self.outputs_desc.items():
            decoder = DecoderDeeplabV3p(ch_out_encoder_bottleneck, ch_out_encoder_4x, 256) #TODO should first num_ch here maybe be 256?
            conv3x3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
            extract_latents_depth = LatentsExtractor(cfg.num_bins)
            extract_latents_semseg = LatentsExtractorSemSeg(cfg.num_bins)
            transformer_blocks = nn.ModuleList()
            for i in range (cfg.num_transformer_layers):
                transformer_blocks.append(TransformerBlock(cfg.num_bins, cfg.num_heads, cfg.expansion))
                
            decoders[task] = decoder
            conv3x3_dict[task] = conv3x3
            transformer_blocks_dict[task] = transformer_blocks
            if (task == "depth"):
                linear = nn.Linear(256, 1)
                linear_dict[task] = linear
                extract_latents_dict[task] = extract_latents_depth
            else:
                linear = nn.Linear(256, 19)
                linear_dict[task] = linear
                extract_latents_dict[task] = extract_latents_semseg
            
            
        self.decoders = nn.ModuleDict(decoders)
        self.conv3x3_dict = nn.ModuleDict(conv3x3_dict)
        self.extract_latents_dict = nn.ModuleDict(extract_latents_dict)
        self.transformer_blocks_dict = nn.ModuleDict(transformer_blocks_dict)
        self.extract_latents_dict = nn.ModuleDict(extract_latents_dict)
        self.linear_dict = nn.ModuleDict(linear_dict)
        

    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]
        
        out = {}
        offset = 0
        
        for task, num_ch in self.outputs_desc.items():
            features_4x, _ = self.decoders[task](features_lowest, features[4])
            queries = self.conv3x3_dict[task](features_4x)
            latents = self.extract_latents_dict[task](features_4x) 
            for block in self.transformer_blocks_dict[task]:
                latents = block(latents)
            
            # compute depth/class values
            values = self.linear_dict[task](latents)
            if task == "depth":
                values = values.unsqueeze(-1)
                similarity = torch.einsum("bcij,bnc->bnij", queries, latents)
                predictions_4x = (F.softmax(similarity, dim=1) * values).sum(dim=1, keepdim=True)
                predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False) 
                predictions_1x = predictions_1x.exp().clamp(0.1, 300.0) 
                current_precition = predictions_1x[:, offset:offset+num_ch, :, :]
                out[task] = current_precition
                offset += num_ch
            elif task == "semseg":
                values = values.unsqueeze(-1)
                softmax_out = F.softmax(values, dim=2)
                softmax_out = softmax_out.permute(0, 2, 1, 3)
                #print("shape of softmax_out: ", softmax_out.shape)
                test = softmax_out.repeat(1, 1, 1, 256)
                out[task] = F.interpolate(test, size=input_resolution, mode='bilinear', align_corners=False)
        return out
