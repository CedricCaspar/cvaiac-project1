import torch
import torch.nn.functional as F
import torch.nn as nn

from source.models.model_parts import Encoder, get_encoder_channel_counts, ASPP, DecoderDeeplabV3p, TransformerBlock, LatentsExtractor
class ModelDeepLabV3PlusMultiTask_Selfattention(torch.nn.Module):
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
        
        for task, num_ch in self.outputs_desc.items():
            aspp = ASPP(ch_out_encoder_bottleneck, 256) 
            decoder = DecoderDeeplabV3p(256, ch_out_encoder_4x, num_ch)
            aspps[task] = aspp
            decoders[task] = decoder
            
        self.aspps = nn.ModuleDict(aspps)
        self.decoders = nn.ModuleDict(decoders)
        
        self.transformer_blocks = nn.ModuleList()
        for i in range (cfg.num_transformer_layers):
            self.transformer_blocks.append(TransformerBlock(cfg.num_bins, cfg.num_heads, cfg.expansion))
        
        self.linear = nn.Linear(256, 1)
        self.conv3x3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.decoder_attention = DecoderDeeplabV3p(ch_out_encoder_bottleneck, ch_out_encoder_4x, 256)
        self.extract_latents = LatentsExtractor(cfg.num_bins)
        
        
    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]
        
        out = {}
        offset = 0
        
        for task, num_ch in self.outputs_desc.items():
            
            if(task == "semseg"):
                features_aspp = self.aspps[task](features_lowest)
                predictions_4x, _ = self.decoders[task](features_aspp, features[4])
                predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False)
                out[task] = predictions_1x
                
            else:
                features_4x, _ = self.decoder_attention(features_lowest, features[4])

                queries = self.conv3x3(features_4x)

                #extract latents
                latents = self.extract_latents(features_4x) 
                
                # iterate over transformer blocks
                for block in self.transformer_blocks:
                    latents = block(latents)
                    
                # compute depth values
                depth_values = self.linear(latents)
                depth_values = depth_values.unsqueeze(-1)
                
                # compute similarity
                similarity = torch.einsum("bcij,bnc->bnij", queries, latents)
                
                # compute predictions
                predictions_4x = (F.softmax(similarity, dim=1) * depth_values).sum(dim=1, keepdim=True)
                predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False) 
                
                # exp and clamp to have positive depth values between 0.1 and 300 
                predictions_1x = predictions_1x.exp().clamp(0.1, 300.0)
                current_precition = predictions_1x[:, offset:offset+num_ch, :, :]
                out[task] = current_precition
        
        return out