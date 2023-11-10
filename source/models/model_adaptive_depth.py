import torch
import torch.nn as nn
import torch.nn.functional as F

from source.models.model_parts import Encoder, get_encoder_channel_counts, DecoderDeeplabV3p, TransformerBlock, LatentsExtractor


class ModelAdaptiveDepth(torch.nn.Module):
    def __init__(self, cfg, outputs_desc):
        super().__init__()
        self.outputs_desc = outputs_desc
        ch_out = sum(outputs_desc.values())

        self.encoder = Encoder(
            cfg.model_encoder_name,
            pretrained=cfg.pretrained,
            zero_init_residual=True,
            replace_stride_with_dilation=(False, False, True),
        )

        ch_out_encoder_bottleneck, ch_out_encoder_4x = get_encoder_channel_counts(cfg.model_encoder_name)

        self.decoder = DecoderDeeplabV3p(ch_out_encoder_bottleneck, ch_out_encoder_4x, 256)

        self.conv3x3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        
        self.extract_latents = LatentsExtractor(cfg.num_bins)

        self.transformer_blocks = nn.ModuleList()
        for i in range (cfg.num_transformer_layers):
            self.transformer_blocks.append(TransformerBlock(cfg.num_bins, cfg.num_heads, cfg.expansion))
        
        self.linear = nn.Linear(256, 1)

    def forward(self, x):
        B, _, H, W = x.shape
        input_resolution = (H, W)

        features = self.encoder(x)

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]

        features_4x, _ = self.decoder(features_lowest, features[4])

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

        out = {}
        offset = 0

        for task, num_ch in self.outputs_desc.items():
            current_precition = predictions_1x[:, offset:offset+num_ch, :, :]
            out[task] = current_precition
            offset += num_ch

        return out
