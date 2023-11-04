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
            self.transformer_blocks.append(TransformerBlock(256, cfg.num_heads, cfg.expansion))
        
        self.linear = nn.Linear(256, 256)
        self.linear2 = nn.Linear(256, 256)
        self.linear3 = nn.Linear(256, 1)
        self.relu = nn.ReLU()
        self.softplus = nn.Softplus()
        #self.latents = nn.Parameter(torch.randn(1, cfg.num_bins, 256), requires_grad=True)
        #depth_values = torch.linspace(0.1, 100.0, cfg.num_bins).view(1, cfg.num_bins, 1, 1)
        #self.depth_values = nn.Parameter(depth_values, requires_grad=False)

    def forward(self, x):
        B, _, H, W = x.shape
        input_resolution = (H, W)

        features = self.encoder(x)

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]

        features_4x, _ = self.decoder(features_lowest, features[4])

        queries = self.conv3x3(features_4x)

        # TODO: Implement the adaptive extraction of bins and depth computation
        # 1. extract "latents" (i.e., learnable bins) with LatentsExtractor
        # 2. process them with a few layers of TrasformerBlocks
        # 3. for each latent, project it to a scalar value to obtain the depth
        #    value each corresponds to (which is learnable based on the image)
        # 4. for each pixel, compute the probabilities that it belongs to one of 
        #    the bins: softmax of the dot product between queries and latents
        # The predefined depth_values and latents, will become learnable and 
        # determined by the specific input

        #extract latents
        latents = self.extract_latents(features_4x) #TODO: which of these?
        
        #should be the features_lowest not features_4x (need to reshape it)
        
        for block in self.transformer_blocks:
            latents = block(latents)

        #depth_values = self.linear(latents) #[B, N, 1]
        #depth_values = self.relu(depth_values)
        #depth_values = self.linear2(depth_values)
        #depth_values = self.relu(depth_values)
        depth_values = self.linear3(latents)
        depth_values = torch.exp(depth_values)
        #maybe add more layers in between to make it more complex with relu and linear, relu and linear
        
        #depth_values = self.relu(depth_values)
        #print("depth_values.shape", depth_values.shape)
        #print(depth_values)
        #depth_values = depth_values.exp()
        #depth_values = depth_values.view(B, -1, 1, 1)
        depth_values = depth_values.unsqueeze(-1)
        #print("depth_values.shape = ", depth_values.shape)
        #print("depth values = ", depth_values)
        #depth_values = depth_values.exp()
        
        #TODO: softplus or exponential (prefer softmax)
        #depth_values = depth_values.unsqueeze(3)
        #depth_values = depth_values.exp()
        #depth_values = self.softplus(depth_values)
        #print("depth_values2.shape", depth_values.shape)
        #print(depth_values)
        
        similarity = torch.einsum("bcij,bnc->bnij", queries, latents) #[B,N,H,W]
        predictions_4x = (F.softmax(similarity, dim=1) * depth_values).sum(dim=1, keepdim=True)
        predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False)  
        #predictions_1x = predictions_1x.exp().clamp(0.1, 300.0)


        out = {}
        offset = 0

        for task, num_ch in self.outputs_desc.items():
            current_precition = predictions_1x[:, offset:offset+num_ch, :, :]
            out[task] = current_precition
            offset += num_ch

        return out
