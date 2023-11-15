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
        
        self.linear = nn.Linear(cfg.num_bins, 1)
        #self.conv2d = nn.Conv2d(256, 1, kernel_size=1)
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
        
        '''print("self.latents.shape:", self.latents.shape)
        test_latents = self.latents.repeat(B, 1, 1)
        print("test_latenst.shape:", test_latents.shape)
        
        similarity = torch.einsum("bcij,bnc->bnij", queries, self.latents.repeat(B, 1, 1))
        print("Shape of similarity:", similarity.shape)
        f_softmax = F.softmax(similarity, dim=1)
        print("Shape of f_softmax:", f_softmax.shape)
        
        print("self.depth_values.shape:", self.depth_values.shape)
        test_depth_values = self.depth_values.repeat(B, 1, 1, 1)
        print("test_depth_values.shape:", test_depth_values.shape)
        
        mult = f_softmax * test_depth_values
        print("Shape of mult:", mult.shape)
        
        sum = mult.sum(dim=1, keepdim=True)
        print("Shape of sum:", sum.shape)'''
        print("----------Features4x--------------")
        print(features_4x)
        print("----------Features4x--------------")
        
        #extract latents
        latents = self.extract_latents(features_4x) #TODO: which of these?

        #latents = self.extract_latents(queries)
        #print("Shape of latents (before transformer blocks):", latents.shape)
        
        #process with transformer blocks
        print("----------BEFORE TRANSFORMER--------------")
        print(latents)
        print("----------BEFORE TRANSFORMER--------------")
        
        for block in self.transformer_blocks:
            latents = block(latents)
        '''print("Shape of queries:", queries.shape)
        print("Shape of latents:", latents.shape)
        
        depth_values = self.linear(latents)
        print("Shape of test:", test.shape)
        print(test)
        test2 = test.unsqueeze(3)
        print("Shape of test2:", test2.shape)
        print(test2)'''
        
        #print("shape of latents:", latents.shape)
        '''latents_reshaped = latents.view(latents.size(0), latents.size(1), 1, 1)  # Reshape to add dummy height and width
        print("Shape of latents_reshaped:", latents_reshaped.shape)
        depth_values = self.conv2d(latents_reshaped)#TODO: project latents to scalar values to obtain depth values
        print("Shape of depth_values:", depth_values.shape)
        depth_values = depth_values.unsqueeze(3)
        
        print("Shape of depth_values (unsqueezed)):", depth_values.shape)'''
        print("----------TransformerOUT--------------")
        print(latents)
        print("----------TransformerOUT--------------")
        
        #print("----------DEPTH_VALUES1--------------")
        #depth_values = self.linear(latents) #[B, N, 1]
        depth_values = latents
        #print(depth_values)
        #print("----------DEPTH_VALUES1--------------")
        
        #print("----------DEPTH_VALUES2--------------")
        depth_values = depth_values.unsqueeze(3) #[B, N, 1, 1]
        #print(depth_values)
        #print("----------DEPTH_VALUES2--------------")
        
        #print("depth_values.shape = ", depth_values.shape)
        #print(depth_values)
        
        #depth_values = torch.mean(latents, dim=-1, keepdim=True)
        #depth_values = depth_values.unsqueeze(3)
        #print("Shape of depth_values:", depth_values.shape)
        #print("Shape of depth_values2:", depth_values2.shape)
        
        
        similarity = torch.einsum("bcij,bnc->bnij", queries, latents) #[B,N,H,W]
        #print("----------SIMILARITY--------------")
        #print(similarity)
        #print("----------SIMILARITY--------------")
        
        #print("Shape of similarity:", similarity.shape)
        #print("Shape of depth_values:", depth_values.shape)

        predictions_4x = (F.softmax(similarity, dim=-1) * depth_values).sum(dim=1, keepdim=True)
        #print("----------PRED4x--------------")
        #print(predictions_4x)
        #print("----------PRED4x--------------")
        predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False)  
        #print("----------PRED1x--------------")
        #print(predictions_1x)
        #print("----------PRED1x--------------")

        
        # given code:
        #similarity = torch.einsum("bcij,bnc->bnij", queries, self.latents.repeat(B, 1, 1))
        #predictions_4x = (F.softmax(similarity, dim=1) * self.depth_values.repeat(B, 1, 1, 1)).sum(dim=1, keepdim=True)
        #predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=False)

        out = {}
        offset = 0

        for task, num_ch in self.outputs_desc.items():
            current_precition = predictions_1x[:, offset:offset+num_ch, :, :]
            out[task] = current_precition
            offset += num_ch
            
        print("----------OUT--------------")
        print(out)
        print("----------OUT_final--------------")

        return out
