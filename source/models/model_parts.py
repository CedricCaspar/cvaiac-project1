import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models.resnet as resnet


class BasicBlockWithDilation(torch.nn.Module):
    """Workaround for prohibited dilation in BasicBlock in 0.4.0"""
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlockWithDilation, self).__init__()
        if norm_layer is None:
            norm_layer = torch.nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        self.conv1 = resnet.conv3x3(inplanes, planes, stride=stride)
        self.bn1 = norm_layer(planes)
        self.relu = torch.nn.ReLU()
        self.conv2 = resnet.conv3x3(planes, planes, dilation=dilation)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


_basic_block_layers = {
    'resnet18': (2, 2, 2, 2),
    'resnet34': (3, 4, 6, 3),
}


def get_encoder_channel_counts(encoder_name):
    is_basic_block = encoder_name in _basic_block_layers
    ch_out_encoder_bottleneck = 512 if is_basic_block else 2048
    ch_out_encoder_4x = 64 if is_basic_block else 256
    return ch_out_encoder_bottleneck, ch_out_encoder_4x


class Encoder(torch.nn.Module):
    def __init__(self, name, **encoder_kwargs):
        super().__init__()
        encoder = self._create(name, **encoder_kwargs)
        del encoder.avgpool
        del encoder.fc
        self.encoder = encoder

    def _create(self, name, **encoder_kwargs):
        if name not in _basic_block_layers.keys():
            fn_name = getattr(resnet, name)
            model = fn_name(**encoder_kwargs)
        else:
            # special case due to prohibited dilation in the original BasicBlock
            pretrained = encoder_kwargs.pop('pretrained', False)
            progress = encoder_kwargs.pop('progress', True)
            model = resnet._resnet(
                name, BasicBlockWithDilation, _basic_block_layers[name], pretrained, progress, **encoder_kwargs
            )

        replace_stride_with_dilation = encoder_kwargs.get('replace_stride_with_dilation', (False, False, False))
        assert len(replace_stride_with_dilation) == 3
        if replace_stride_with_dilation[0]:
            model.layer2[0].conv2.padding = (2, 2)
            model.layer2[0].conv2.dilation = (2, 2)
        if replace_stride_with_dilation[1]:
            model.layer3[0].conv2.padding = (2, 2)
            model.layer3[0].conv2.dilation = (2, 2)
        if replace_stride_with_dilation[2]:
            model.layer4[0].conv2.padding = (2, 2)
            model.layer4[0].conv2.dilation = (2, 2)
        return model

    def update_skip_dict(self, skips, x, sz_in):
        rem, scale = sz_in % x.shape[3], sz_in // x.shape[3]
        assert rem == 0
        skips[scale] = x

    def forward(self, x):
        """
        DeepLabV3+ style encoder
        :param x: RGB input of reference scale (1x)
        :return: dict(int->Tensor) feature pyramid mapping downscale factor to a tensor of features
        """
        out = {1: x}
        sz_in = x.shape[3]

        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        x = self.encoder.relu(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.maxpool(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer1(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer2(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer3(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer4(x)
        self.update_skip_dict(out, x, sz_in)

        return out


class DecoderDeeplabV3p(torch.nn.Module):
    def __init__(self, bottleneck_ch, skip_4x_ch, num_out_ch):
        super(DecoderDeeplabV3p, self).__init__()

        # TODO: Implement a proper decoder with skip connections instead of the following
        #self.features_to_predictions = torch.nn.Conv2d(bottleneck_ch, num_out_ch, kernel_size=1, stride=1)
        
        # previously all of it was num_out_ch 
        self.skip_4x_1x1_conv = torch.nn.Conv2d(skip_4x_ch, 48, kernel_size=1, stride=1, bias=False)
        self.skip_4x_1x1_bn = torch.nn.BatchNorm2d(48)
        self.skip_4x_1x1_relu = torch.nn.ReLU()
        
        self.concat_conv = torch.nn.Conv2d(bottleneck_ch + 48, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.concat_bn = torch.nn.BatchNorm2d(256)
        self.concat_relu = torch.nn.ReLU()
        
        self.concat_conv2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.concat_bn2 = nn.BatchNorm2d(256)
        self.concat_relu2 = nn.ReLU()
        
        self.final_1x1_conv = torch.nn.Conv2d(256, num_out_ch, kernel_size=1, stride=1, bias=False)
        #self.final_1x1_bn = torch.nn.BatchNorm2d(num_out_ch)
        #self.final_1x1_conv_1x1_relu = torch.nn.ReLU()


    def forward(self, features_bottleneck, features_skip_4x):
        """
        DeepLabV3+ style decoder
        :param features_bottleneck: bottleneck features of scale > 4 (this should be the output of the ASPP module)
        :param features_skip_4x: features of encoder of scale == 4 (this should be the output of the encoder)
        :return: features with 256 channels and the final tensor of predictions
        """
        # TODO: Implement a proper decoder with skip connections instead of the following; keep returned
        #       tensors in the same order and of the same shape.
        
        skip_features = self.skip_4x_1x1_conv(features_skip_4x)
        skip_features = self.skip_4x_1x1_bn(skip_features)
        skip_features = self.skip_4x_1x1_relu(skip_features)

        features_4x = F.interpolate(
            features_bottleneck, scale_factor=4, mode='bilinear', align_corners=False
        )
        features_concatenated = torch.cat((features_4x, skip_features), dim=1)
        
        features_concatenated_3x3 = self.concat_conv(features_concatenated)
        features_concatenated_3x3 = self.concat_bn(features_concatenated_3x3)
        features_concatenated_3x3 = self.concat_relu(features_concatenated_3x3)
        
        features_concatenated_3x3 = self.concat_conv2(features_concatenated_3x3)
        features_concatenated_3x3 = self.concat_bn2(features_concatenated_3x3)
        features_concatenated_3x3 = self.concat_relu2(features_concatenated_3x3)
        
        #features_concatenated_3x3_upsampled = F.interpolate(features_concatenated_3x3, scale_factor=4, mode='bilinear', align_corners=False)
        
        final_features = self.final_1x1_conv(features_concatenated_3x3);
        #final_features = self.final_1x1_bn(final_features);
        #final_features = self.final_1x1_conv_1x1_relu(final_features);
        

        #predictions_4x = self.features_to_predictions(features_4x)
        #return predictions_4x, features_4x
        return final_features, features_4x


class ASPPpart(torch.nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(),
        )


class ASPP(torch.nn.Module):
    def __init__(self, in_channels, out_channels, rates=(3, 6, 9)):
        super().__init__()
        # TODO: Implement ASPP properly instead of the following
        #self.conv_out = ASPPpart(in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1)
        # convolutional layers
        internal_channels = 256 #previously it was all set to out_channels
        self.aspp1 = ASPPpart(in_channels, internal_channels, kernel_size=1, stride=1, padding=0, dilation=1)
        self.aspp2 = ASPPpart(in_channels, internal_channels, kernel_size=3, stride=1, padding=rates[0], dilation=rates[0])
        self.aspp3 = ASPPpart(in_channels, internal_channels, kernel_size=3, stride=1, padding=rates[1], dilation=rates[1])
        self.aspp4 = ASPPpart(in_channels, internal_channels, kernel_size=3, stride=1, padding=rates[2], dilation=rates[2])
        
        # pooling layer
        self.pool_1 = nn.AdaptiveAvgPool2d(1)
        self.pool_2 = ASPPpart(in_channels, internal_channels, kernel_size=1, stride=1, padding=0, dilation=1)
    
        #self.pool = nn.AdaptiveAvgPool2d(1)
        
        # final 1x1 convolution
        self.final_conv = nn.Conv2d(5*internal_channels, out_channels, 1, bias=False)
        self.final_bn = nn.BatchNorm2d(out_channels)
        self.final_relu = nn.ReLU()
        

        
        
    def forward(self, x):
        # TODO: Implement ASPP properly instead of the following
        #out = self.conv_out(x)
        aspp1 = self.aspp1(x)
        aspp2 = self.aspp2(x)
        aspp3 = self.aspp3(x)
        aspp4 = self.aspp4(x)
        pool = self.pool_1(x)
        pool = self.pool_2(pool)
        
        h, w = x.size(2), x.size(3)
        pool = nn.functional.interpolate(pool, size=(h, w), mode='bilinear', align_corners=False)
        
        #print("aspp1.shape = ", aspp1.shape)
        #print("aspp2.shape = ", aspp2.shape)
        #print("aspp3.shape = ", aspp3.shape)
        #print("aspp4.shape = ", aspp4.shape)
        #print("pool.shape = ", pool.shape)
        
        x = torch.cat([aspp1, aspp2, aspp3, aspp4, pool], dim=1)
        
        out = self.final_conv(x)
        out = self.final_bn(out)
        out = self.final_relu(out)
        
        return out


class MLP(torch.nn.Module):
    def __init__(self, dim, expansion):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj1 = nn.Linear(dim, int(dim * expansion))
        self.act = nn.GELU()
        self.proj2 = nn.Linear(int(dim * expansion), dim)

    def forward(self, x):
        """
        MLP with pre-normalization with one hidden layer
        :param x: batched tokens with dimesion dim (B,N,C)
        :return: tensor (B,N,C)
        """
        x = self.norm(x)
        x = self.proj1(x)
        x = self.act(x)
        x = self.proj2(x)
        return x


class SelfAttention(torch.nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.out = nn.Linear(dim, dim)
        self.temperature = 1.0
        self.dropout = nn.Dropout(dropout)

        # TODO: Implement self attention, you need a projection
        # and the normalization layer
        
        # Layer normalization for query, key, and value
        #self.normalize_q = nn.LayerNorm(dim)
        #self.normalize_k = nn.LayerNorm(dim)
        #self.normalize_v = nn.LayerNorm(dim)
        
        self.normalize_x = nn.LayerNorm(dim)
        
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        
    def forward(self, x, pos_embed):
        """
        Pre-normalziation style self-attetion
        :param x: batched tokens with dimesion dim (B,N,C)
        :param pos_embed: batched positional with shape (B, N, C)
        :return: tensor processed with output shape same as input
        """
        B, N, C = x.shape
        #print("----------X--------------")
        #print(x)
        #print("----------X--------------")

        # TODO: Implement self attention, you need:
        # 1. obtain query, key, value
        # 2. if positional embed is not none add to the query tensor
        # 3. compute the similairty between query and key (dot product)
        # 4. obtain the convex combination of the values based on softmax of similarity
        # Remember that the num_heads speciifc the number of indepdendt heads to unpack
        # the operation in. Namely 2 heads, means that the channels are unpacked into 
        # 2 independent: something.reshape(B, N, self.num_heads, C // self.num_heads)
        # and rearrange accordingly to perform the operation such that you work only with
        # N and self.dim // self.num_heads
        # Remember that also the positional embedding needs to follow a similar rearrangement
        # to be consistent with the shapes of the query
        # Remember to rearrange the output tensor such that the output shape is B N C again
        
        x_normalized = self.normalize_x(x)
        #x_normalized = nn.LayerNorm([N,C])(x)     #TODO: Which of these?
        #x_normalized = nn.LayerNorm(C)(x)
        
        #x_normalized_q = self.normalize_q(x)
        #x_normalized_k = self.normalize_k(x)
        #x_normalized_v = self.normalize_v(x)
           
        q = self.query(x_normalized) #[B, N, C]
        k = self.key(x_normalized) #[B, N, C]
        v = self.value(x_normalized) #[B, N, C]
        
        if pos_embed is not None:
            q = q + pos_embed
        
        # Rearange the tensors to have the shape (B, N, num_heads, C // num_heads)
        q = q.reshape(B, N, self.num_heads, C // self.num_heads) #[B, N, num_heads, C // num_heads]
        k = k.reshape(B, N, self.num_heads, C // self.num_heads) #[B, N, num_heads, C // num_heads]
        v = v.reshape(B, N, self.num_heads, C // self.num_heads) #[B, N, num_heads, C // num_heads]
        
        # B num_heads N C//num_heads
        
        # Permute the tensors such that they have shape q:(B, num_heads, N, C // num_heads), k:(B,num_heads, C // num_heads, N), v:(B, num_heads, N, C // num_heads)
        # such that the matrix multiplication can be performed
        q = q.permute(0, 2, 1, 3) #[B, num_heads, N, C // num_heads]
        k = k.permute(0, 2, 1, 3) #[B, num_heads, N, C // num_heads]
        v = v.permute(0, 2, 1, 3) #[B, num_heads, N, C // num_heads]
        
        #reshape again
        #q = q.reshape(B*self.num_heads, N, C // self.num_heads) #[B*num_heads, N, C // num_heads]
        #k = k.reshape(B*self.num_heads, N, C // self.num_heads) #[B*num_heads, N, C // num_heads]
        #v = v.reshape(B*self.num_heads, N, C // self.num_heads) #[B*num_heads, N, C // num_heads]
        #TODO delete this
        # compute similarity
        
        #print("q.shape = ", q.shape)
        #print("k.shape = ", k.shape)
        #print(q)
        #print(k)
        #print("C = ", C)
        #k_transpose = k.transpose(-2,-1) #[B*num_heads, C // num_heads, N]
        
        # TODO: use einsum instead of matmul
        #similarity = torch.matmul(q, k.transpose(-2,-1)) / ((C//self.num_heads) ** 0.5); #[B*num_heads, N, N]
        #similarity = torch.einsum("bhik,bhjk->bhij", q, k) / ((C//self.num_heads) ** 0.5); #[B*num_heads, N, N]
        similarity = torch.einsum("bhik,bhjk->bhij", q, k) / ((C//self.num_heads) ** 0.5); #[B*num_heads, N, N]
        #similarity = torch.matmul(q, k) / ((C//self.num_heads) ** 0.5); #[B*num_heads, N, N]
        #similarity = q.matmul(k.transpose(-2,-1)) / ((C//self.num_heads) ** 0.5); 
        #print("similarity.shape = ", similarity.shape)
        #print(similarity) HERE ALSO NANs
        
        # compute softmax of similarity
        softmax_similarity = torch.nn.functional.softmax(similarity, dim=-1)
        
        # compute the convex combination of the values based on softmax of similarity
        # TODO: use einsum instead of matmul
        #out = torch.matmul(softmax_similarity, v) #is these here in the correct dimension #[B*num_heads, N, C // num_heads]
        out = torch.einsum("bhij,bhjk->bhik", softmax_similarity, v) #[B*num_heads, N, C // num_heads]
        #out = softmax_similarity.matmul(v)
        # Rearange the tensors to have the shape (B, N, C)
        #print("(before reshaping) out.shape = ", out.shape)
        #out = out.contiguous() #TODO: do we need this?
        #out = out.reshape(B, self.num_heads, N, C // self.num_heads)
        out = out.permute(0, 2, 1, 3).contiguous()
        out = out.view(B, -1, C)
        #print("(after reshaping / before last linear layer) out.shape = ", out.shape)
        # apply final linear layer to the softmax_similiartiy
        out = self.out(out)
        #x = self.out(x)
        #print("out.shape = ", out.shape) #HERE WE HAVE NANs
        #print(out)
        #print("----------OUT--------------")
        #print(out)
        #print("----------OUT--------------")
        
        return out


class TransformerBlock(torch.nn.Module):
    def __init__(self, dim, num_heads=4, expansion=4):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = dim
        self.mlp = MLP(dim, expansion=expansion)
        self.attn = SelfAttention(dim=dim, num_heads=num_heads)

    def forward(self, x, pos_embed=None):
        x = self.attn(x, pos_embed) + x
        x = self.mlp(x) + x
        return x

    

class LatentsExtractor(torch.nn.Module):
    def __init__(self, num_latents: int = 256):
        super().__init__()
        edge = num_latents ** 0.5
        assert edge.is_integer(), "Remeber to give num_bins a number whose sqrt is still an integere, e.g., 256"
        self.edge = int(edge)
    
    def forward(self, x):
        B, C = x.shape[:2]
        x_down = F.interpolate(x, size=(self.edge, self.edge), mode="bilinear", align_corners=False)
        x_down_flat = x_down.permute(0, 2, 3, 1).view(B, self.edge*self.edge, C)
        return x_down_flat
    
