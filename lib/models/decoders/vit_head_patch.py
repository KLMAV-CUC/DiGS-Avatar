import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Tuple, Optional

class VitHead(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                # num_patches: int, #
                 deconv_out_channels: Optional[Sequence[int]] = (256, 256, 256),
                 deconv_kernel_sizes: Optional[Sequence[int]] = (4, 4, 4),
                 conv_out_channels: Optional[Sequence[int]] = None,
                 conv_kernel_sizes: Optional[Sequence[int]] = None,
                 ):
        super(VitHead, self).__init__()

        self.in_channels = in_channels # Store for later check
        self.out_channels = out_channels
        # self.num_patches = num_patches # Store for later use

        # Calculate spatial dimensions from num_patches
        # spatial_size = int(num_patches**0.5)
        # if spatial_size * spatial_size != num_patches:
        #      raise ValueError(f"num_patches ({num_patches}) is not a perfect square, cannot reshape to 2D spatial.")
        # self.spatial_h = spatial_size
        # self.spatial_w = spatial_size
        # print(f"VitHead initialized for spatial size {self.spatial_h}x{self.spatial_w} from {self.num_patches} patches.")


        if deconv_out_channels:
            if deconv_kernel_sizes is None or len(deconv_out_channels) != len(deconv_kernel_sizes):
                raise ValueError(
                    '"deconv_out_channels" and "deconv_kernel_sizes" should '
                    'be integer sequences with the same length. Got '
                    f'mismatched lengths {deconv_out_channels} and '
                    f'{deconv_kernel_sizes}')

            # self.in_channels (Neck decoder_embed_dim)
            self.deconv_layers = self._make_deconv_layers(
                in_channels=self.in_channels, # self.in_channels
                layer_out_channels=deconv_out_channels,
                layer_kernel_sizes=deconv_kernel_sizes,
            )
            in_channels_for_conv = deconv_out_channels[-1] # conv_layers
        else:
            self.deconv_layers = nn.Identity()
            in_channels_for_conv = self.in_channels # deconv conv


        if conv_out_channels:
            if conv_kernel_sizes is None or len(conv_out_channels) != len(conv_kernel_sizes):
                raise ValueError(
                    '"conv_out_channels" and "conv_kernel_sizes" should '
                    'be integer sequences with the same length. Got '
                    f'mismatched lengths {conv_out_channels} and '
                    f'{conv_kernel_sizes}')

            self.conv_layers = self._make_conv_layers(
                in_channels=in_channels_for_conv, # Implementation note.
                layer_out_channels=conv_out_channels,
                layer_kernel_sizes=conv_kernel_sizes)
            in_channels_for_cls = conv_out_channels[-1] # cls_seg
        else:
            self.conv_layers = nn.Identity()
            in_channels_for_cls = in_channels_for_conv # conv cls_seg deconv

        self.cls_seg = nn.Conv2d(in_channels_for_cls, out_channels, kernel_size=1) # Implementation note.

    def _make_conv_layers(self, in_channels: int,
                          layer_out_channels: Sequence[int],
                          layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create convolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            padding = (kernel_size - 1) // 2
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding))
            layers.append(nn.InstanceNorm2d(out_channels))
            layers.append(nn.SiLU(inplace=True))
            in_channels = out_channels

        return nn.Sequential(*layers)

    # def _make_deconv_layers(self, in_channels: int,
    #                         layer_out_channels: Sequence[int],
    #                         layer_kernel_sizes: Sequence[int]) -> nn.Module:
    #     """Create deconvolutional layers by given parameters."""
    #     layers = []
    #     for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
    #         if kernel_size == 4:
    #             padding = 1
    #             output_padding = 0
    #         elif kernel_size == 3:
    #             padding = 1
    #             output_padding = 1
    #         elif kernel_size == 2:
    #             padding = 0
    #             output_padding = 0
    #         else:
    #             raise ValueError(f'Unsupported kernel size {kernel_size} for deconvolutional layers')

    #         layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=2, padding=padding, output_padding=output_padding, bias=False))
    #         layers.append(nn.InstanceNorm2d(out_channels))
    #         layers.append(nn.SiLU(inplace=True))
    #         in_channels = out_channels

    #     return nn.Sequential(*layers)
    # def _make_deconv_layers(self, in_channels: int,
    #                     layer_out_channels: Sequence[int],
    #                     layer_kernel_sizes: Sequence[int]) -> nn.Module:
    #     """Create deconvolutional layers by given parameters."""
    #     layers = []
    # #
    #     if len(layer_out_channels) != len(layer_kernel_sizes):
    #         raise ValueError(
    #             f'deconv_out_channels (len {len(layer_out_channels)}) and '
    #             f'deconv_kernel_sizes (len {len(layer_kernel_sizes)}) must have the same length.')

    #     for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):

    # #
    # # 1.
    # # 'nearest' 'bilinear' Bilinear 
    #         layers.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True))

    # # 2.
    # # kernel_size (yaml 3)
    # # H/W, padding = (kernel_size - 1) // 2
    #         padding = (kernel_size - 1) // 2
    #         layers.append(nn.Conv2d(
    #             in_channels, 
    #             out_channels, 
    #             kernel_size=kernel_size, 
    #             stride=1, 
    #             padding=padding, 
    # bias=False # InstanceNorm
    #         ))
    # #

    # # ()
    #         # if kernel_size == 4:
    # #... ()...
    #         # layers.append(nn.ConvTranspose2d(in_channels, out_channels, ...))

    #         layers.append(nn.InstanceNorm2d(out_channels))
    #         layers.append(nn.SiLU(inplace=True))
    #         in_channels = out_channels

    #     return nn.Sequential(*layers)
    def _make_deconv_layers(self, in_channels: int,
                        layer_out_channels: Sequence[int],
                        layer_kernel_sizes: Sequence[int]) -> nn.Module:
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            # 1. (in -> out*4)
            layers.append(nn.Conv2d(
                in_channels, 
                out_channels * 4, 
                kernel_size=kernel_size, # kernel_size yaml 3
                stride=1, 
                padding=1 
            ))
            
            # 2. PixelShuffle (x2)
            layers.append(nn.PixelShuffle(2))
            
            # 3. GroupNorm () - num_groups
            # out_channels 256 32
            num_groups = 32 if out_channels % 32 == 0 else 1
            layers.append(nn.GroupNorm(num_groups, out_channels))
            
            # 4.
            layers.append(nn.SiLU(inplace=True))
            
            in_channels = out_channels

        return nn.Sequential(*layers)
    def forward_pre_enhance(self, inputs_4d):
        'Model component documentation.'
        # inputs_4d is expected to be in (B, C_embed, H_patch, W_patch) format
        B, C_embed, H_patch, W_patch = inputs_4d.shape

        # if H_patch != self.spatial_h or W_patch != self.spatial_w or C_embed != self.in_channels:
        #      raise ValueError(f"VitHead input shape mismatch: Expected spatial ({self.spatial_h}, {self.spatial_w}) and channels {self.in_channels}, got ({H_patch}, {W_patch}) and {C_embed}")

        # Now pass the 4D tensor to deconvolution layers
        features_for_enhance = self.deconv_layers(inputs_4d) # 4D

        # Implementation note.
        return features_for_enhance

    def forward_post_enhance(self, enhanced_features):
        'Model component documentation.'
        # Pass through convolution layers
        x = self.conv_layers(enhanced_features)
        
        # Final classification/segmentation layer
        out = self.cls_seg(x)

        return out

    def forward(self, inputs_4d):
        'Model component documentation.'
        # inputs_4d is expected to be in (B, C_embed, H_patch, W_patch) format
        x = self.forward_pre_enhance(inputs_4d)
        x = self.forward_post_enhance(x)
        return x


if __name__ == "__main__":

    # Example usage:
    model = VitHead(in_channels=1536, out_channels=21, deconv_out_channels=(768, 768, 512, 512),
                    deconv_kernel_sizes=(4, 4, 4, 4),
                    conv_out_channels=(512, 256, 128), conv_kernel_sizes=(1, 1, 1),
                    )
    inputs = torch.randn(1, 1536, 64, 64)
    outputs = model(inputs)
    print(outputs.shape)