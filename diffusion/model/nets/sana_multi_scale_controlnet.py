# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

# This file is modified from https://github.com/PixArt-alpha/PixArt-sigma
import torch
import torch.nn as nn
from torch.nn import Linear, Module, init

from diffusion.model.builder import MODELS
from diffusion.model.nets.sana import get_2d_sincos_pos_embed
from diffusion.model.nets.sana_blocks import RopePosEmbed
from diffusion.model.nets.sana_multi_scale import SanaMS, SanaMSBlock
from diffusion.model.utils import auto_grad_checkpoint
from diffusion.utils.import_utils import is_triton_module_available, is_xformers_available

_triton_modules_available = False
if is_triton_module_available():
    from diffusion.model.nets.fastlinear.modules import TritonLiteMLA, TritonMBConvPreGLU

    _triton_modules_available = True

_xformers_available = False
if is_xformers_available():
    _xformers_available = True


class ControlSanaMSBlock(Module):
    def __init__(self, base_block: SanaMSBlock, block_index: int) -> None:
        super().__init__()
        self.copied_block = deepcopy(base_block)
        self.block_index = block_index
        self.hidden_size = hidden_size = base_block.hidden_size
        if self.block_index == 0:
            self.before_proj = Linear(hidden_size, hidden_size)

        self.after_proj = Linear(hidden_size, hidden_size)

    def initialize_all_and_copy_from_base(self, base_block):
        for name, param in self.named_parameters():
            param.requires_grad_(True)

        self.copied_block.load_state_dict(base_block.state_dict())
        self.train()

        if self.block_index == 0:
            init.zeros_(self.before_proj.weight)
            init.zeros_(self.before_proj.bias)

        init.zeros_(self.after_proj.weight)
        init.zeros_(self.after_proj.bias)

    # def forward(self, x, y, t, control_signal, mask=None, HW=None, image_rotary_emb=None):
    #     if self.block_index == 0:
    #         # the first block
    #         control_signal = self.before_proj(control_signal)
    #         control_signal = self.copied_block(x + control_signal, y, t, mask, HW, image_rotary_emb)
    #         control_signal_skip = self.after_proj(control_signal)
    #     else:
    #         # load from previous control_signal and produce the control_signal for skip connection
    #         control_signal = self.copied_block(control_signal, y, t, mask, HW, image_rotary_emb)
    #         control_signal_skip = self.after_proj(control_signal)

    #     return control_signal, control_signal_skip
    def forward(self, x, y, t, control_signal, mask=None, HW=None, image_rotary_emb=None):
        # print(f"[DEBUG ControlBlock {self.block_index}] Input x range: [{x.min():.4f}, {x.max():.4f}], control_signal range: [{control_signal.min():.4f}, {control_signal.max():.4f}]")
        # print(f"[DEBUG ControlBlock {self.block_index}] Input contains NaN - x: {torch.isnan(x).any()}, control_signal: {torch.isnan(control_signal).any()}")
        
        if self.block_index == 0:
            # the first block
            # print(f"[DEBUG ControlBlock 0] Processing first block")
            control_signal = self.before_proj(control_signal)
            # print(f"[DEBUG ControlBlock 0] After before_proj - range: [{control_signal.min():.4f}, {control_signal.max():.4f}], contains NaN: {torch.isnan(control_signal).any()}")
            
            x_plus_control = x + control_signal
            # if torch.isnan(x_plus_control).any():
            #     print(f"[ERROR ControlSanaMSBlock] x_plus_control contains NaN! x range: [{x.min():.4f}, {x.max():.4f}], control_signal range: [{control_signal.min():.4f}, {control_signal.max():.4f}]")
            # print(f"[DEBUG ControlBlock 0] x + control_signal range: [{x_plus_control.min():.4f}, {x_plus_control.max():.4f}], contains NaN: {torch.isnan(x_plus_control).any()}")
            
            control_signal = self.copied_block(x_plus_control, y, t, mask, HW, image_rotary_emb)
            # print(f"[DEBUG ControlBlock 0] After copied_block - range: [{control_signal.min():.4f}, {control_signal.max():.4f}], contains NaN: {torch.isnan(control_signal).any()}")
            
            control_signal_skip = self.after_proj(control_signal)
            # print(f"[DEBUG ControlBlock 0] After after_proj - range: [{control_signal_skip.min():.4f}, {control_signal_skip.max():.4f}], contains NaN: {torch.isnan(control_signal_skip).any()}")
        else:
            # load from previous control_signal and produce the control_signal for skip connection
            # print(f"[DEBUG ControlBlock {self.block_index}] Processing non-first block")
            control_signal = self.copied_block(control_signal, y, t, mask, HW, image_rotary_emb)
            # print(f"[DEBUG ControlBlock {self.block_index}] After copied_block - range: [{control_signal.min():.4f}, {control_signal.max():.4f}], contains NaN: {torch.isnan(control_signal).any()}")
            
            control_signal_skip = self.after_proj(control_signal)
            # print(f"[DEBUG ControlBlock {self.block_index}] After after_proj - range: [{control_signal_skip.min():.4f}, {control_signal_skip.max():.4f}], contains NaN: {torch.isnan(control_signal_skip).any()}")

        return control_signal, control_signal_skip

@MODELS.register_module()
class SanaMSControlNet(SanaMS):
    """
    Sana with ControlNet
    """

    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        learn_sigma=True,
        pred_sigma=True,
        drop_path: float = 0.0,
        caption_channels=4096,
        pe_interpolation=1.0,
        config=None,
        model_max_length=300,
        qk_norm=False,
        y_norm=False,
        norm_eps=1e-5,
        attn_type="flash",
        ffn_type="mlp",
        use_pe=True,
        y_norm_scale_factor=1.0,
        patch_embed_kernel=None,
        mlp_acts=("silu", "gelu", None),
        linear_head_dim=32,
        copy_blocks_num=7,
        cross_norm=False,
        timestep_norm_scale_factor=1.0,
        **kwargs,
    ):
        super().__init__(
            input_size=input_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            class_dropout_prob=class_dropout_prob,
            learn_sigma=learn_sigma,
            pred_sigma=pred_sigma,
            drop_path=drop_path,
            caption_channels=caption_channels,
            pe_interpolation=pe_interpolation,
            config=config,
            model_max_length=model_max_length,
            qk_norm=qk_norm,
            y_norm=y_norm,
            norm_eps=norm_eps,
            attn_type=attn_type,
            ffn_type=ffn_type,
            use_pe=use_pe,
            y_norm_scale_factor=y_norm_scale_factor,
            patch_embed_kernel=patch_embed_kernel,
            mlp_acts=mlp_acts,
            linear_head_dim=linear_head_dim,
            cross_norm=cross_norm,
            timestep_norm_scale_factor=timestep_norm_scale_factor,
            **kwargs,
        )
        # define controlnet
        self.copy_blocks_num = copy_blocks_num
        self.controlnet = nn.ModuleList([ControlSanaMSBlock(self.blocks[i], i) for i in range(copy_blocks_num)])

    def load_pretrain_and_initialize(self, model_path):
        missing, unexpected = self.load_state_dict(
            torch.load(model_path, map_location="cpu")["state_dict"], strict=False
        )
        self.initialize_all()
        return missing, unexpected

    def initialize_all(self):
        # freeze all the parameters
        for p in self.parameters():
            p.requires_grad_(False)

        for i, block in enumerate(self.controlnet):
            block.initialize_all_and_copy_from_base(self.blocks[i])

    # def forward_controlnet(self, control_signal, pos_embed_ms=None):
    #     if self.use_pe and pos_embed_ms:
    #         control_signal = self.x_embedder(control_signal) + pos_embed_ms
    #     else:
    #         control_signal = self.x_embedder(control_signal)
    #     return control_signal

    # def forward(self, x, timestep, y, mask=None, data_info=None, **kwargs):
    #     """
    #     Forward pass of Sana.
    #     x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
    #     t: (N,) tensor of diffusion timesteps
    #     y: (N, 1, 120, C) tensor of class labels
    #     """

    #     bs = x.shape[0]
    #     x = x.to(self.dtype)
    #     if self.timestep_norm_scale_factor != 1.0:
    #         timestep = (timestep.float() / self.timestep_norm_scale_factor).to(self.dtype)
    #     else:
    #         timestep = timestep.long().to(self.dtype)
    #     y = y.to(self.dtype)

    #     self.h, self.w = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size
    #     x = self.x_embedder(x)
    #     image_pos_embed = None

    #     if self.use_pe:
    #         if self.pos_embed_type == "sincos":
    #             if self.pos_embed_ms is None or self.pos_embed_ms.shape[1:] != x.shape[1:]:
    #                 self.pos_embed_ms = (
    #                     torch.from_numpy(
    #                         get_2d_sincos_pos_embed(
    #                             self.pos_embed.shape[-1],
    #                             (self.h, self.w),
    #                             pe_interpolation=self.pe_interpolation,
    #                             base_size=self.base_size,
    #                         )
    #                     )
    #                     .unsqueeze(0)
    #                     .to(x.device)
    #                     .to(self.dtype)
    #                 )
    #             x += self.pos_embed_ms  # (N, T, D), where T = H * W / patch_size ** 2
    #         elif self.pos_embed_type == "3d_rope":
    #             self.pos_embed_ms = RopePosEmbed(theta=10000, axes_dim=[0, 16, 16])
    #             latent_image_ids = self.pos_embed_ms._prepare_latent_image_ids(bs, self.h, self.w, x.device, x.dtype)
    #             image_pos_embed = self.pos_embed_ms(latent_image_ids)
    #         else:
    #             raise ValueError(f"Unknown pos_embed_type: {self.pos_embed_type}")

    #     # control signal branch
    #     control_signal = data_info["control_signal"].to(self.dtype)
    #     control_signal = self.forward_controlnet(control_signal, pos_embed_ms=image_pos_embed)

    #     t = self.t_embedder(timestep)  # (N, D)

    #     t0 = self.t_block(t)
    #     y = self.y_embedder(y, self.training, mask=mask)  # (N, D)
    #     if self.y_norm:
    #         y = self.attention_y_norm(y)

    #     if mask is not None:
    #         mask = mask.repeat(y.shape[0] // mask.shape[0], 1) if mask.shape[0] != y.shape[0] else mask
    #         mask = mask.squeeze(1).squeeze(1)
    #         if _xformers_available:
    #             y = y.squeeze(1).masked_select(mask.unsqueeze(-1) != 0).view(1, -1, x.shape[-1])
    #             y_lens = mask.sum(dim=1).tolist()
    #         else:
    #             y_lens = mask
    #     elif _xformers_available:
    #         y_lens = [y.shape[2]] * y.shape[0]
    #         y = y.squeeze(1).view(1, -1, x.shape[-1])
    #     else:
    #         raise ValueError(f"Attention type is not available due to _xformers_available={_xformers_available}.")

    #     x = auto_grad_checkpoint(self.blocks[0], x, y, t0, y_lens, (self.h, self.w), image_pos_embed, **kwargs)

    #     for i in range(1, self.copy_blocks_num + 1):
    #         control_signal, control_signal_skip = auto_grad_checkpoint(
    #             self.controlnet[i - 1], x, y, t0, control_signal, y_lens, (self.h, self.w), image_pos_embed, **kwargs
    #         )
    #         x = auto_grad_checkpoint(
    #             self.blocks[i], x + control_signal_skip, y, t0, y_lens, (self.h, self.w), image_pos_embed, **kwargs
    #         )

    #     for i in range(self.copy_blocks_num + 1, len(self.blocks)):
    #         x = auto_grad_checkpoint(self.blocks[i], x, y, t0, y_lens, (self.h, self.w), image_pos_embed, **kwargs)

    #     x = self.final_layer(x, t)  # (N, T, patch_size ** 2 * out_channels)
    #     x = self.unpatchify(x)  # (N, out_channels, H, W)

    #     return x
    def forward(self, x, timestep, y, mask=None, data_info=None, **kwargs):
        """
        Forward pass of Sana.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N, 1, 120, C) tensor of class labels
        """
        # print(f"[DEBUG SanaMS] Input x shape: {x.shape}, range: [{x.min():.4f}, {x.max():.4f}]")
        # print(f"[DEBUG SanaMS] Input x contains NaN: {torch.isnan(x).any()}, contains Inf: {torch.isinf(x).any()}")
        # print(f"[DEBUG SanaMS] Timestep shape: {timestep.shape}, values: {timestep}")
        
        bs = x.shape[0]
        x = x.to(self.dtype)
        # print(f"[DEBUG SanaMS] After dtype conversion - x range: [{x.min():.4f}, {x.max():.4f}], dtype: {x.dtype}")
        
        if self.timestep_norm_scale_factor != 1.0:
            timestep = (timestep.float() / self.timestep_norm_scale_factor).to(self.dtype)
            # print(f"[DEBUG SanaMS] After timestep normalization: {timestep}")
        else:
            timestep = timestep.long().to(self.dtype)
            # print(f"[DEBUG SanaMS] Timestep as long: {timestep}")
        
        y = y.to(self.dtype)
        # print(f"[DEBUG SanaMS] y shape: {y.shape}, range: [{y.min():.4f}, {y.max():.4f}]")
        # print(f"[DEBUG SanaMS] y contains NaN: {torch.isnan(y).any()}, contains Inf: {torch.isinf(y).any()}")

        self.h, self.w = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size
        # print(f"[DEBUG SanaMS] Spatial dimensions: h={self.h}, w={self.w}, patch_size={self.patch_size}")
        
        x = self.x_embedder(x)
        # print(f"[DEBUG SanaMS] After x_embedder - x shape: {x.shape}, range: [{x.min():.4f}, {x.max():.4f}]")
        # print(f"[DEBUG SanaMS] After x_embedder - x contains NaN: {torch.isnan(x).any()}, contains Inf: {torch.isinf(x).any()}")
        
        image_pos_embed = None

        if self.use_pe:
            if self.pos_embed_type == "sincos":
                if self.pos_embed_ms is None or self.pos_embed_ms.shape[1:] != x.shape[1:]:
                    self.pos_embed_ms = (
                        torch.from_numpy(
                            get_2d_sincos_pos_embed(
                                self.pos_embed.shape[-1],
                                (self.h, self.w),
                                pe_interpolation=self.pe_interpolation,
                                base_size=self.base_size,
                            )
                        )
                        .unsqueeze(0)
                        .to(x.device)
                        .to(self.dtype)
                    )
                x += self.pos_embed_ms  # (N, T, D), where T = H * W / patch_size ** 2
                # print(f"[DEBUG SanaMS] After adding pos_embed - x range: [{x.min():.4f}, {x.max():.4f}]")
                # print(f"[DEBUG SanaMS] pos_embed_ms range: [{self.pos_embed_ms.min():.4f}, {self.pos_embed_ms.max():.4f}]")
            elif self.pos_embed_type == "3d_rope":
                self.pos_embed_ms = RopePosEmbed(theta=10000, axes_dim=[0, 16, 16])
                latent_image_ids = self.pos_embed_ms._prepare_latent_image_ids(bs, self.h, self.w, x.device, x.dtype)
                image_pos_embed = self.pos_embed_ms(latent_image_ids)
            else:
                raise ValueError(f"Unknown pos_embed_type: {self.pos_embed_type}")

        # control signal branch
        control_signal = data_info["control_signal"].to(self.dtype)
        # print(f"[DEBUG SanaMS] Control signal shape: {control_signal.shape}, range: [{control_signal.min():.4f}, {control_signal.max():.4f}]")
        # print(f"[DEBUG SanaMS] Control signal contains NaN: {torch.isnan(control_signal).any()}, contains Inf: {torch.isinf(control_signal).any()}")
        
        control_signal = self.forward_controlnet(control_signal, pos_embed_ms=image_pos_embed)
        # print(f"[DEBUG SanaMS] After forward_controlnet - control_signal shape: {control_signal.shape}, range: [{control_signal.min():.4f}, {control_signal.max():.4f}]")
        # print(f"[DEBUG SanaMS] After forward_controlnet - control_signal contains NaN: {torch.isnan(control_signal).any()}, contains Inf: {torch.isinf(control_signal).any()}")

        t = self.t_embedder(timestep)  # (N, D)
        # print(f"[DEBUG SanaMS] After t_embedder - t shape: {t.shape}, range: [{t.min():.4f}, {t.max():.4f}]")
        # print(f"[DEBUG SanaMS] t contains NaN: {torch.isnan(t).any()}, contains Inf: {torch.isinf(t).any()}")

        t0 = self.t_block(t)
        
        y = self.y_embedder(y, self.training, mask=mask)  # (N, D)
        
        if self.y_norm:
            y = self.attention_y_norm(y)

        if mask is not None:
            # print(f"[DEBUG SanaMS] Using mask, original y.shape: {y.shape}, mask.shape: {mask.shape}")
            mask = mask.repeat(y.shape[0] // mask.shape[0], 1) if mask.shape[0] != y.shape[0] else mask
            mask = mask.squeeze(1).squeeze(1)
            if _xformers_available:
                y = y.squeeze(1).masked_select(mask.unsqueeze(-1) != 0).view(1, -1, x.shape[-1])
                y_lens = mask.sum(dim=1).tolist()
                # print(f"[DEBUG SanaMS] After masking with xformers - y.shape: {y.shape}, y_lens: {y_lens}")
            else:
                y_lens = mask
        elif _xformers_available:
            # print(f"[DEBUG SanaMS] No mask, using xformers - original y.shape: {y.shape}")
            y_lens = [y.shape[2]] * y.shape[0]
            y = y.squeeze(1).view(1, -1, x.shape[-1])
            # print(f"[DEBUG SanaMS] After xformers reshape - y.shape: {y.shape}, y_lens: {y_lens}")
        else:
            raise ValueError(f"Attention type is not available due to _xformers_available={_xformers_available}.")

        # print(f"[DEBUG SanaMS] Before first block - x range: [{x.min():.4f}, {x.max():.4f}], y range: [{y.min():.4f}, {y.max():.4f}]")
        # ControlNet blocks
        for i in range(1, self.copy_blocks_num + 1):
            try:
                control_signal, control_signal_skip = auto_grad_checkpoint(
                    self.controlnet[i - 1], x, y, t0, control_signal, y_lens, (self.h, self.w), image_pos_embed, **kwargs
                )
                
                x_before_addition = x.clone()
                x = auto_grad_checkpoint(
                    self.blocks[i], x + control_signal_skip, y, t0, y_lens, (self.h, self.w), image_pos_embed, **kwargs
                )
                
                if torch.isnan(x).any():
                    print(f"[ERROR SanaMS] NaN detected after block {i}!")
                    break

            except Exception as e:
                print(f"[ERROR SanaMS] Error in ControlNet block {i-1} or base block {i}: {e}")
                import traceback
                traceback.print_exc()
                return torch.zeros_like(x)

        # If there is no NaN, continue with the remaining blocks  
        if not torch.isnan(x).any():
            for i in range(self.copy_blocks_num + 1, len(self.blocks)):
                try:
                    x = auto_grad_checkpoint(self.blocks[i], x, y, t0, y_lens, (self.h, self.w), image_pos_embed, **kwargs)
                    
                    if torch.isnan(x).any():
                        print(f"[ERROR SanaMS] NaN detected after remaining block {i}!")
                        break
                        
                except Exception as e:
                    print(f"[ERROR SanaMS] Error in remaining block {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    return torch.zeros_like(x)

        try:
            x = self.final_layer(x, t)  # (N, T, patch_size ** 2 * out_channels)
        except Exception as e:
            print(f"[ERROR SanaMS] Error in final_layer: {e}")
            import traceback
            traceback.print_exc()
            return torch.zeros_like(x)
        
        try:
            x = self.unpatchify(x)  # (N, out_channels, H, W)
        except Exception as e:
            print(f"[ERROR SanaMS] Error in unpatchify: {e}")
            import traceback
            traceback.print_exc()
            return torch.zeros_like(x)

        return x

    def forward_controlnet(self, control_signal, pos_embed_ms=None):
        # print(f"[DEBUG ControlNet] Input control_signal shape: {control_signal.shape}, range: [{control_signal.min():.4f}, {control_signal.max():.4f}]")
        # print(f"[DEBUG ControlNet] Input control_signal contains NaN: {torch.isnan(control_signal).any()}, contains Inf: {torch.isinf(control_signal).any()}")
        
        if self.use_pe and pos_embed_ms is not None:
            # print(f"[DEBUG ControlNet] Using positional embedding, pos_embed_ms shape: {pos_embed_ms.shape if pos_embed_ms is not None else 'None'}")
            control_signal = self.x_embedder(control_signal) + pos_embed_ms
        else:
            # print(f"[DEBUG ControlNet] Not using positional embedding or pos_embed_ms is None")
            control_signal = self.x_embedder(control_signal)
        
        # print(f"[DEBUG ControlNet] After x_embedder - control_signal shape: {control_signal.shape}, range: [{control_signal.min():.4f}, {control_signal.max():.4f}]")
        # print(f"[DEBUG ControlNet] After x_embedder - control_signal contains NaN: {torch.isnan(control_signal).any()}, contains Inf: {torch.isinf(control_signal).any()}")
        
        return control_signal
    def __call__(self, *args, **kwargs):
        """
        This method allows the object to be called like a function.
        It simply calls the forward method.
        """
        return self.forward(*args, **kwargs)

    def forward_with_dpmsolver(self, x, timestep, y, data_info, **kwargs):
        """
        dpm solver donnot need variance prediction
        """
        control_signal = data_info["control_signal"]
        assert control_signal is not None, "control_signal is required for dpm solver"
        assert control_signal.dim() == 4, "control_signal should be a 4D tensor"

        if x.shape[0] != control_signal.shape[0]:
            control_signal = control_signal.repeat(x.shape[0] // control_signal.shape[0], 1, 1, 1)

        assert control_signal.shape[0] == x.shape[0], "control_signal and x should have the same batch size"
        data_info["control_signal"] = control_signal

        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        model_out = self.forward(x, timestep, y, data_info=data_info, **kwargs)
        return model_out.chunk(2, dim=1)[0] if self.pred_sigma else model_out


#################################################################################
#                                   Sana Multi-scale Configs                              #
#################################################################################


@MODELS.register_module()
def SanaMSControlNet_600M_P1_D28(**kwargs):
    return SanaMSControlNet(depth=28, hidden_size=1152, patch_size=1, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMSControlNet_1600M_P1_D20(**kwargs):
    return SanaMSControlNet(**kwargs)
    # return SanaMSControlNet(depth=20, hidden_size=2240, patch_size=1, num_heads=20, **kwargs)
