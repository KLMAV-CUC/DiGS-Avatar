import torch
import torch.nn as nn
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Block, checkpoint_seq
from typing import Union
from functools import partial
from lib.utils.train_util import get_obj_from_str # Implementation note.



def get_2d_sincos_pos_embed(embed_dim, grid_size, add_cls_token=False):
    """
    Create 2D sin/cos positional embeddings.

    Args:
        embed_dim (`int`):
            Embedding dimension.
        grid_size (`int`):
            The grid height and width.
        add_cls_token (`bool`, *optional*, defaults to `False`):
            Whether or not to add a classification (CLS) token.

    Returns:
        (`torch.FloatTensor` of shape (grid_size*grid_size, embed_dim) or (1+grid_size*grid_size, embed_dim): the
        position embeddings (with or without classification token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if add_cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    # print("embed_dim shape:", embed_dim % 2)
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be even")

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position pos: a list of positions to be encoded: size (M,) out: (M, D)
    """
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be even")

    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class MultiViewFusionNeck(nn.Module):
    'Model component documentation.'
    def __init__(self, num_queries, embed_dim, output_embed_dim, depth, num_heads, final_output_dim, mlp_ratio=4., norm_layer=None):
        'Model component documentation.'
        super().__init__()
        self.num_queries = num_queries

        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        elif isinstance(norm_layer, str):
            norm_layer_class = get_obj_from_str(norm_layer)
            norm_layer = partial(norm_layer_class, eps=1e-6)

        # 1. 
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, output_embed_dim))
        
        # 2. mask
        self.mask_tokens = nn.Parameter(torch.zeros(1, 1, output_embed_dim))
         
        # 3. VAENeck
        self.context_projection = nn.Linear(embed_dim, output_embed_dim, bias=True)
        self.final_projection = nn.Linear(output_embed_dim, final_output_dim)

        self.decoder = nn.ModuleList([
            Block(output_embed_dim, num_heads, mlp_ratio, qkv_bias=True,  norm_layer=norm_layer) #qk_scale=None
            for i in range(depth)])
        self.decoder_norm = norm_layer(output_embed_dim)
        # 5. 
        self.initialize_weights()

    def initialize_weights(self):
        # 2D sin-cos
        # get_2d_sincos_pos_embed
        pos_embed = get_2d_sincos_pos_embed(self.query_tokens.shape[-1], int(self.num_queries**0.5), add_cls_token=False)
        self.query_tokens.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Implementation note.
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, context_sequence):
        'Model component documentation.'
        B, N_context, C_in = context_sequence.shape
        
        # 1: Neck
        context = self.context_projection(context_sequence)  # (B, N_context, C_out)

        # 2:
        queries =  (self.query_tokens + self.mask_tokens).expand(B, -1, -1)
        
        # 3:
        # Transformer
        x = torch.cat([context, queries], dim=1)  # (B, N_context + N_q, C_out)

        # 4: Transformer
        for blk in self.decoder: # self.decoder
            # mae_decoder skip connection
            # context
            # x[:, :N_context, :] += context
            x = blk(x)

        # 5:
        x = self.decoder_norm(x)

        # 6:
        fused_output = x[:, -self.num_queries:, :]  # (B, N_q, C_out)
        
        fused_output = self.final_projection(fused_output)
        return fused_output