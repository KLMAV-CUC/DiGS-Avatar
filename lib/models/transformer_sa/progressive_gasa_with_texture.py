import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from timm.models.vision_transformer import Block
from lib.utils.train_util import get_obj_from_str # Implementation note.
# --------------------------------------------------------
# Helper Functions (Sin-Cos Embeddings)
# --------------------------------------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size, add_cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0]) 
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1]) 
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega 
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)

class PixelShuffleUpsample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            # x4
            nn.Conv2d(in_dim, out_dim * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), # H, W, Channel / 4
            nn.GroupNorm(16, out_dim), # GroupNorm
            nn.SiLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)

class ResidualBlock(nn.Module):
    """Simple Residual Block for feature refinement."""
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm2d(dim)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm2d(dim)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.norm2(out)
        return out + residual

class ProgressiveGASA(nn.Module):
    def __init__(self, 
                 d_vae=32,                  
                 d_app=768,            
                 total_num_hidden_states=12,   # E.g., 40 for Sapiens-1B
                 dim=512,                   
                 out_channels=512,         
                 num_heads=8, 
                 dropout=0.1,
                 stage_resolutions=[32, 64, 128],
                 stage_layers=[3, 3, 3],       # 3 layers at 32px, 3 layers at 64px
                 dim_feedforward=2048,
                 mlp_ratio = 4.0, # Block
                 norm_layer=None
                 ):
        super().__init__()
        
        self.dim = dim
        self.stage_resolutions = stage_resolutions
        self.stage_layers = stage_layers
        self.total_num_hidden_states = total_num_hidden_states

        num_stages = len(stage_resolutions)
        self.stage_dino_indices = []
        layers_per_stage = total_num_hidden_states // num_stages
        all_indices = list(range(total_num_hidden_states)) # [0, 1, ... 11]

        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        elif isinstance(norm_layer, str):
            norm_layer_class = get_obj_from_str(norm_layer)
            norm_layer = partial(norm_layer_class, eps=1e-6)

        for i in range(num_stages):
            # Implementation note.
            # i=0 () -> indices ()
            # i=max () -> indices ()
            start_idx = total_num_hidden_states - (i + 1) * layers_per_stage
            end_idx = total_num_hidden_states - i * layers_per_stage
            
            # ()
            stage_indices = all_indices[start_idx:end_idx][::-1]
            self.stage_dino_indices.append(stage_indices)
            
        print(f"GASA Strategy (Low Res -> Deep Feat, High Res -> Shallow Feat):")
        for i, res in enumerate(stage_resolutions):
            print(f"  Stage {res}x{res} uses DINO layers: {self.stage_dino_indices[i]}")

        # 2. DINO
        # DINO
        # Implementation note.
        self.feat_projections = nn.ModuleList([
            nn.Linear(d_app, dim) for _ in range(total_num_hidden_states)
        ])

        self.latent_proj = nn.Linear(d_vae, dim)
        self.final_proj = nn.Linear(dim, out_channels)
        self.pos_embeds = nn.ParameterList()
        # [ 1] timm Block nn.TransformerDecoderLayer
        # (Context + Query) Self-Attention
        self.blocks = nn.ModuleList() 
        self.upsamplers = nn.ModuleList()

        for i, (res, n_layers) in enumerate(zip(stage_resolutions, stage_layers)):
            # Positional Embedding
            pos_embed = nn.Parameter(torch.zeros(1, res**2, dim), requires_grad=True)
            self.pos_embeds.append(pos_embed)
            
            # Add N blocks for this stage
            for _ in range(n_layers):
                # Block dim_feedforward mlp_ratio
                # timm Block mlp_ratio
                layer = Block(
                    dim=dim, 
                    num_heads=num_heads, 
                    mlp_ratio=mlp_ratio, 
                    qkv_bias=True, 
                    norm_layer=norm_layer
                )
                self.blocks.append(layer)
            
            # Upsampler
            if i < len(stage_resolutions) - 1:
                self.upsamplers.append(nn.Sequential(
                    nn.Conv2d(dim, dim, kernel_size=3, padding=1),
                    nn.InstanceNorm2d(dim),
                    nn.SiLU(),
                    ResidualBlock(dim)
                ))
        
        # Norm Block Pre-Norm Norm
        self.final_norm = norm_layer(dim)

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.xavier_uniform_(self.latent_proj.weight)
        nn.init.xavier_uniform_(self.final_proj.weight)
        for p in self.feat_projections:
            nn.init.xavier_uniform_(p.weight)

        # Sin-Cos Init
        for i, pos_embed_param in enumerate(self.pos_embeds):
            grid_size = self.stage_resolutions[i]
            sincos_embed = get_2d_sincos_pos_embed(
                pos_embed_param.shape[-1], grid_size, add_cls_token=False
            )
            pos_embed_param.data.copy_(torch.from_numpy(sincos_embed).float().unsqueeze(0))
        
        # Blocks
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def forward(self, z_vae, app_feature_stack):
        """
        Args:
            z_vae: [B, d_vae, 32, 32]
            app_feature_stack: [B, total_num_hidden_states, N_tokens, d_app]
        """
        B = z_vae.shape[0]
        N_tokens_dino = app_feature_stack.shape[2]
        
        # 1. Initialize Query (Geometry)
        current_feat = self.latent_proj(z_vae) # [B, 1024, dim]

        global_layer_cnt = 0
        
        # 2. Progressive Loop
        for stage_idx, (res, n_layers) in enumerate(zip(self.stage_resolutions, self.stage_layers)):
            
            # A.
            stage_dino_idxs = self.stage_dino_indices[stage_idx]

            # Query
            # [B, L_query, dim]
            query = current_feat + self.pos_embeds[stage_idx].expand(B, -1, -1)

            # [ 2] Context Placeholder
            # Neck `x = torch.cat([context_placeholder, queries], dim=1)`
            # 0 context (/)
            context_placeholder = torch.zeros(B, N_tokens_dino, self.dim, device=z_vae.device, dtype=z_vae.dtype)
            
            # [ 3] x
            # shape: [B, N_dino + N_query, dim]
            x = torch.cat([context_placeholder, query], dim=1)

            # Run Blocks for this stage
            for local_layer_idx in range(n_layers):
                
                # DINO
                dino_layer_idx = stage_dino_idxs[local_layer_idx % len(stage_dino_idxs)]
                
                # Implementation note.
                raw_memory = app_feature_stack[:, dino_layer_idx, :, :] # [B, N_tokens, d_app]
                projected_memory = self.feat_projections[dino_layer_idx](raw_memory) # [B, N_tokens, dim]
                
                # [] Neck Skip Connection Injection
                # x[:, :N_context, :] += x_add
                x[:, :N_tokens_dino, :] += projected_memory
                
                # ViT Block (Self-Attention on concatenated sequence)
                x = self.blocks[global_layer_cnt](x)
                
                global_layer_cnt += 1

            # D.
            # x [Context, Query] Query
            current_feat = x[:, N_tokens_dino:, :]
            
            # Norm (Block Norm)
            # Implementation note.
            if stage_idx == len(self.stage_resolutions) - 1:
                current_feat = self.final_norm(current_feat)

            # Upsample to Next Resolution
            if stage_idx < len(self.upsamplers):
                next_res = self.stage_resolutions[stage_idx+1]
                
                # Reshape [B, L, D] -> [B, D, H, W]
                # Block current_feat
                feat_img = current_feat.transpose(1, 2).reshape(B, self.dim, res, res)
                
                # Upsample Layer
                feat_img = F.interpolate(feat_img, size=(next_res, next_res), mode='bilinear', align_corners=False)
                feat_up = self.upsamplers[stage_idx](feat_img)
                
                # Flatten [B, Next_L, D]
                current_feat = feat_up.flatten(2).transpose(1, 2)

        # 3. Final Output
        output = self.final_proj(current_feat)
        final_res = self.stage_resolutions[-1]
        uv_feature_map = output.transpose(1, 2).reshape(B, -1, final_res, final_res)
        
        return uv_feature_map