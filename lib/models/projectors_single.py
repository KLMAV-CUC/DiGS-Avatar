import torch
import torch.nn as nn
import torch.nn.functional as F
from collections.abc import Sequence
import os
# BaseMeshRenderer
from .graphics_utils import BaseMeshRenderer 
from .deformers.smplx.body_models_v1 import SMPLX
import lightning as L
import torchvision
import math
class InverseTextureMapper(nn.Module):
    'Model component documentation.'
    def __init__(self, smpl_model, uv_map_size, image_size, focal_length):
        super().__init__()
        self.uv_map_size = uv_map_size
        self.focal_length = focal_length
        self.invtanfov = 24
        if isinstance(image_size, Sequence) and not isinstance(image_size, (str, bytes)):
            self.image_size = (int(image_size[0]), int(image_size[1]))
        else:
            self.image_size = (int(image_size), int(image_size))
        # SMPL
        self.register_buffer('uvmap_f_idx', smpl_model.uvmap_f_idx)
        self.register_buffer('uvmap_f_bary', smpl_model.uvmap_f_bary)
        self.register_buffer('faces', smpl_model.faces_tensor)
        self.register_buffer('uvmap_mask', smpl_model.uvmap_mask)

        # Implementation note.
        # image_size
        self.mesh_renderer = BaseMeshRenderer(faces=self.faces, image_size=image_size, faces_uvs=smpl_model.faces_uv_idx,
                                       verts_uvs=smpl_model.texcoords,lbs_weights=smpl_model.lbs_weights,focal_length=self.invtanfov)

    def forward(self, pixel_features, deformed_vertices, w2c_matrix, intrinsics):
        'Model component documentation.'
        batch_size, feature_dim = pixel_features.shape[0], pixel_features.shape[1]
        # uv_features=torch.zeros((batch_size,feature_dim,self.uv_map_size,self.uv_map_size),device=pixel_features.device,dtype=torch.float32)

        # # --- 0:
        # with torch.no_grad():
        # # w2c
        focal_length = intrinsics[:, :2] # (B, 2)
        # # BaseMeshRenderer
        # # ubody_gaussian.py
        with torch.no_grad():
            visible_faces, _ = self.mesh_renderer.render_fragments(
                deformed_vertices.to(torch.float32), 
                transform_matrix=w2c_matrix.to(torch.float32),
                focal_length=focal_length.to(torch.float32)
            )

        # 1: UV3D (ubody_gaussian.py)
        uvmap_f_bary_b = self.uvmap_f_bary[None].expand(batch_size, -1, -1, -1) # [B, H_uv, W_uv, 3]
        uv_vertex_id = self.faces[self.uvmap_f_idx] # [H_uv, W_uv, 3]
        
        # UV
        # deformed_vertices: [B, N_verts, 3] -> permute -> [N_verts, 3, B]
        # uv_vertex_id: [H_uv, W_uv, 3]
        # uv_face_vertices: [H_uv, W_uv, 3, 3, B]
        uv_face_vertices = deformed_vertices.permute(1, 2, 0).contiguous()[uv_vertex_id]
        # > [B, H_uv, W_uv, 3, 3]
        uv_face_vertices = uv_face_vertices.permute(4, 0, 1, 2, 3).contiguous()

        uv_vertex_3d = torch.einsum('bhwk,bhwkn->bhwn', uvmap_f_bary_b, uv_face_vertices)

        # 2: 3D ()
        uv_vertex_homo = torch.cat([uv_vertex_3d,torch.ones_like(uv_vertex_3d[:,:,:,:1])],dim=-1)
        uv_vertex_cam = torch.einsum('bij,bhwj->bhwi', w2c_matrix, uv_vertex_homo)[..., :3]
        
        image_h, image_w = self.image_size
        feat_h, feat_w = pixel_features.shape[-2:]
        fx = intrinsics[:, 0].view(batch_size, 1, 1)
        fy = intrinsics[:, 1].view(batch_size, 1, 1)
        cx = intrinsics[:, 2].view(batch_size, 1, 1) if intrinsics.shape[-1] > 2 else torch.full_like(fx, image_w * 0.5)
        cy = intrinsics[:, 3].view(batch_size, 1, 1) if intrinsics.shape[-1] > 3 else torch.full_like(fy, image_h * 0.5)
        z = uv_vertex_cam[..., 2]
        z_safe = torch.where(z.abs() > 1e-7, z, z.new_full(z.shape, 1e-7))

        u = cx - fx * uv_vertex_cam[..., 0] / z_safe
        v = cy - fy * uv_vertex_cam[..., 1] / z_safe
        u = u * (float(feat_w) / float(image_w))
        v = v * (float(feat_h) / float(image_h))

        vertices_img = torch.stack([
            (u + 0.5) * 2.0 / float(feat_w) - 1.0,
            (v + 0.5) * 2.0 / float(feat_h) - 1.0,
        ], dim=-1)
        valid_projection = (
            torch.isfinite(vertices_img).all(dim=-1)
            & torch.isfinite(uv_vertex_cam[..., 2])
            & (uv_vertex_cam[..., 2].abs() > 1e-6)
            & (vertices_img[..., 0].abs() <= 1.0)
            & (vertices_img[..., 1].abs() <= 1.0)
        )
        # [-1, 1]
        # focal_length ubody_gaussian.py invtanfov
        # vertices_img_coords = (uv_vertex_cam * self.focal_length) / (uv_vertex_cam[..., 2:] + 1e-7)

        # 3: grid_sample
        uv_features_raw = F.grid_sample(
            pixel_features, 
            vertices_img[:,:,:,:2], 
            mode='bilinear', 
            padding_mode='zeros', 
            align_corners=False
        )

        # 4: /
        # (SMPL UV)
        visibility_mask = self.uvmap_mask.clone()[None].expand(batch_size, -1, -1).float() # float
        visibility_mask = visibility_mask * valid_projection.float()

        if visible_faces is not None:
            num_faces = self.faces.shape[0]
            face_visibility = torch.zeros(
                batch_size, num_faces,
                dtype=torch.bool,
                device=self.uvmap_f_idx.device
            )
            visible_faces = visible_faces.to(self.uvmap_f_idx.device)
            if visible_faces.dim() == 4:
                visible_faces = visible_faces[..., 0]

            for batch_idx in range(batch_size):
                visible_idx = visible_faces[batch_idx]
                visible_idx = visible_idx[visible_idx >= 0].long()
                if visible_idx.numel() == 0:
                    continue
                if visible_idx.max() >= num_faces:
                    visible_idx = visible_idx % num_faces
                face_visibility[batch_idx, visible_idx.unique()] = True

            safe_uvmap_f_idx = self.uvmap_f_idx.clamp(min=0).long()
            uv_face_visibility = torch.gather(
                face_visibility,
                dim=1,
                index=safe_uvmap_f_idx.reshape(1, -1).expand(batch_size, -1)
            ).reshape_as(visibility_mask)
            visibility_mask = visibility_mask * uv_face_visibility.float()

        # uv_features=uv_features_raw*visibility_mask[:,None]
        kernel_size = 3
        eroded_mask = 1.0 - F.max_pool2d(1.0 - visibility_mask[:, None], kernel_size=kernel_size, stride=1, padding=kernel_size//2)
        uv_features = uv_features_raw * eroded_mask
        # print("visibility_mask shape:", visibility_mask.shape)
        return uv_features, uv_features_raw, visibility_mask

class GeometricProjector(nn.Module):
    'Model component documentation.'
    def __init__(self, smpl_model, uv_map_size, image_size, focal_length):
        super().__init__()
        self.mapper = InverseTextureMapper(smpl_model, uv_map_size, image_size, focal_length)
        # self.smpl_layer = smpl_model # SMPL

    def forward(self, features_view, deformed_vertices, cameras_w2c, cameras_intrinsics):
        'Model component documentation.'
        B, C, H_feat, W_feat = features_view.shape
        
        # 2.
        projected_features, uv_features_raw, visibility_weight = self.mapper(
            features_view, deformed_vertices, cameras_w2c, cameras_intrinsics
        ) # (B, C, H_uv, W_uv)
        
        # B, C, H_feat, W_feat = features_all_views.shape
        # projected_features, visibility_weight = self.mapper(
        #         features_all_views, deformed_vertices, cameras_w2c
        #     )
        # context_sequence = projected_features.permute(0, 2, 3, 1).reshape(B, self.mapper.uv_map_size * self.mapper.uv_map_size, C)

        return projected_features, visibility_weight

        
class DINO_Enocder(L.LightningModule):
    def __init__(
        self,
        output_dim=128,
        hidden_dims=256,
        dinov3_repo_or_dir=None,
        dinov3_weights=None,
    ):
        super().__init__()

        # DINOv3 is an external dependency. For offline training, clone the
        # DINOv3 repo and place the weights under ./pretrained, or set
        # DIGS_DINOV3_REPO / DIGS_DINOV3_WEIGHTS before launching training.
        repo_or_dir = dinov3_repo_or_dir or os.environ.get("DIGS_DINOV3_REPO")
        if repo_or_dir is None:
            repo_or_dir = "./pretrained/dinov3" if os.path.exists("./pretrained/dinov3") else "facebookresearch/dinov3"
        weights = dinov3_weights or os.environ.get("DIGS_DINOV3_WEIGHTS", "./pretrained/dinov3_vitb16.pth")
        source = "local" if os.path.exists(repo_or_dir) else "github"
        load_kwargs = {"source": source, "pretrained": True}
        if source == "local":
            load_kwargs["weights"] = weights
        self.dino_model = torch.hub.load(repo_or_dir, 'dinov3_vitb16', **load_kwargs)
        self.dino_model=self.dino_model.to('cpu')
        self.dino_normlize = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        
        in_dim = self.dino_model.blocks[0].attn.qkv.in_features
        hidden_dims=hidden_dims
        out_dims=[256, 512, 1024, 1024]
        # modules
        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_dim, out_dim, kernel_size=1, stride=1, padding=0,
            ) for out_dim in out_dims
        ])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(
                out_dims[0], out_dims[0], kernel_size=4, stride=4, padding=0
            ),
            nn.ConvTranspose2d(
                out_dims[1], out_dims[1], kernel_size=2, stride=2, padding=0
            ),
            nn.Identity(),
            nn.Conv2d(out_dims[3], out_dims[3], kernel_size=3, stride=2, padding=1)
        ])
        self.layer_rn = nn.ModuleList([
            nn.Conv2d(out_dims[0]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(out_dims[1]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(out_dims[2]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(out_dims[3]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
        ])

        self.refinenet = nn.ModuleList([
            FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
            FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
            FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
            FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
        ])
        
        self.project_l=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_dim, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(hidden_dims, hidden_dims//2, kernel_size=3, stride=1, padding=1, bias=False),
                                       )

        self.fuse_l=nn.Sequential(nn.Conv2d(hidden_dims+hidden_dims//2+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False)
                                 ,nn.LeakyReLU(inplace=True),
                                 nn.Conv2d(hidden_dims, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),)
        
        self.skip_l=nn.Conv2d(hidden_dims+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.output_conv = nn.Conv2d(hidden_dims, output_dim, kernel_size=3, stride=1, padding=1)

    def forward(self, images, output_size=None,head_images=None):
        self.dino_model.to(images.device)
        batch_size=images.shape[0]
        
        # Ensure images are in [B, C, H, W] format. Normalization expects 3 channels dimension at index 1.
        if images.shape[1] != 3 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2).contiguous()
            
        images = self.dino_normlize(images)
        patch_h, patch_w = images.shape[-2]//16, images.shape[-1]//16
        
        image_features = self.dino_model.get_intermediate_layers(images, n=12)
        # low_level_features, *image_features = image_features
        
        raw_intermediate_layers_for_kv = []
        for feature in image_features:
            # [B, N_patches, C] [B, C, H, W]
            # feature_map = feature.permute(0, 2, 1).reshape(
            #     batch_size, feature.shape[-1], patch_h, patch_w
            # ).contiguous()
            # / 32x32
            raw_intermediate_layers_for_kv.append(feature)
        # context_sequence = torch.cat(raw_intermediate_layers_for_kv, dim=1)
        # out_features = []
        # for i, feature in enumerate(image_features):
        #     feature = feature.permute(0, 2, 1).reshape(
        #         (feature.shape[0], feature.shape[-1], patch_h, patch_w)
        #     ).contiguous()
        #     feature = self.projects[i](feature)
        #     feature = self.resize_layers[i](feature)
            
        #     feature = torch.cat([
        #             torchvision.transforms.functional.resize(images, (feature.shape[-2], feature.shape[-1]), antialias=True).detach(),
        #             feature
        #         ], dim=1
        #     )
        #     out_features.append(feature)
        # layer_rns = []
        # for i, feature in enumerate(out_features):
        #     layer_rns.append(self.layer_rn[i](feature))
        
        # path_ = self.refinenet[0](layer_rns[3], size=layer_rns[2].shape[2:])
        
        # path_ = self.refinenet[1](path_, layer_rns[2], size=layer_rns[1].shape[2:])
        
        # path_ = self.refinenet[2](path_, layer_rns[1], size=layer_rns[0].shape[2:])
        
        # path_ = self.refinenet[3](path_, layer_rns[0])
        
        # path_=nn.functional.interpolate(path_, output_size,mode="bilinear",align_corners=False)
        # image_l=nn.functional.interpolate(images, output_size,mode="bilinear",align_corners=False).detach()
        # low_level_features = low_level_features.permute(0, 2, 1).reshape((low_level_features.shape[0], low_level_features.shape[-1], patch_h, patch_w)).contiguous()
        
        # low_level_features=self.project_l(low_level_features)
        # low_level_features=nn.functional.interpolate(low_level_features, output_size,mode="bilinear",align_corners=False)
        
        # path_=torch.cat([path_,image_l],dim=1)
        # path_=self.fuse_l(torch.cat([path_,low_level_features],dim=1))+self.skip_l(path_)
        
        # out = self.output_conv(path_)
        
        out_global = image_features[-1]
        # print(image_features.shape)
        res_dict={'f_list':raw_intermediate_layers_for_kv,'f_global':out_global}
        return res_dict
# class DINO_Enocder(L.LightningModule):
#     def __init__(self, output_dim=128,hidden_dims=256):
#         super().__init__()
        
#         self.dino_model = torch.hub.load("./pretrained/dinov3", "dinov3_vitb16", source="local", pretrained=True, weights="./pretrained/dinov3_vitb16.pth")
#         self.dino_model=self.dino_model.to('cpu')
#         self.dino_normlize = torchvision.transforms.Normalize(
#             mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
#         )
        
#         in_dim = self.dino_model.blocks[0].attn.qkv.in_features
#         hidden_dims=hidden_dims
#         out_dims=[256, 512, 1024, 1024]
#         # modules
#         self.projects = nn.ModuleList([
#             nn.Conv2d(
#                 in_dim, out_dim, kernel_size=1, stride=1, padding=0,
#             ) for out_dim in out_dims
#         ])
#         self.resize_layers = nn.ModuleList([
#             nn.ConvTranspose2d(
#                 out_dims[0], out_dims[0], kernel_size=4, stride=4, padding=0
#             ),
#             nn.ConvTranspose2d(
#                 out_dims[1], out_dims[1], kernel_size=2, stride=2, padding=0
#             ),
#             nn.Identity(),
#             nn.Conv2d(out_dims[3], out_dims[3], kernel_size=3, stride=2, padding=1)
#         ])
#         self.layer_rn = nn.ModuleList([
#             nn.Conv2d(out_dims[0]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.Conv2d(out_dims[1]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.Conv2d(out_dims[2]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.Conv2d(out_dims[3]+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
#         ])

#         self.refinenet = nn.ModuleList([
#             FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
#             FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
#             FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
#             FeatureFusionBlock(hidden_dims, nn.ReLU(False)),
#         ])
        
#         self.project_l=nn.Sequential(
#             nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
#             nn.Conv2d(in_dim, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
#             nn.Conv2d(hidden_dims, hidden_dims//2, kernel_size=3, stride=1, padding=1, bias=False),
#                                        )

#         self.fuse_l=nn.Sequential(nn.Conv2d(hidden_dims+hidden_dims//2+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False)
#                                  ,nn.LeakyReLU(inplace=True),
#                                  nn.Conv2d(hidden_dims, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False),)
        
#         self.skip_l=nn.Conv2d(hidden_dims+3, hidden_dims, kernel_size=3, stride=1, padding=1, bias=False)
#         self.output_conv = nn.Conv2d(hidden_dims, output_dim, kernel_size=3, stride=1, padding=1)

#     def forward(self, images, output_size=None,head_images=None):
#         self.dino_model.to(images.device)
#         batch_size=images.shape[0]
#         images = self.dino_normlize(images)
#         patch_h, patch_w = images.shape[-2]//16, images.shape[-1]//16
        
#         image_features = self.dino_model.get_intermediate_layers(images, n=5)
#         low_level_features, *image_features = image_features
#         out_features = []
#         for i, feature in enumerate(image_features):
#             feature = feature.permute(0, 2, 1).reshape(
#                 (feature.shape[0], feature.shape[-1], patch_h, patch_w)
#             ).contiguous()
#             feature = self.projects[i](feature)
#             feature = self.resize_layers[i](feature)
            
#             feature = torch.cat([
#                     torchvision.transforms.functional.resize(images, (feature.shape[-2], feature.shape[-1]), antialias=True).detach(),
#                     feature
#                 ], dim=1
#             )
#             out_features.append(feature)
#         layer_rns = []
#         for i, feature in enumerate(out_features):
#             layer_rns.append(self.layer_rn[i](feature))
        
#         path_ = self.refinenet[0](layer_rns[3], size=layer_rns[2].shape[2:])
        
#         path_ = self.refinenet[1](path_, layer_rns[2], size=layer_rns[1].shape[2:])
        
#         path_ = self.refinenet[2](path_, layer_rns[1], size=layer_rns[0].shape[2:])
        
#         path_ = self.refinenet[3](path_, layer_rns[0])
        
#         path_=nn.functional.interpolate(path_, output_size,mode="bilinear",align_corners=False)
#         image_l=nn.functional.interpolate(images, output_size,mode="bilinear",align_corners=False).detach()
#         low_level_features = low_level_features.permute(0, 2, 1).reshape((low_level_features.shape[0], low_level_features.shape[-1], patch_h, patch_w)).contiguous()
        
#         low_level_features=self.project_l(low_level_features)
#         low_level_features=nn.functional.interpolate(low_level_features, output_size,mode="bilinear",align_corners=False)
        
#         path_=torch.cat([path_,image_l],dim=1)
#         path_=self.fuse_l(torch.cat([path_,low_level_features],dim=1))+self.skip_l(path_)
        
#         out = self.output_conv(path_)
        
#         out_global = image_features[-1]
#         # print(image_features.shape)
#         res_dict={'f_map1':out,'f_global':out_global}
#         return res_dict


class FeatureFusionBlock(L.LightningModule):
    """Feature fusion block.
    """

    def __init__(self, features, activation, deconv=False, bn=False, expand=False, align_corners=False, size=None):
        """Init.

        Args:
            features (int): number of features
        """
        super(FeatureFusionBlock, self).__init__()

        self.deconv = deconv
        self.align_corners = align_corners

        self.groups=1

        self.expand = expand
        out_features = features
        if self.expand==True:
            out_features = features//2
        
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)

        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)
        
        self.skip_add = nn.quantized.FloatFunctional()

        self.size=size

    def forward(self, *xs, size=None):
        """Forward pass.

        Returns:
            tensor: output
        """
        output = xs[0]

        if len(xs) == 2:
            res = self.resConfUnit1(xs[1])
            output = self.skip_add.add(output, res)

        output = self.resConfUnit2(output)

        if (size is None) and (self.size is None):
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": self.size}
        else:
            modifier = {"size": size}
        output = nn.functional.interpolate(
            output, **modifier, mode="bilinear", align_corners=self.align_corners
        )
        output = self.out_conv(output)
        return output

class ResidualConvUnit(L.LightningModule):
    """Residual convolution module.
    """
    def __init__(self, features, activation, bn):
        """Init.

        Args:
            features (int): number of features
        """
        super().__init__()

        self.bn = bn

        self.groups=1

        self.conv1 = nn.Conv2d(
            features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups
        )
        
        self.conv2 = nn.Conv2d(
            features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups
        )

        if self.bn==True:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)

        self.activation = activation

        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x):
        """Forward pass.
        Args:
            x (tensor): input

        Returns:
            tensor: output
        """
        
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn==True:
            out = self.bn1(out)
       
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn==True:
            out = self.bn2(out)

        if self.groups > 1:
            out = self.conv_merge(out)

        return self.skip_add.add(out, x)
