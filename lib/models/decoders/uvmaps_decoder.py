import os
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
from pytorch3d import ops

from lib.mmutils import xavier_init, constant_init
import numpy as np
import time
import cv2
import math
from simple_knn._C import distCUDA2
from pytorch3d.transforms import quaternion_to_matrix, matrix_to_quaternion

from ..uv_region_manager import UVRegionManager, UVRegion, SMPLX_JOINT_TO_REGION, NUM_REGIONS

from ..deformers import SMPLXDeformer_gender
from ..renderers import GRenderer, get_covariance, batch_rodrigues 
from lib.ops import TruncExp
import torchvision

from lib.utils.train_util import main_print
from lib.models.decoders.styleunet import StyleUNet
def ensure_dtype(input_tensor, target_dtype=torch.float32):
    """
    Ensure tensor dtype matches target dtype.
    If not, convert it.
    """
    if input_tensor.dtype != target_dtype:
        input_tensor = input_tensor.to(dtype=target_dtype)
    return input_tensor


class UVNDecoder_gender(nn.Module):

    activation_dict = {
        'relu': nn.ReLU,
        'silu': nn.SiLU,
        'softplus': nn.Softplus,
        'trunc_exp': TruncExp,
        'sigmoid': nn.Sigmoid}

    def __init__(self,
                 *args,
                 interp_mode='bilinear',
                 base_layers=[3 * 32, 128],
                 density_layers=[128, 1],
                 color_layers=[128, 128, 3],
                 offset_layers=[128, 3],
                 scale_layers=[128, 3],
                 radius_layers=[128, 3],
                 rot_layers=[128, 4],
                 use_dir_enc=True,
                 dir_layers=None,
                 scene_base_size=None,
                 scene_rand_dims=(0, 1),
                 activation='silu',
                 sigma_activation='sigmoid',
                 sigmoid_saturation=0.001,
                 code_dropout=0.0,
                 flip_z=False,
                 extend_z=False,
                 gender='neutral',
                 multires=0,
                 bg_color=0,
                 image_size=1024,
                 superres=False,
                 focal = 1280, # the default focal defination
                 reshape_type=None, # if true, it will create a cnn layers to upsample the uv features
                 fix_sigma=False, #  if true, the density of GS will be fixed
                 up_cnn_in_channels = None, #  the channel number of the upsample cnn
                 vithead_param=None, # the vit head for decode to uv features
                 is_sub2=True, # if true, will use the sub2 uv map
                 is_training=False, # if true, will use the sub2 uv map
                 refiner_param=None,
                 use_texture_detail_refiner=True,
                 texture_detail_channels=64,
                 texture_detail_strength=0.15,
                 use_clothing_shell=False,
                 clothing_shell_layers=2,
                 clothing_shell_offset=0.035,
                 clothing_shell_opacity_scale=0.75,
                 clothing_shell_radius_scale=1.10,
                 **kwargs):
        super().__init__()
        self.interp_mode = interp_mode
        self.in_chn = base_layers[0]
        self.use_dir_enc = use_dir_enc
        self.training = is_training

        if scene_base_size is None:
            self.scene_base = None
        else:
            rand_size = [1 for _ in scene_base_size]
            for dim in scene_rand_dims:
                rand_size[dim] = scene_base_size[dim]
            init_base = torch.randn(rand_size).expand(scene_base_size).clone()
            self.scene_base = nn.Parameter(init_base)
        self.dir_encoder = None
        self.sigmoid_saturation = sigmoid_saturation
        self.deformer = SMPLXDeformer_gender(gender, is_sub2=is_sub2)

        self.renderer = GRenderer(image_size=image_size, bg_color=bg_color, f=focal)
        if superres:
            self.superres = None
        else:
            self.superres = None
        self.gender= gender
        self.use_texture_detail_refiner = bool(use_texture_detail_refiner)
        self.texture_detail_strength = float(texture_detail_strength)
        self.use_clothing_shell = bool(use_clothing_shell)
        self.clothing_shell_layers = int(clothing_shell_layers)
        self.clothing_shell_offset = float(clothing_shell_offset)
        self.clothing_shell_opacity_scale = float(clothing_shell_opacity_scale)
        self.clothing_shell_radius_scale = float(clothing_shell_radius_scale)
        self.reshape_type = reshape_type
        if reshape_type=='cnn':
            if up_cnn_in_channels is None:
                 raise ValueError("'cnn' reshape_type requires up_cnn_in_channels to be specified.")
            self.upsample_conv = torch.nn.ConvTranspose2d(512, 32, kernel_size=4, stride=4,).cuda()
                                                 
        elif reshape_type == 'VitHead': # changes the up block's layernorm into the feature channel norm instead of the full image norm
            from lib.models.decoders.vit_head_patch import VitHead
            self.upsample_conv = VitHead(**vithead_param)
            # 256, 128, 128 -> 128, 256, 256 -> 64, 512, 512, ->32, 1024, 1024
        
        # IDOL-style Gaussian initialization assets are not committed to this
        # repository. Put them under assets/idol_cache/{cache,cache_sub2}, or
        # set DIGS_IDOL_CACHE_DIR to a custom directory with the same layout.
        cache_root = os.environ.get("DIGS_IDOL_CACHE_DIR", os.path.join("assets", "idol_cache"))
        base_cache_dir = os.path.join(cache_root, "cache_sub2" if is_sub2 else "cache")
        if gender == 'neutral':
            select_uv = torch.as_tensor(np.load(base_cache_dir+'/init_uv_smplx_newNeutral.npy'))
            self.register_buffer('select_coord', select_uv.unsqueeze(0)*2.-1.)

            init_pcd = torch.as_tensor(np.load(base_cache_dir+'/init_pcd_smplx_newNeutral.npy'))
            self.register_buffer('init_pcd', init_pcd.unsqueeze(0), persistent=False) # 0.9-- -1
        elif gender == 'male':
            assert NotImplementedError("Haven't create the init_uv_smplx_thu in v_template")
            select_uv = torch.as_tensor(np.load(base_cache_dir+'/init_uv_smplx_thu.npy'))
            self.register_buffer('select_coord', select_uv.unsqueeze(0)*2.-1.)

            init_pcd = torch.as_tensor(np.load(base_cache_dir+'/init_pcd_smplx_thu.npy'))
            self.register_buffer('init_pcd', init_pcd.unsqueeze(0), persistent=False) # 0.9-- -1
        self.num_init = self.init_pcd.shape[1]
        main_print(f"!!!!!!!!!!!!!!!!!!! cur points number are {self.num_init} !!!!!!!!!!!!!!!!!!!")

        self.init_pcd = self.init_pcd 

        self.multires = multires # 0 Haven't 
        if multires > 0:
            uv_map = torch.as_tensor(np.load(base_cache_dir+'/init_uvmap_smplx_thu.npy'))
            pcd_map = torch.as_tensor(np.load(base_cache_dir+'/init_posmap_smplx_thu.npy'))
            input_coord = torch.cat([pcd_map, uv_map], dim=1)
            self.register_buffer('input_freq', input_coord, persistent=False)
            base_layers[0] += 5
            color_layers[0] += 5
        else:
            self.init_uv = None

        activation_layer = self.activation_dict[activation.lower()]
        
        # self.feature_conv = nn.Sequential(
        #     nn.Conv2d(16, 128, kernel_size=3, stride=1, padding=1),
        #     activation_layer(),
        #     nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
        #     activation_layer(),
        #     nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
        # )
        # self.color_enhancer_cnn = nn.Sequential(
        # #: RGB (3) + DINO (32)
        #     nn.Conv2d(9 + 32, 64, kernel_size=3, padding=1),
        #     nn.SiLU(inplace=True),
        #     nn.Conv2d(64, 64, kernel_size=3, padding=1),
        #     nn.SiLU(inplace=True),
        # nn.Conv2d(64, 9, kernel_size=1) #: RGB (3)
        # )

        base_net = [] # linear (in=18, out=64, bias=True)
        for i in range(len(base_layers) - 1):
            base_net.append(nn.Conv2d(base_layers[i], base_layers[i + 1], 3, padding=1))
            if i != len(base_layers) - 2:
                base_net.append(nn.BatchNorm2d(base_layers[i+1]))
                base_net.append(activation_layer())
        self.base_net = nn.Sequential(*base_net)
        self.base_bn = nn.BatchNorm2d(base_layers[-1])
        self.base_activation = activation_layer()

        density_net = [] # linear(in=64, out=1, bias=True), sigmoid
        for i in range(len(density_layers) - 1):
            density_net.append(nn.Conv2d(density_layers[i], density_layers[i + 1], 1))
            if i != len(density_layers) - 2:
                density_net.append(nn.BatchNorm2d(density_layers[i+1]))
                density_net.append(activation_layer())

        density_net.append(self.activation_dict[sigma_activation.lower()]())
        self.density_net = nn.Sequential(*density_net)

        offset_net = [] # linear(in=64, out=1, bias=True), sigmoid
        for i in range(len(offset_layers) - 1):
            offset_net.append(nn.Conv2d(offset_layers[i], offset_layers[i + 1], 1))
            if i != len(offset_layers) - 2:
                offset_net.append(nn.BatchNorm2d(offset_layers[i+1]))
                offset_net.append(activation_layer())
        self.offset_net = nn.Sequential(*offset_net)

        # --- Modified: Separate nets for radius (scale) and rotation ---
        # radius_layers radius_net (Scale)
        # radius_net = []
        # for i in range(len(radius_layers) - 1):
        #     radius_net.append(nn.Conv2d(radius_layers[i], radius_layers[i + 1], 1))
        #     if i != len(radius_layers) - 2:
        #         radius_net.append(nn.BatchNorm2d(radius_layers[i+1]))
        #         radius_net.append(activation_layer())
        # radius_net.append(nn.Sigmoid()) # Scale
        # self.radius_net = nn.Sequential(*radius_net)

        radius_rot_net = []
        for i in range(len(radius_layers) - 1):
            radius_rot_net.append(nn.Conv2d(radius_layers[i], radius_layers[i + 1], 1))
            if i != len(radius_layers) - 2:
                radius_rot_net.append(nn.BatchNorm2d(radius_layers[i+1]))
                radius_rot_net.append(activation_layer())
        # radius_rot_net.append(nn.Sigmoid()) # Scale
        self.radius_rot_net = nn.Sequential(*radius_rot_net)
        # # scale_layers rot_net (Rotation)
        # # scale_layers
        # rot_net = []
        # for i in range(len(rot_layers) - 1):
        #     rot_net.append(nn.Conv2d(rot_layers[i], rot_layers[i + 1], 1))
        #     if i != len(rot_layers) - 2:
        #         rot_net.append(nn.BatchNorm2d(rot_layers[i+1]))
        #         rot_net.append(activation_layer())
        # # rot_net.append(nn.Sigmoid()) # Rotation
        # self.rot_net = nn.Sequential(*rot_net)

        self.dir_net = None
        color_net = [] # linear(in=64, out=3, bias=True), sigmoid
        for i in range(len(color_layers) - 2):
            color_net.append(nn.Conv2d(color_layers[i], color_layers[i + 1], kernel_size=3, padding=1))
            color_net.append(nn.BatchNorm2d(color_layers[i+1]))
            color_net.append(activation_layer())
        color_net.append(nn.Conv2d(color_layers[-2], color_layers[-1], kernel_size=1))
        color_net.append(nn.Sigmoid())
        self.color_net = nn.Sequential(*color_net)
        self.code_dropout = nn.Dropout2d(code_dropout) if code_dropout > 0 else None

        self.texture_detail_refiner = None
        if self.use_texture_detail_refiner:
            detail_in_dim = color_layers[0] + 6  # tex/code features + RGB + RGB high-frequency residual
            self.texture_detail_refiner = nn.Sequential(
                nn.Conv2d(detail_in_dim, texture_detail_channels, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(texture_detail_channels, texture_detail_channels, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(texture_detail_channels, 3, kernel_size=1),
            )
            # Start from the pretrained decoder behavior and learn only a residual.
            nn.init.zeros_(self.texture_detail_refiner[-1].weight)
            nn.init.zeros_(self.texture_detail_refiner[-1].bias)
        
        self.nerual_refiner = StyleUNet(**refiner_param)

        self.flip_z = flip_z
        self.extend_z = extend_z

        if self.gender == 'neutral':
            init_rot = torch.as_tensor(np.load(base_cache_dir+'/init_rot_smplx_newNeutral.npy'))
            self.register_buffer('init_rot', init_rot, persistent=False)

            face_mask = torch.as_tensor(np.load(base_cache_dir+'/face_mask_thu_newNeutral.npy'))
            self.register_buffer('face_mask', face_mask.unsqueeze(0), persistent=False)

            hands_mask = torch.as_tensor(np.load(base_cache_dir+'/hands_mask_thu_newNeutral.npy'))
            self.register_buffer('hands_mask', hands_mask.unsqueeze(0), persistent=False)

            outside_mask = torch.as_tensor(np.load(base_cache_dir+'/outside_mask_thu_newNeutral.npy'))
            self.register_buffer('outside_mask', outside_mask.unsqueeze(0), persistent=False)
        else:
            assert NotImplementedError("Haven't create the init_rot in v_template")
            init_rot = torch.as_tensor(np.load(base_cache_dir+'/init_rot_smplx_thu.npy'))
            self.register_buffer('init_rot', init_rot, persistent=False)

            face_mask = torch.as_tensor(np.load(base_cache_dir+'/face_mask_thu.npy'))
            self.register_buffer('face_mask', face_mask.unsqueeze(0), persistent=False)

            hands_mask = torch.as_tensor(np.load(base_cache_dir+'/hands_mask_thu.npy'))
            self.register_buffer('hands_mask', hands_mask.unsqueeze(0), persistent=False)

            outside_mask = torch.as_tensor(np.load(base_cache_dir+'/outside_mask_thu.npy'))
            self.register_buffer('outside_mask', outside_mask.unsqueeze(0), persistent=False)

        self.iter = 0
        self.init_weights()
        self.if_rotate_gaussian = False
        self.fix_sigma = fix_sigma

        # Implementation note.
        # lbs_weights mesh
        self._build_point_region_weights()
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                xavier_init(m, distribution='uniform')
        if self.dir_net is not None:
            constant_init(self.dir_net[-1], 0)
        if self.offset_net is not None:
            self.offset_net[-1].weight.data.uniform_(-1e-5, 1e-5)
            self.offset_net[-1].bias.data.zero_()

    @staticmethod
    def _high_frequency_residual(x, kernel_size=5):
        low = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        return x - low

    def _refine_rgb_map(self, rgbs, texture_features):
        if self.texture_detail_refiner is None:
            return rgbs
        rgb_hf = self._high_frequency_residual(rgbs)
        detail_input = torch.cat([texture_features, rgbs, rgb_hf], dim=1)
        detail = torch.tanh(self.texture_detail_refiner(detail_input)) * self.texture_detail_strength
        return torch.clamp(rgbs + detail, 0.0, 1.0)

    def _repeat_mask_to_length(self, mask, target_len, device, num_scenes):
        mask = mask.to(device=device, dtype=torch.bool).view(1, -1).repeat(num_scenes, 1)
        cur_len = mask.shape[1]
        if cur_len < target_len:
            pad = torch.zeros(num_scenes, target_len - cur_len, device=device, dtype=torch.bool)
            mask = torch.cat([mask, pad], dim=1)
        elif cur_len > target_len:
            mask = mask[:, :target_len]
        return mask

    def _append_clothing_shell_points(self, xyzs, sigmas, rgbs, radius, normals, quat_def_batch):
        if not self.use_clothing_shell or self.clothing_shell_layers <= 0:
            return xyzs, sigmas, rgbs, radius, normals, quat_def_batch

        def _to_bnc(t, name, channels):
            """
            Canonicalize point attributes to [B, N, C].

            Some branches/deformers may return attributes as [B, C, N], [B, N],
            or [B, N, 1, C]. Clothing-shell offset arithmetic must be done in
            point-major layout [B, N, C], otherwise PyTorch broadcasts N against C
            and raises errors such as 4360 vs 3.
            """
            if t is None:
                raise RuntimeError(f"{name} is None")

            if t.ndim == 4:
                # Common deformer output: [B, N, 1, C] or [B, 1, N, C]
                if t.shape[2] == 1:
                    t = t.squeeze(2)
                elif t.shape[1] == 1:
                    t = t.squeeze(1)
                else:
                    raise RuntimeError(
                        f"Cannot canonicalize {name}: expected singleton pose/view dim, got {tuple(t.shape)}"
                    )

            if t.ndim == 2:
                t = t.unsqueeze(-1)

            if t.ndim != 3:
                raise RuntimeError(
                    f"Expected {name} to be 3D [B,N,C] or [B,C,N], got {tuple(t.shape)}"
                )

            if t.shape[-1] == channels:
                return t.contiguous()

            if t.shape[1] == channels:
                return t.transpose(1, 2).contiguous()

            raise RuntimeError(
                f"Cannot canonicalize {name} to [B,N,{channels}]: got {tuple(t.shape)}"
            )

        # Keep all point-wise attributes in the same [B, N, C] layout before masking.
        xyzs = _to_bnc(xyzs, "xyzs", 3)
        sigmas = _to_bnc(sigmas, "sigmas", 1)
        rgbs = _to_bnc(rgbs, "rgbs", 3)
        radius = _to_bnc(radius, "radius", 3)
        normals_point = _to_bnc(normals, "normals", 3)
        quat_def_batch = _to_bnc(quat_def_batch, "quat_def_batch", 4)

        n_points = xyzs.shape[1]

        for name, t in {
            "sigmas": sigmas,
            "rgbs": rgbs,
            "radius": radius,
            "normals": normals_point,
            "quat_def_batch": quat_def_batch,
        }.items():
            if t.shape[1] != n_points:
                raise RuntimeError(
                    f"{name} point count does not match xyzs: {tuple(t.shape)} vs xyzs={tuple(xyzs.shape)}"
                )

        outside_mask = self.outside_mask.reshape(-1).bool().to(xyzs.device)
        face_mask = self.face_mask.reshape(-1).bool().to(xyzs.device)
        hands_mask = self.hands_mask.reshape(-1).bool().to(xyzs.device)

        shell_mask = outside_mask & ~face_mask & ~hands_mask

        if not bool(shell_mask.any()):
            return xyzs, sigmas, rgbs, radius, normals_point, quat_def_batch

        if shell_mask.numel() != n_points:
            raise RuntimeError(
                "clothing shell mask does not match Gaussian point count: "
                f"mask={shell_mask.numel()}, xyzs={tuple(xyzs.shape)}"
            )

        base_xyz = xyzs[:, shell_mask, :]
        base_normals = F.normalize(normals_point[:, shell_mask, :], dim=-1, eps=1e-6)
        base_sigmas = sigmas[:, shell_mask, :] * self.clothing_shell_opacity_scale
        base_rgbs = rgbs[:, shell_mask, :]
        base_radius = radius[:, shell_mask, :] * self.clothing_shell_radius_scale
        base_quat = quat_def_batch[:, shell_mask, :]

        shell_xyzs, shell_sigmas, shell_rgbs = [], [], []
        shell_radius, shell_normals, shell_quats = [], [], []

        for layer_idx in range(self.clothing_shell_layers):
            offset = self.clothing_shell_offset * float(layer_idx + 1)

            shell_xyzs.append(base_xyz + base_normals * offset)
            shell_sigmas.append(base_sigmas)
            shell_rgbs.append(base_rgbs)
            shell_radius.append(base_radius)
            shell_normals.append(base_normals)
            shell_quats.append(base_quat)

        xyzs = torch.cat([xyzs] + shell_xyzs, dim=1)
        sigmas = torch.cat([sigmas] + shell_sigmas, dim=1)
        rgbs = torch.cat([rgbs] + shell_rgbs, dim=1)
        radius = torch.cat([radius] + shell_radius, dim=1)
        normals = torch.cat([normals_point] + shell_normals, dim=1)
        quat_def_batch = torch.cat([quat_def_batch] + shell_quats, dim=1)

        return xyzs, sigmas, rgbs, radius, normals, quat_def_batch

    def _build_point_region_weights(self):
        'Model component documentation.'
        lbs_weights = self.deformer.body_model.lbs_weights.detach()  # (N_mesh_verts, 55)
        N_joints = lbs_weights.shape[1]
        
        # 14
        vertex_region_weights = torch.zeros(
            lbs_weights.shape[0], NUM_REGIONS, 
            device=lbs_weights.device, dtype=lbs_weights.dtype
        )
        for joint_idx, region_idx in SMPLX_JOINT_TO_REGION.items():
            if joint_idx < N_joints:
                vertex_region_weights[:, region_idx] += lbs_weights[:, joint_idx]
        
        # Implementation note.
        w_sum = vertex_region_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        vertex_region_weights = vertex_region_weights / w_sum  # (N_mesh_verts, 14)
        
        # mesh Gaussian
        # Gaussian select_coord UV
        # uvmap_f_idx uvmap_f_bary
        # 
        # Gaussian init_pcd T-pose
        # KNN Gaussian mesh
        
        # 2 UV
        # select_coord -> uvmap_f_idx -> faces_tensor -> vertex lbs -> region
        # select_coord face index grid_sample
        # KNN
        
        from pytorch3d import ops
        
        init_pcd = self.init_pcd  # (1, N_gaussian, 3)
        mesh_verts = self.deformer.body_model.v_template.unsqueeze(0)  # (1, N_mesh, 3)
        
        # KNN: Gaussian mesh
        _, idx, _ = ops.knn_points(
            init_pcd.float(), mesh_verts.float(), K=4, return_nn=True
        )  # idx: (1, N_gaussian, 4)
        
        # 4
        nearest_region_weights = vertex_region_weights[idx[0]]  # (N_gaussian, 4, 14)
        point_region_weights = nearest_region_weights.mean(dim=1)  # (N_gaussian, 14)
        
        # Implementation note.
        pr_sum = point_region_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        point_region_weights = point_region_weights / pr_sum
        
        # buffer
        self.register_buffer(
            'point_region_weights', 
            point_region_weights.unsqueeze(0),  # (1, N_gaussian, 14)
            persistent=False
        )
        
        # Point-level semantic ids are useful for region-aware regularization
        # and for checking whether the initial Gaussian budget is balanced.
        hard_assignment = point_region_weights.argmax(dim=-1)
        self.register_buffer(
            'point_region_ids',
            hard_assignment.unsqueeze(0),
            persistent=False,
        )
        self._log_initial_point_distribution(hard_assignment)

    def _log_initial_point_distribution(self, hard_assignment):
        total = int(hard_assignment.numel())
        main_print("")
        main_print("[InitPointCloud] Gaussian initialization distribution")
        main_print(f"[InitPointCloud] total points: {total}")
        main_print("[InitPointCloud] SMPL-X/LBS regions:")
        for r in range(NUM_REGIONS):
            count = int((hard_assignment == r).sum().item())
            name = UVRegionManager.REGION_NAMES.get(r, f'region_{r}')
            ratio = 100.0 * count / max(total, 1)
            main_print(f"  - {name:<16}: {count:>7d} ({ratio:5.2f}%)")

        masks = {
            'face_mask': self.face_mask.reshape(-1).bool(),
            'hands_mask': self.hands_mask.reshape(-1).bool(),
            'outside_mask': self.outside_mask.reshape(-1).bool(),
        }
        union_mask = torch.zeros(total, dtype=torch.bool, device=hard_assignment.device)
        main_print("[InitPointCloud] cached binary masks:")
        for name, mask in masks.items():
            if mask.numel() != total:
                main_print(f"  - {name:<16}: shape mismatch {tuple(mask.shape)} vs total={total}")
                continue
            mask = mask.to(hard_assignment.device)
            union_mask |= mask
            count = int(mask.sum().item())
            ratio = 100.0 * count / max(total, 1)
            main_print(f"  - {name:<16}: {count:>7d} ({ratio:5.2f}%)")

        body_core = int((~union_mask).sum().item())
        main_print(f"  - body_core       : {body_core:>7d} ({100.0 * body_core / max(total, 1):5.2f}%)")

        if self.use_clothing_shell and all(mask.numel() == total for mask in masks.values()):
            clothing_mask = (
                masks['outside_mask'].to(hard_assignment.device)
                & ~masks['face_mask'].to(hard_assignment.device)
                & ~masks['hands_mask'].to(hard_assignment.device)
            )
            shell_sources = int(clothing_mask.sum().item())
            shell_extra = shell_sources * max(self.clothing_shell_layers, 0)
            main_print(
                "[InitPointCloud] clothing shell: "
                f"source={shell_sources}, layers={self.clothing_shell_layers}, "
                f"extra_render_points={shell_extra}, render_total={total + shell_extra}"
            )

        overlap_face_hands = int((masks['face_mask'].to(hard_assignment.device) & masks['hands_mask'].to(hard_assignment.device)).sum().item())
        overlap_face_outside = int((masks['face_mask'].to(hard_assignment.device) & masks['outside_mask'].to(hard_assignment.device)).sum().item())
        overlap_hands_outside = int((masks['hands_mask'].to(hard_assignment.device) & masks['outside_mask'].to(hard_assignment.device)).sum().item())
        main_print(
            "[InitPointCloud] mask overlaps: "
            f"face&hands={overlap_face_hands}, "
            f"face&outside={overlap_face_outside}, "
            f"hands&outside={overlap_hands_outside}"
        )
        main_print("")

    def resize_with_padding_tensor(self, image_tensor, target_res, fill_color=(1.0, 1.0, 1.0)):
        'Model component documentation.'
        target_h, target_w = target_res
        c, original_h, original_w = image_tensor.shape

        # 1.
        # Tensor float
        ratio = min(float(target_w) / original_w, float(target_h) / original_h)
        new_h = int(original_h * ratio)
        new_w = int(original_w * ratio)
        
        # 0
        new_h = max(1, new_h)
        new_w = max(1, new_w)

        # 2. (PyTorch interpolate)
        if new_h != original_h or new_w != original_w:
            # interpolate [N, C, H, W] unsqueeze squeeze
            resized_img = F.interpolate(image_tensor.unsqueeze(0), size=(new_h, new_w), mode='bilinear', align_corners=False).squeeze(0)
        else:
            resized_img = image_tensor

        # 3.
        padded_img = torch.full((c, target_h, target_w), fill_color[0], device=image_tensor.device, dtype=image_tensor.dtype)
        
        if c == 3 and len(fill_color) == 3:
             padded_img[0, :, :] = fill_color[0]
             padded_img[1, :, :] = fill_color[1]
             padded_img[2, :, :] = fill_color[2]

        # 4.
        # x Width (), y Height ()
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        
        # [Critical Fix]
        end_y = paste_y + new_h
        end_x = paste_x + new_w
        
        # : [C, H, W] -> [:, y_range, x_range]
        # : resized_img
        # 
        # tensor
        padded_img[:, paste_y:end_y, paste_x:end_x] = resized_img
        
        return padded_img
        
    def extract_pcd(self, code, smpl_params, init=False, zeros_hands_off=False, dino_features_512=None):
        '''
        Args:
            B == num_scenes
            code (tensor): latent code. shape: [B, C, H, W]
            smpl_params (tensor): SMPL parameters. shape: [B_pose, 189]
            init (bool): Not used
        Returns:
            defm_pcd (tensor): deformed point cloud. shape: [B, N, B_pose, 3]
            sigmas, rgbs, offset, radius, rot(tensor): GS attributes. shape: [B, N, C]
            tfs(tensor): deformation matrics. shape: [B, N, C]
        '''
        if isinstance(code, list):
            num_scenes, _, h, w = code[0].size()
        else:
            num_scenes, n_channels, h, w = code.size()
        init_pcd = self.init_pcd.repeat(num_scenes, 1, 1)  # T-posed space points, for computing the skinning weights
        
        sigmas, rgbs, radius, rot, offset = self._decode(code, init=init, dino_features_512=dino_features_512) #  the person-specify attributes of GS
        if self.fix_sigma:
            sigmas = torch.ones_like(sigmas)
        if zeros_hands_off:
            offset[self.hands_mask[...,None].expand(num_scenes, -1, 3)] = 0

        # mask = self.hands_mask[...,None].expand_as(offset)
        # offsets = torch.where(mask, torch.zeros_like(offset), offset)

        canon_pcd = init_pcd + offset
        
        self.deformer.prepare_deformer(smpl_params, num_scenes, device=canon_pcd.device)
        # defm_pcd, tfs = self.deformer(canon_pcd, rot, mask=(self.face_mask+self.outside_mask), cano=False, if_rotate_gaussian=self.if_rotate_gaussian)
        defm_pcd, tfs = self.deformer(canon_pcd, rot, mask=(self.face_mask+self.hands_mask+self.outside_mask), cano=False, if_rotate_gaussian=self.if_rotate_gaussian)

        return defm_pcd, sigmas, rgbs, offset, radius, tfs, rot

    def deform_pcd(self, code, smpl_params, init=False, zeros_hands_off=False, value=0.1):
        '''
        Args:
            B == num_scenes
            code (List): list of data
            smpl_params (tensor): SMPL parameters. shape: [B_pose, 189]
            init (bool): Not used
        Returns:
            defm_pcd (tensor): deformed point cloud. shape: [B, N, B_pose, 3]
            sigmas, rgbs, offset, radius, rot(tensor): GS attributes. shape: [B, N, C]
            tfs(tensor): deformation matrics. shape: [B, N, C]
        '''
        sigmas, rgbs, radius, rot, offset = code
        num_scenes = sigmas.shape[0]
        init_pcd = self.init_pcd.repeat(num_scenes, 1, 1)  #T-posed space points, for computing the skinning weights

        if self.fix_sigma:
            sigmas = torch.ones_like(sigmas)
        if zeros_hands_off:
            offset[self.hands_mask[...,None].expand(num_scenes, -1, 3)] = torch.clamp(offset[self.hands_mask[...,None].expand(num_scenes, -1, 3)], -value, value)
        canon_pcd = init_pcd + offset
        self.deformer.prepare_deformer(smpl_params, num_scenes, device=canon_pcd.device)
        defm_pcd, tfs = self.deformer(canon_pcd, rot, mask=(self.face_mask+self.hands_mask+self.outside_mask), cano=False, if_rotate_gaussian=self.if_rotate_gaussian)
        return defm_pcd, sigmas, rgbs, offset, radius, tfs, rot


        
    def _sample_feature(self,results,):
        # outputs, sigma_uv, offset_uv, rgbs_uv, radius_uv, rot_uv = results['output'], results['sigma'], results['offset'], results['rgbs'], results['radius'], results['rot']
        sigma = results['sigma']
        outputs = results['output']
        if isinstance(sigma, list):
            num_scenes, _, h, w = sigma[0].shape
            select_coord = self.select_coord.unsqueeze(1).repeat(num_scenes, 1, 1, 1)
        elif sigma.dim() == 4:
            num_scenes, n_channels, h, w = sigma.shape
            select_coord = self.select_coord.unsqueeze(1).repeat(num_scenes, 1, 1, 1)
        else:
            assert False
        output_attr = F.grid_sample(outputs, select_coord, mode=self.interp_mode, padding_mode='border', align_corners=False).reshape(num_scenes, 13, -1).permute(0, 2, 1)
        sigma, offset, rgbs, radius, rot = output_attr.split([1, 3, 3, 3, 3], dim=2)

        if self.sigmoid_saturation > 0:
            rgbs = rgbs * (1 + self.sigmoid_saturation * 2) - self.sigmoid_saturation
        
        radius = (radius - 0.5) * 2
        rot = (rot - 0.5) * np.pi

        return sigma, rgbs, radius, rot, offset

    def _decode_feature(self, point_code, init=False):
        if isinstance(point_code, list):
            num_scenes, _, h, w = point_code[0].shape
            geo_code, tex_code = point_code
            select_coord = self.select_coord.unsqueeze(1).repeat(num_scenes, 1, 1, 1)
            if self.multires != 0:
                input_freq = self.input_freq.repeat(num_scenes, 1, 1, 1)
        elif point_code.dim() == 4:
            num_scenes, n_channels, h, w = point_code.shape
            select_coord = self.select_coord.unsqueeze(1).repeat(num_scenes, 1, 1, 1)
            if self.multires != 0:
                input_freq = self.input_freq.repeat(num_scenes, 1, 1, 1)
            geo_code, tex_code = point_code.split(int(n_channels/2), dim=1)
        else:
            assert False

        base_in = geo_code if self.multires == 0 else torch.cat([geo_code, input_freq], dim=1)
        base_x = self.base_net(base_in)
        base_x_act = self.base_activation(self.base_bn(base_x))
    
        sigma = self.density_net(base_x_act)
        offset = self.offset_net(base_x_act)
        color_in = tex_code if self.multires == 0 else torch.cat([tex_code, input_freq], dim=1)
        rgbs_radius_rot = self.color_net(color_in)
        
        outputs = torch.cat([sigma, offset, rgbs_radius_rot], dim=1)
        
        output_attr = F.grid_sample(outputs, select_coord, mode=self.interp_mode, padding_mode='border', align_corners=False).reshape(num_scenes, 13, -1).permute(0, 2, 1)

        sigma, offset, rgbs, radius, rot = outputs.split([1, 3, 3, 3, 3], dim=1)

        if self.sigmoid_saturation > 0:
            rgbs = rgbs * (1 + self.sigmoid_saturation * 2) - self.sigmoid_saturation

        results = {'output':outputs, 'sigma': sigma, 'offset': offset, 'rgbs': rgbs, 'radius': radius, 'rot': rot}

        return results
    def _decode(self, point_code, init=False, dino_features_512=None):
        if isinstance(point_code, list):
            num_scenes, _, h, w = point_code[0].shape
            geo_code, tex_code = point_code
            select_coord = self.select_coord.unsqueeze(1).repeat(num_scenes, 1, 1, 1)
            if self.multires != 0:
                input_freq = self.input_freq.repeat(num_scenes, 1, 1, 1)
        elif point_code.dim() == 4:
            num_scenes, n_channels, h, w = point_code.shape
            select_coord = self.select_coord.unsqueeze(1).repeat(num_scenes, 1, 1, 1)
            if self.multires != 0:
                input_freq = self.input_freq.repeat(num_scenes, 1, 1, 1)
            geo_code, tex_code = point_code.split(int(n_channels/2), dim=1)
        else:
            assert False
        # geo_code = self.feature_conv(geo_code)
        # tex_code = self.feature_conv(tex_code)

        base_in = geo_code if self.multires == 0 else torch.cat([geo_code, input_freq], dim=1)
        base_x = self.base_net(base_in)
        base_x_act = self.base_activation(self.base_bn(base_x))
     
        sigma = self.density_net(base_x_act)
        offset = self.offset_net(base_x_act)

        # --- Modified: Predict radius and rot from geometry features ---
        radius_rot = self.radius_rot_net(base_x_act)
        radius, rot = radius_rot.split([3, 4], dim=1)

        # rot = self.rot_net(base_x_act)
        radius = torch.sigmoid(radius) 
        rot = F.normalize(rot, dim=1) 

        color_in = tex_code if self.multires == 0 else torch.cat([tex_code, input_freq], dim=1)
        rgbs = self.color_net(color_in)
        rgbs_refined = self._refine_rgb_map(rgbs, color_in)
        
        # # rgbs_map, radius_map, rot_map = rgbs_radius_rot.split([3, 3, 3], dim=1)
        # rgbs_scale = torch.cat([rgbs, radius], dim=1)
        # # RGB map
        # rgbs_residual = self.texture_refiner(rgbs_scale)
        # rgbs_map_refined = torch.clamp(rgbs + rgbs_residual, 0, 1) #
        
        # # ========== UV map
        # # code color_net RGB
        # # fix_sigma=true sigma=1 sigma
        # # UV map
        # with torch.no_grad():
        # # rgbs_map_refined: (B, 3, H, W), [0,1]
        # # 3 > 0.85 ""
        #     white_mask = (rgbs_map_refined > 0.95).all(dim=1, keepdim=True).float()  # (B, 1, H, W)
        #     if white_mask.sum() > 0:
        # #
        #         rgb_for_pool = rgbs_map_refined * (1 - white_mask)
        # # avg_pool ()
        #         neighbor_rgb = F.avg_pool2d(rgb_for_pool, kernel_size=31, stride=1, padding=15)
        # # avg_pool 0
        #         weight_map = F.avg_pool2d(1 - white_mask, kernel_size=31, stride=1, padding=15)
        #         neighbor_rgb = neighbor_rgb / (weight_map + 1e-6)
        #         neighbor_rgb = torch.clamp(neighbor_rgb, 0, 1)
        # #
        #         rgbs_map_refined = white_mask * neighbor_rgb + (1 - white_mask) * rgbs_map_refined
        # # ===========================================================
        
        outputs_refined = torch.cat([sigma, offset, rgbs_refined, radius, rot], dim=1)

        # outputs = torch.cat([sigma, offset, rgbs_radius_rot], dim=1)
        output_attr = F.grid_sample(outputs_refined, select_coord, mode=self.interp_mode, padding_mode='border', align_corners=False).reshape(num_scenes, 14, -1).permute(0, 2, 1)
        sigma, offset, rgbs, radius, rot = output_attr.split([1, 3, 3, 3, 4], dim=2)

        if self.sigmoid_saturation > 0:
            rgbs = rgbs * (1 + self.sigmoid_saturation * 2) - self.sigmoid_saturation
        
        radius = (radius - 0.5) * 2
        # rot = (rot - 0.5) * np.pi

        return sigma, rgbs, radius, rot, offset

    def gaussian_render(self, pcd, sigmas, rgbs, normals, rot, num_scenes, num_imgs, cameras, use_scale=False, radius=None,\
                         return_norm=False, return_viz=False, mask=None, point_mask=None, point_hand_mask=None):
        # add mask or visible points to images or select ind to images 
        '''
           render the gaussian to images
           return_norm: return the normals of the gaussian (haven't been used)
           return_viz: return the mask of the gaussian
           mask: the mask of the gaussian
        '''
        assert num_scenes == 1
        
        pcd = pcd.reshape(-1, 3)
        if use_scale: 
            dist2 = distCUDA2(pcd)
            dist2 = torch.clamp_min((dist2), 0.0000001)
            scales = torch.sqrt(dist2)[...,None].repeat(1, 3).detach() # distence between different points
            scale = (radius + 0.7) * scales  # scaling_modifier # radius[-1--1], scale of GS
            
             # scale
            min_scale = 0.002  # scale
            scale = torch.clamp_min(scale, min_scale)
            # cov3D = get_covariance(scale, rot).reshape(-1, 6) # inputs rot is the rotations
            
            # : (Decoder)
            min_sigma = 0.1 # Implementation note.
            sigmas = torch.clamp_min(sigmas, min_sigma)
        
        images_all = []
        viz_masks = [] if return_viz else None
        norm_all = [] if return_norm else None
        rendered_face_masks = [] # 2D
        rendered_hand_masks = [] # 2D

        if mask != None:
            pcd = pcd[mask]
            rgbs = rgbs[mask]
            sigmas = sigmas[mask]
            scale = scale[mask] if scale is not None else None
            rot = rot[mask] # Quaternion masking
            cov3D = cov3D[mask]
            normals = normals[mask]
            if point_mask is not None:
                point_mask = point_mask[mask]
            if point_hand_mask is not None:
                point_hand_mask = point_hand_mask[mask]
        if 1:
            for i in range(num_imgs):
                # print(cameras[i].shape)
                self.renderer.prepare(cameras[i])

                raw_image = self.renderer.render_gaussian(means3D=pcd, colors_precomp=rgbs, 
                    rotations=rot, opacities=sigmas, scales=scale, cov3D_precomp=None)
                # print(raw_image.shape)
                # raw_image = self.resize_with_padding_tensor(raw_image, (1024, 1024))

                # image = self.nerual_refiner(raw_image)
                images_all.append(raw_image)
                if return_viz:
                    viz_mask = self.renderer.render_gaussian(means3D=pcd, colors_precomp=pcd.clone(), 
                        rotations=rot, opacities=sigmas*0+1, scales=scale, cov3D_precomp=None)
                    viz_masks.append(viz_mask)
                # # [Fix 2]
                # if point_mask is not None:
                # # 
                # # GRenderer render_gaussian bg_color
                # # bg_color
                # # mask GRenderer override_bg=torch.zeros(3)
                    
                #     face_mask_2d = self.renderer.render_gaussian(
                #         means3D=pcd, 
                # colors_precomp=point_mask.repeat(1, 3), # 1 -> 3 RGB ()
                #         rotations=rot, 
                # opacities=sigmas, # Sigmas
                #         scales=scale, 
                #         cov3D_precomp=None 
                #     )
                #     rendered_face_masks.append(face_mask_2d)
                # if point_hand_mask is not None:
                # # 
                # # GRenderer render_gaussian bg_color
                # # bg_color
                # # mask GRenderer override_bg=torch.zeros(3)
                    
                #     hand_mask_2d = self.renderer.render_gaussian(
                #         means3D=pcd, 
                # colors_precomp=point_hand_mask.repeat(1, 3), # 1 -> 3 RGB ()
                #         rotations=rot, 
                # opacities=sigmas, # Sigmas
                #         scales=scale, 
                #         cov3D_precomp=None 
                #     )
                #     rendered_hand_masks.append(hand_mask_2d)
        images_stacked = torch.stack(images_all, dim=0) 
        
        # # /
        # #: [num_imgs, C, H, W]
        # refiner_output = self.nerual_refiner(images_stacked)
        # # images_refined = images_stacked
        # images_refined = 0.5 * images_stacked + 0.5 * refiner_output

        # : [B(1), num_imgs, H, W, C]
        images_all = images_stacked.unsqueeze(0).permute(0, 1, 3, 4, 2)
        # images_all = torch.stack(images_all, dim=0).unsqueeze(0).permute(0, 1, 3, 4, 2)
        # [Fix 3] mask None
        if len(rendered_face_masks) > 0:
            rendered_face_masks = torch.stack(rendered_face_masks, dim=0) # (num_imgs, H, W, 3)
        else:
            rendered_face_masks = None

        if len(rendered_hand_masks) > 0:
            rendered_hand_masks = torch.stack(rendered_hand_masks, dim=0) # (num_imgs, H, W, 3)
        else:
            rendered_hand_masks = None

        if return_viz:
            viz_masks = torch.stack(viz_masks, dim=0).unsqueeze(0).permute(0, 1, 3, 4, 2).reshape(1, -1, 3)
            dist_sq, idx, neighbors = ops.knn_points(pcd.unsqueeze(0), viz_masks[:, ::10], K=1, return_nn=True)
            viz_masks = (dist_sq < 0.0001)[0]
         # ===== END the original code for batch size = 1 =====
        if use_scale:
            return images_all, norm_all, viz_masks, scale, rendered_face_masks, rendered_hand_masks
        else:
            return images_all, norm_all, viz_masks, None, rendered_face_masks, rendered_hand_masks

    def visualize(self, code, scene_name, viz_dir, code_range=[-1, 1]):
        num_scenes, num_chn, h, w = code.size()
        code_viz = code.reshape(num_scenes, 4, 8, h, w).to(torch.float32).cpu().numpy()
        if not self.flip_z:
            code_viz = code_viz[..., ::-1, :]
        code_viz = code_viz.transpose(0, 1, 3, 2, 4).reshape(num_scenes, 4 * h, 8 * w)
        for code_single, code_viz_single, scene_name_single in zip(code, code_viz, scene_name):
            plt.imsave(os.path.join(viz_dir, 'a_scene_' + scene_name_single + '.png'), code_viz_single,
                       vmin=code_range[0], vmax=code_range[1])

    def forward(self, code, smpl_params, cameras, num_imgs,
                return_loss=False, return_norm=False, init=False, mask=None, zeros_hands_off=False, dino_features_512=None):
        """
        Args:

          
            density_bitfield: Shape (num_scenes, griz_size**3 // 8)
            YY:
            grid_size, dt_gamma, perturb, T_thresh are deleted
            code: Shape (num_scenes, *code_size)
            cameras: Shape (num_scenes, num_imgs, 19(3+16))
            smpl_params: Shape (num_scenes, 189)

        """
        # import ipdb; ipdb.set_trace()
        if isinstance(code, list):
            num_scenes = len(code[0])
        else:
            num_scenes = len(code)
        assert num_scenes > 0
        self.iter+=1

        image = []
        scales = []
        norm = [] if return_norm else None
        viz_masks = [] if not self.training else None

        xyzs, sigmas, rgbs, offsets, radius, tfs, rot = self.extract_pcd(code, smpl_params, init=init, zeros_hands_off=zeros_hands_off, dino_features_512=dino_features_512)

        if zeros_hands_off:
            main_print('zeros_hands_off is on!')
            main_print('zeros_hands_off is on!')
            offsets[self.hands_mask[...,None].repeat(num_scenes, 1, 3)] = 0
            rgbs[self.hands_mask[...,None].repeat(num_scenes, 1, 3)] = 0

        # R_delta = batch_rodrigues(rot.reshape(-1, 3))
        # R = torch.bmm(self.init_rot.repeat(num_scenes, 1, 1), R_delta)
        # R_def = torch.bmm(tfs.flatten(0, 1)[:, :3, :3], R)
        # normals = (R_def[:, :, -1]).reshape(num_scenes, -1, 3)
        # R_def_batch = R_def.reshape(num_scenes, -1, 3, 3)
        # [Modified]
        # 1.
        R_delta = quaternion_to_matrix(rot.reshape(-1, 4))
        R = torch.bmm(self.init_rot.repeat(num_scenes, 1, 1), R_delta)
        R_def = torch.bmm(tfs.flatten(0, 1)[:, :3, :3], R)
        # 4.
        quat_def = matrix_to_quaternion(R_def) # [B*N, 4]
        quat_def_batch = quat_def.reshape(num_scenes, -1, 4)
        # R_def_batch ()
        R_def_batch = R_def.reshape(num_scenes, -1, 3, 3)
        normals = (R_def[:, :, -1]).reshape(num_scenes, -1, 3)
        xyzs, sigmas, rgbs, radius, normals, quat_def_batch = self._append_clothing_shell_points(
            xyzs, sigmas, rgbs, radius, normals, quat_def_batch
        )

        return_to_bfloat16 = True if xyzs.dtype==torch.bfloat16 else False ####### ============ translate the output to BF16 =================
        # return_to_bfloat16 = False # I don't want to trans it back to bf16
        if return_to_bfloat16:
              main_print("changes the return_to_bfloat16")
              cameras, R_def_batch, quat_def_batch, xyzs, rgbs, sigmas, normals, radius = [
                  ensure_dtype(item, torch.float32)
                  for item in (cameras, R_def_batch, quat_def_batch, xyzs, rgbs, sigmas, normals, radius)
              ]
        # with torch.amp.autocast(enabled=False, device_type='cuda'):

        # Implementation note.
        # mask 1 0
        # self.face_mask
        num_base_points = self.face_mask.shape[1]
        point_face_mask = torch.ones((num_scenes, xyzs.shape[1], 1), device=xyzs.device)
        face_mask = self.face_mask.to(xyzs.device).expand(num_scenes, -1)
        point_face_mask_base = point_face_mask[:, :num_base_points]
        point_face_mask_base[face_mask] = 0.0

        rendered_face_masks_batch = [] # <--- Scene Mask
        
        point_hand_mask = torch.ones((num_scenes, xyzs.shape[1], 1), device=xyzs.device)
        hands_mask = self.hands_mask.to(xyzs.device).expand(num_scenes, -1)
        point_hand_mask_base = point_hand_mask[:, :num_base_points]
        point_hand_mask_base[hands_mask] = 0.0

        rendered_hand_masks_batch = [] # <--- Scene Mask

        if 1:
            for camera_single, R_def_single, quat_single, pcd_single, rgbs_single, sigmas_single, normal_single, radius_single, point_mask_single, hand_mask_single in zip(cameras, R_def_batch, quat_def_batch, xyzs, rgbs, sigmas, normals, radius, point_face_mask, point_hand_mask):
                # renderer mask
                # 'colors' 'point_mask_single'
                # opacities 1 (sigmas)
                # face_mask_2d = self.renderer.render_gaussian(
                #     means3D=pcd_single, 
                # colors_precomp=point_mask_single.repeat(1, 3), # 3 RGB
                #     rotations=None, 
                # opacities=sigmas_single, #
                #     scales=None, 
                # cov3D_precomp=cov3D # cov3D (use_scale=True)
                # )
                

                image_single, norm_single,  viz_mask, scale, face_masks_single, hand_masks_single = self.gaussian_render(pcd_single, sigmas_single, rgbs_single, normal_single, quat_single, 1, num_imgs, camera_single, use_scale=True,\
                                                                        radius=radius_single, return_norm=return_norm, return_viz=not self.training, point_mask=point_mask_single, point_hand_mask=hand_mask_single)
                # rendered_face_masks.append(face_mask_2d)
                image.append(image_single)
                scales.append(scale.unsqueeze(0))
                # [Fix 5] Mask
                if face_masks_single is not None:
                    rendered_face_masks_batch.append(face_masks_single)
                if hand_masks_single is not None:
                    rendered_hand_masks_batch.append(hand_masks_single)

                if return_norm:
                    norm.append(norm_single)
                if not self.training:
                    viz_masks.append(viz_mask)
        image = torch.cat(image, dim=0)
        scales = torch.cat(scales, dim=0)

        # [Fix 6] Mask
        if len(rendered_face_masks_batch) > 0:
            rendered_face_masks = torch.stack(rendered_face_masks_batch, dim=0) 
            # permute (B, num_imgs, H, W, 3) rendered_image
            rendered_face_masks = rendered_face_masks.permute(0, 1, 3, 4, 2)
            rendered_face_masks = rendered_face_masks[..., 0:1] 
            
            # 2 Mask
            # rendered_face_masks (0) (1)
            # (1) (0) Loss
            rendered_face_masks = 1.0 - rendered_face_masks
            
        else:
            rendered_face_masks = None

        if len(rendered_hand_masks_batch) > 0:
            rendered_hand_masks = torch.stack(rendered_hand_masks_batch, dim=0) 
            # permute (B, num_imgs, H, W, 3) rendered_image
            rendered_hand_masks = rendered_hand_masks.permute(0, 1, 3, 4, 2)
            rendered_hand_masks = rendered_hand_masks[..., 0:1] 
            
            # 2 Mask
            # rendered_face_masks (0) (1)
            # (1) (0) Loss
            rendered_hand_masks = 1.0 - rendered_hand_masks
            
        else:
            rendered_hand_masks = None

        norm = torch.cat(norm, dim=0) if return_norm else None
        viz_masks = torch.cat(viz_masks, dim=0) if  (not self.training) and viz_masks else None

      
        # main_print("not trans the rendered results to float16")
        if False:
            image = image.to(torch.bfloat16)
            scales = scales.to(torch.bfloat16)
            if return_norm:
                norm = norm.to(torch.bfloat16)
            if viz_masks is not None:
                viz_masks = viz_masks.to(torch.bfloat16)
            offsets = offsets.to(torch.bfloat16)

        # Offset
        if self.training:
            offset_dist = offsets ** 2  # (B, N, 3)
            
            # Implementation note.
            prw = self.point_region_weights.expand(num_scenes, -1, -1)  # (B, N, 14)
            
            # offset
            from lib.models.uv_region_manager import UVRegion
            
            total_offset_loss = torch.tensor(0.0, device=offsets.device)
            offset_magnitude = offsets.norm(dim=-1)  # (B, N)
            
            region_offset_constraints = {
                UVRegion.HEAD:            {'max_offset': 0.10, 'lambda': 2.0},
                UVRegion.TORSO:           {'max_offset': 0.20, 'lambda': 0.15},
                UVRegion.LEFT_UPPER_ARM:  {'max_offset': 0.12, 'lambda': 0.3},
                UVRegion.RIGHT_UPPER_ARM: {'max_offset': 0.12, 'lambda': 0.3},
                UVRegion.LEFT_LOWER_ARM:  {'max_offset': 0.08, 'lambda': 0.5},
                UVRegion.RIGHT_LOWER_ARM: {'max_offset': 0.08, 'lambda': 0.5},
                UVRegion.LEFT_HAND:       {'max_offset': 0.03, 'lambda': 2.0},
                UVRegion.RIGHT_HAND:      {'max_offset': 0.03, 'lambda': 2.0},
                UVRegion.LEFT_UPPER_LEG:  {'max_offset': 0.15, 'lambda': 0.2},
                UVRegion.RIGHT_UPPER_LEG: {'max_offset': 0.15, 'lambda': 0.2},
                UVRegion.LEFT_LOWER_LEG:  {'max_offset': 0.10, 'lambda': 0.3},
                UVRegion.RIGHT_LOWER_LEG: {'max_offset': 0.10, 'lambda': 0.3},
                UVRegion.LEFT_FOOT:       {'max_offset': 0.05, 'lambda': 1.0},
                UVRegion.RIGHT_FOOT:      {'max_offset': 0.05, 'lambda': 1.0},
            }
            
            lambda_sum = 0.0
            for r in range(NUM_REGIONS):
                constraint = region_offset_constraints.get(r, {'max_offset': 0.1, 'lambda': 1.0})
                max_off = constraint['max_offset']
                lam_r = constraint['lambda']
                
                w_r = prw[:, :, r]  # (B, N)
                w_sum = w_r.sum().clamp(min=1e-8)
                
                # L2
                base_loss = (offset_dist.sum(dim=-1) * w_r).sum() / w_sum
                
                # Implementation note.
                excess = F.relu(offset_magnitude - max_off)
                excess_loss = (excess ** 2 * w_r).sum() / w_sum
                
                total_offset_loss += lam_r * (base_loss + 2.0 * excess_loss)
                lambda_sum += lam_r
            
            weighted_offset = total_offset_loss / max(lambda_sum, 1e-8)
            
            # Scale Sigma
            hands_mask_radius = self._repeat_mask_to_length(self.hands_mask, radius.shape[1], radius.device, num_scenes)
            radius_dist = radius[hands_mask_radius]
            sigmas_dist = sigmas[hands_mask_radius]
            weighted_scale = torch.mean(F.relu(radius_dist - 0.5)) + torch.mean(F.relu(0.001 - radius_dist))
            weighted_sigma = (1.0 - sigmas_dist).mean()
        else:
            offset_dist = offsets ** 2
            weights = torch.ones(num_scenes, offset_dist.shape[1], 1, device=offsets.device, dtype=offsets.dtype)
            hands_mask_expanded = self.hands_mask.repeat(num_scenes, 1)
            face_mask_expanded = self.face_mask.repeat(num_scenes, 1)
            weights[hands_mask_expanded] = 2.0
            weights[face_mask_expanded] = 1.0
            weighted_offset = torch.mean(offset_dist * weights)
            hands_mask_radius = self._repeat_mask_to_length(self.hands_mask, radius.shape[1], radius.device, num_scenes)
            radius_dist = radius[hands_mask_radius]
            sigmas_dist = sigmas[hands_mask_radius]
            weighted_scale = torch.mean(F.relu(-radius_dist))
            weighted_sigma = (1.0 - sigmas_dist).mean()
        

        results = dict(
            viz_masks=viz_masks,
            scales=scales,
            norm=norm,
            image=image,
            offset=weighted_offset,
            scale=weighted_scale,
            sigma=weighted_sigma,
            face_masks=rendered_face_masks, # <
            hand_masks=rendered_hand_masks
            )

        # if self.training: # offsets
        # results['raw_offsets'] = offsets # <
        if return_loss:
            results.update(decoder_reg_loss=self.loss())

        return results
    
    def forward_render(self, code, cameras, num_imgs,
                return_loss=False, return_norm=False, init=False, mask=None, zeros_hands_off=False):
        """
        Args:

        
            density_bitfield: Shape (num_scenes, griz_size**3 // 8)
            YY:
            grid_size, dt_gamma, perturb, T_thresh are deleted
            code: Shape (num_scenes, *code_size)
            cameras: Shape (num_scenes, num_imgs, 19(3+16))
            smpl_params: Shape (num_scenes, 189)

        """
        image = []
        scales = []
        norm = [] if return_norm else None
        viz_masks = [] if not self.training else None

        xyzs, sigmas, rgbs, offsets, radius, tfs, rot =  code
        num_scenes = xyzs.shape[0]
        if zeros_hands_off:
            main_print('zeros_hands_off is on!')
            main_print('zeros_hands_off is on!')
            offsets[self.hands_mask[...,None].repeat(num_scenes, 1, 3)] = 0
            rgbs[self.hands_mask[...,None].repeat(num_scenes, 1, 3)] = 0
            rgbs[self.hands_mask[...,None].repeat(num_scenes, 1, 3)] = 0
        # R_delta = batch_rodrigues(rot.reshape(-1, 3))
        # R = torch.bmm(self.init_rot.repeat(num_scenes, 1, 1), R_delta)
        # R_def = torch.bmm(tfs.flatten(0, 1)[:, :3, :3], R)
        # normals = (R_def[:, :, -1]).reshape(num_scenes, -1, 3)
        # R_def_batch = R_def.reshape(num_scenes, -1, 3, 3)
        # import ipdb; ipdb.set_trace()
        # [Modified] Rotation Composition
        R_delta = quaternion_to_matrix(rot.reshape(-1, 4))
        R = torch.bmm(self.init_rot.repeat(num_scenes, 1, 1), R_delta)
        R_def = torch.bmm(tfs.flatten(0, 1)[:, :3, :3], R)
        
        quat_def = matrix_to_quaternion(R_def)
        quat_def_batch = quat_def.reshape(num_scenes, -1, 4)
        R_def_batch = R_def.reshape(num_scenes, -1, 3, 3)
        normals = (R_def[:, :, -1]).reshape(num_scenes, -1, 3)

    
        return_to_bfloat16 = True if xyzs.dtype==torch.bfloat16 else False ####### ============ translate the output to BF16 =================
        # return_to_bfloat16 = False # I don't want to trans it back to bf16
        if return_to_bfloat16:
            main_print("changes the return_to_bfloat16")
            cameras, R_def_batch, xyzs, rgbs, sigmas, normals, radius = [ensure_dtype(item, torch.float32) for item in (cameras, R_def_batch, xyzs, rgbs, sigmas, normals, radius)]

        if 1:
            for camera_single, R_def_single, quat_single, pcd_single, rgbs_single, sigmas_single, normal_single, radius_single in zip(cameras, R_def_batch, quat_def_batch, xyzs, rgbs, sigmas, normals, radius):
                image_single, norm_single,  viz_mask, scale = self.gaussian_render(pcd_single, sigmas_single, rgbs_single, normal_single, quat_single, 1, num_imgs, camera_single, use_scale=True,\
                                                                        radius=radius_single, return_norm=return_norm, return_viz=not self.training)
                image.append(image_single)
                scales.append(scale.unsqueeze(0))
                if return_norm:
                    norm.append(norm_single)
                if not self.training:
                    viz_masks.append(viz_mask)
        image = torch.cat(image, dim=0)
        scales = torch.cat(scales, dim=0)

        norm = torch.cat(norm, dim=0) if return_norm else None
        viz_masks = torch.cat(viz_masks, dim=0) if  (not self.training) and viz_masks else None


        main_print("not trans the rendered results to float16")
        if False:
            image = image.to(torch.bfloat16)
            scales = scales.to(torch.bfloat16)
            if return_norm:
                norm = norm.to(torch.bfloat16)
            if viz_masks is not None:
                viz_masks = viz_masks.to(torch.bfloat16)
            offsets = offsets.to(torch.bfloat16)

        if self.training:
            offset_dist = offsets ** 2
            weighted_offset = torch.mean(offset_dist) + torch.mean(offset_dist[self.hands_mask.repeat(num_scenes, 1)]) #+ torch.mean(offset_dist[self.face_mask.repeat(num_scenes, 1)])
        else:
            weighted_offset = offsets
        

        results = dict(
            viz_masks=viz_masks,
            scales=scales,
            norm=norm,
            image=image,
            offset=weighted_offset)
        if return_loss:
            results.update(decoder_reg_loss=self.loss())

        return results
    
    
    def forward_testing_time(self, code, smpl_params, cameras, num_imgs,
                return_loss=False, return_norm=False, init=False, mask=None, zeros_hands_off=False):
        """
        Args:

          
            density_bitfield: Shape (num_scenes, griz_size**3 // 8)
            YY:
            grid_size, dt_gamma, perturb, T_thresh are deleted
            code: Shape (num_scenes, *code_size)
            cameras: Shape (num_scenes, num_imgs, 19(3+16))
            smpl_params: Shape (num_scenes, 189)

        """
        if isinstance(code, list):
            num_scenes = len(code[0])
        else:
            num_scenes = len(code)
        assert num_scenes > 0
        self.iter+=1

        image = []
        scales = []
        norm = [] if return_norm else None
        viz_masks = [] if not self.training else None
        start_time = time.time()
        xyzs, sigmas, rgbs, offsets, radius, tfs, rot = self.extract_pcd(code, smpl_params, init=init, zeros_hands_off=zeros_hands_off)
        end_time_to_3D = time.time()
        time_code_to_3d = end_time_to_3D- start_time 

        R_delta = batch_rodrigues(rot.reshape(-1, 3))
        R = torch.bmm(self.init_rot.repeat(num_scenes, 1, 1), R_delta)
        R_def = torch.bmm(tfs.flatten(0, 1)[:, :3, :3], R)
        normals = (R_def[:, :, -1]).reshape(num_scenes, -1, 3)
        R_def_batch = R_def.reshape(num_scenes, -1, 3, 3)
        if 1:
            for camera_single, R_def_single, pcd_single, rgbs_single, sigmas_single, normal_single, radius_single in zip(cameras, R_def_batch, xyzs, rgbs, sigmas, normals, radius):
                image_single, norm_single,  viz_mask, scale = self.gaussian_render(pcd_single, sigmas_single, rgbs_single, normal_single, R_def_single, 1, num_imgs, camera_single, use_scale=True,\
                                                                        radius=radius_single, return_norm=False, return_viz=not self.training)
                image.append(image_single)
                scales.append(scale.unsqueeze(0))
                if return_norm:
                    norm.append(norm_single)
                if not self.training:
                    viz_masks.append(viz_mask)
        image = torch.cat(image, dim=0)
        scales = torch.cat(scales, dim=0)

        norm = torch.cat(norm, dim=0) if return_norm else None
        viz_masks = torch.cat(viz_masks, dim=0) if  (not self.training) and viz_masks else None

        time_3D_to_img = time.time() - end_time_to_3D


        if False:
            image = image.to(torch.bfloat16)
            scales = scales.to(torch.bfloat16)
            if return_norm:
                norm = norm.to(torch.bfloat16)
            if viz_masks is not None:
                viz_masks = viz_masks.to(torch.bfloat16)
            offsets = offsets.to(torch.bfloat16)

        results = dict(
            image=image)

        return results, time_code_to_3d, time_3D_to_img
