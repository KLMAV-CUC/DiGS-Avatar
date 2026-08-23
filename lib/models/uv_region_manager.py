import os
from enum import IntEnum
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class UVRegion(IntEnum):
    """Semantic regions used for point-wise regularization in UV space."""

    HEAD = 0
    TORSO = 1
    LEFT_UPPER_ARM = 2
    RIGHT_UPPER_ARM = 3
    LEFT_LOWER_ARM = 4
    RIGHT_LOWER_ARM = 5
    LEFT_HAND = 6
    RIGHT_HAND = 7
    LEFT_UPPER_LEG = 8
    RIGHT_UPPER_LEG = 9
    LEFT_LOWER_LEG = 10
    RIGHT_LOWER_LEG = 11
    LEFT_FOOT = 12
    RIGHT_FOOT = 13


SMPLX_JOINT_TO_REGION: Dict[int, UVRegion] = {
    0: UVRegion.TORSO,
    1: UVRegion.LEFT_UPPER_LEG,
    2: UVRegion.RIGHT_UPPER_LEG,
    3: UVRegion.TORSO,
    4: UVRegion.LEFT_LOWER_LEG,
    5: UVRegion.RIGHT_LOWER_LEG,
    6: UVRegion.TORSO,
    7: UVRegion.LEFT_FOOT,
    8: UVRegion.RIGHT_FOOT,
    9: UVRegion.TORSO,
    10: UVRegion.LEFT_FOOT,
    11: UVRegion.RIGHT_FOOT,
    12: UVRegion.HEAD,
    13: UVRegion.LEFT_UPPER_ARM,
    14: UVRegion.RIGHT_UPPER_ARM,
    15: UVRegion.HEAD,
    16: UVRegion.LEFT_UPPER_ARM,
    17: UVRegion.RIGHT_UPPER_ARM,
    18: UVRegion.LEFT_LOWER_ARM,
    19: UVRegion.RIGHT_LOWER_ARM,
    20: UVRegion.LEFT_HAND,
    21: UVRegion.RIGHT_HAND,
    22: UVRegion.HEAD,
    23: UVRegion.HEAD,
    24: UVRegion.HEAD,
    **{i: UVRegion.LEFT_HAND for i in range(25, 40)},
    **{i: UVRegion.RIGHT_HAND for i in range(40, 55)},
}

NUM_REGIONS = 14


def build_region_masks_from_smplx(
    lbs_weights: torch.Tensor,
    faces_tensor: torch.Tensor,
    faces_uv_idx: torch.Tensor,
    texcoords: torch.Tensor,
    uv_size: int = 1024,
    num_regions: int = NUM_REGIONS,
    joint_to_region: Optional[Dict[int, UVRegion]] = None,
    blur_kernel: int = 5,
    dilate_iters: int = 3,
) -> torch.Tensor:
    """Rasterize SMPL-X joint regions into soft UV masks."""

    joint_to_region = joint_to_region or SMPLX_JOINT_TO_REGION
    device = lbs_weights.device
    n_verts, n_joints = lbs_weights.shape
    vertex_region_weights = torch.zeros(n_verts, num_regions, device=device)

    for joint_idx in range(n_joints):
        region = joint_to_region.get(joint_idx)
        if region is not None:
            vertex_region_weights[:, int(region)] += lbs_weights[:, joint_idx]

    vertex_region_weights = vertex_region_weights / vertex_region_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)

    faces_np = faces_tensor.detach().cpu().numpy().astype(np.int32)
    faces_uv_np = faces_uv_idx.detach().cpu().numpy().astype(np.int32)
    texcoords_np = texcoords.detach().cpu().numpy().astype(np.float32)
    vertex_region_np = vertex_region_weights.detach().cpu().numpy()

    texcoords_flipped = texcoords_np.copy()
    texcoords_flipped[:, 1] = 1.0 - texcoords_flipped[:, 1]
    uv_px = np.round(texcoords_flipped * (uv_size - 1)).astype(np.int32)

    region_accum = np.zeros((num_regions, uv_size, uv_size), dtype=np.float32)
    count_map = np.zeros((uv_size, uv_size), dtype=np.float32)

    for face_idx in range(faces_np.shape[0]):
        tri_uv = uv_px[faces_uv_np[face_idx]].reshape(1, 3, 2)
        face_region_weight = vertex_region_np[faces_np[face_idx]].mean(axis=0)
        face_mask = np.zeros((uv_size, uv_size), dtype=np.float32)
        cv2.fillPoly(face_mask, tri_uv, 1.0)
        for region_idx in range(num_regions):
            region_accum[region_idx] += face_mask * face_region_weight[region_idx]
        count_map += face_mask

    count_map = np.maximum(count_map, 1e-8)
    region_accum /= count_map[None]

    valid_mask = (count_map > 0.5).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(dilate_iters):
        dilated_valid = cv2.dilate(valid_mask, kernel, iterations=1)
        new_pixels = (dilated_valid > 0) & (valid_mask == 0)
        if not new_pixels.any():
            break
        for region_idx in range(num_regions):
            dilated_region = cv2.dilate(region_accum[region_idx] * valid_mask.astype(np.float32), kernel, iterations=1)
            dilated_count = np.maximum(cv2.dilate(valid_mask.astype(np.float32), kernel, iterations=1), 1e-8)
            region_accum[region_idx][new_pixels] = (dilated_region / dilated_count)[new_pixels]
        valid_mask = dilated_valid

    if blur_kernel > 0:
        blur_kernel = int(blur_kernel) | 1
        for region_idx in range(num_regions):
            region_accum[region_idx] = cv2.GaussianBlur(region_accum[region_idx], (blur_kernel, blur_kernel), 0)

    region_masks = torch.from_numpy(region_accum).to(device)
    return region_masks / region_masks.sum(dim=0, keepdim=True).clamp(min=1e-8)


class UVRegionManager(nn.Module):
    """Cache and serve SMPL-X semantic UV region masks."""

    REGION_NAMES = {
        UVRegion.HEAD: "head",
        UVRegion.TORSO: "torso",
        UVRegion.LEFT_UPPER_ARM: "left_upper_arm",
        UVRegion.RIGHT_UPPER_ARM: "right_upper_arm",
        UVRegion.LEFT_LOWER_ARM: "left_lower_arm",
        UVRegion.RIGHT_LOWER_ARM: "right_lower_arm",
        UVRegion.LEFT_HAND: "left_hand",
        UVRegion.RIGHT_HAND: "right_hand",
        UVRegion.LEFT_UPPER_LEG: "left_upper_leg",
        UVRegion.RIGHT_UPPER_LEG: "right_upper_leg",
        UVRegion.LEFT_LOWER_LEG: "left_lower_leg",
        UVRegion.RIGHT_LOWER_LEG: "right_lower_leg",
        UVRegion.LEFT_FOOT: "left_foot",
        UVRegion.RIGHT_FOOT: "right_foot",
    }

    def __init__(self, body_model, uv_size: int = 1024, blur_kernel: int = 5, dilate_iters: int = 5, cache_dir: str = "assets/idol_cache/cache"):
        super().__init__()
        cache_path = os.path.join(cache_dir, f"region_masks_smplx_{uv_size}.pt")
        if os.path.exists(cache_path):
            region_masks = torch.load(cache_path, map_location=body_model.lbs_weights.device)
        else:
            region_masks = build_region_masks_from_smplx(
                lbs_weights=body_model.lbs_weights.detach(),
                faces_tensor=body_model.faces_tensor.detach(),
                faces_uv_idx=body_model.faces_uv_idx.detach(),
                texcoords=body_model.texcoords.detach(),
                uv_size=uv_size,
                blur_kernel=blur_kernel,
                dilate_iters=dilate_iters,
            )
            os.makedirs(cache_dir, exist_ok=True)
            torch.save(region_masks, cache_path)

        self.uv_size = uv_size
        self.num_regions = int(region_masks.shape[0])
        self.register_buffer("region_masks", region_masks.unsqueeze(0))

    def get_region_masks(self, target_size: Optional[Tuple[int, int]] = None):
        masks = self.region_masks
        if target_size is not None and tuple(target_size) != (self.uv_size, self.uv_size):
            masks = F.interpolate(masks, size=target_size, mode="bilinear", align_corners=False)
            masks = masks / masks.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return masks

    def get_region_name(self, region_idx: int) -> str:
        return self.REGION_NAMES.get(UVRegion(region_idx), f"region_{region_idx}")

    def get_detail_region_mask(self, target_size: Optional[Tuple[int, int]] = None):
        masks = self.get_region_masks(target_size)
        return (masks[:, UVRegion.HEAD:UVRegion.HEAD + 1]
                + masks[:, UVRegion.LEFT_HAND:UVRegion.LEFT_HAND + 1]
                + masks[:, UVRegion.RIGHT_HAND:UVRegion.RIGHT_HAND + 1]).clamp(0, 1)
