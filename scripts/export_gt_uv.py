"""
This script is used to generate ground truth "uvcodes"
for a subsequent diffusion model. It loads a pretrained DiGS teacher model,
iterates through a dataset, and saves the output features for each sample.
"""

import os
import argparse
import sys
from tqdm import tqdm
import math
from einops import rearrange
import torch.nn as nn

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

# Add current working directory to path to ensure custom modules are found
sys.path.insert(0, os.getcwd())

# Import the correct, updated model class
from teacher_model import DiGSTeacherModel
from lib.utils.train_util import instantiate_from_config, main_print

def get_parser():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate GT UV latent features for student diffusion training")
    parser.add_argument(
        "-c", "--config", type=str, required=True,
        help="Path to the teacher configuration file (e.g., configs/teacher.yaml)"
    )
    parser.add_argument(
        "-r", "--resume", type=str, required=True,
        help="Path to the pretrained model checkpoint"
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True, default="./gt_uvs",
        help="Directory to save the generated ground truth files"
    )
    parser.add_argument(
        "--split", type=str, default="train", choices=["train", "validation"],
        help="Which dataset split to process"
    )
    parser.add_argument(
        "--gpus", type=str, default="0",
        help="GPU ids to use (e.g., '0' or '0,1')"
    )
    parser.add_argument(
        "--target_feature", type=str, default="features_from_neck", 
        choices=[
            "code_for_decoder",
            "code_for_decoder_refine",
            "decoder_refiner_input",
            "features_from_enhance",
            "projected_uv",
            "visibility_mask",
            "features_from_neck",
            "final_code",
        ],
        help=(
            "Which feature map to extract and save. Use features_from_neck for normal "
            "student teacher_gt training. code_for_decoder/final_code are 1024 decoder "
            "maps and should not be used as gt_uv_feature for diffusion."
        )
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Regenerate existing GT UV files. Use this after changing teacher code/config/cache order."
    )
    return parser

def vae_output_to_latent(vae_raw_output):
    """Use deterministic VAE latents for GT export whenever the distribution exposes them."""
    if hasattr(vae_raw_output, "latent_dist"):
        latent_dist = vae_raw_output.latent_dist
        if hasattr(latent_dist, "mode"):
            return latent_dist.mode()
        if hasattr(latent_dist, "mean"):
            return latent_dist.mean
        return latent_dist.sample()
    if isinstance(vae_raw_output, tuple):
        return vae_raw_output[0]
    return vae_raw_output

def compute_rays(c2w, fxfycxcy, h, w, device="cuda"):
    b, v = c2w.size()[:2]
    c2w = c2w.reshape(b * v, 4, 4)
    fxfycxcy_flat = fxfycxcy.reshape(b * v, 4)

    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    y, x = y.float(), x.float()
    
    x_cam = (x - fxfycxcy_flat[:, 2:3, None, None]) / fxfycxcy_flat[:, 0:1, None, None]
    y_cam = (y - fxfycxcy_flat[:, 3:4, None, None]) / fxfycxcy_flat[:, 1:2, None, None]
    z_cam = torch.ones_like(x_cam)

    ray_d_cam = torch.stack([x_cam, y_cam, z_cam], dim=1)
    ray_d_flat = ray_d_cam.flatten(2).transpose(1, 2)
    
    ray_d_world = torch.bmm(ray_d_flat, c2w[:, :3, :3].transpose(1, 2))
    ray_d_world = F.normalize(ray_d_world, p=2, dim=2)
    
    ray_o_world = c2w[:, :3, 3][:, None, :].expand_as(ray_d_world)

    ray_o = rearrange(ray_o_world, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w)
    ray_d = rearrange(ray_d_world, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w)

    return ray_o, ray_d

def get_plucker_coordinates(ray_o, ray_d):
    'Documentation.'
    o_cross_d = torch.cross(ray_o, ray_d, dim=2)
    return torch.cat([o_cross_d, ray_d], dim=2)

def summarize_tensor_once(name, tensor):
    if not hasattr(summarize_tensor_once, "_printed"):
        summarize_tensor_once._printed = set()
    if name in summarize_tensor_once._printed:
        return
    summarize_tensor_once._printed.add(name)
    finite = torch.isfinite(tensor)
    if finite.any():
        values = tensor[finite].float()
        main_print(
            f"[GTUV] {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
            f"finite={finite.sum().item()}/{tensor.numel()} "
            f"min={values.min().item():.5g} max={values.max().item():.5g} "
            f"mean={values.mean().item():.5g} std={values.std(unbiased=False).item():.5g}"
        )
    else:
        main_print(f"[GTUV] {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} finite=0/{tensor.numel()}")

@torch.no_grad()
def extract_features(model, batch, target_feature="features_from_neck"):
    # ==========================================
    # 1
    # ==========================================
    all_cond_imgs = batch['cond_imgs']
    cond_intrinsics_input = batch.get('cond_intrinsics_input', batch['cond_intrinsics'])
    cond_poses_w2c = batch.get('cond_poses_w2c', batch['cond_poses'])

    B, N_total_views, H_in, W_in, C_in = all_cond_imgs.shape

    all_input_cameras = torch.cat([cond_intrinsics_input, cond_poses_w2c.reshape(B, N_total_views, -1)], dim=-1)

    preferred_indices = [1, 3, 5, 7, 0, 2, 4, 6, 8]
    indices = [i for i in preferred_indices if i < N_total_views]
    if len(indices) < 2:
        raise ValueError(f"Validation requires at least 2 views, got {N_total_views}")
    target_indices = indices[:min(4, len(indices) - 1)]
    input_indices = indices[len(target_indices):]
    if not input_indices:
        input_indices = [indices[0]]

    input_images = torch.stack([all_cond_imgs[b, input_indices] for b in range(B)])
    cameras_input = torch.stack([all_input_cameras[b, input_indices] for b in range(B)])

    B, N_in, _, _, _ = input_images.shape
    
    # Implementation note.
    smpl_params = batch['cond_smpl_param']
    smlp_outputs = model.idol_decoder.deformer.forword_body_model(smpl_params)
    deformed_vertices = smlp_outputs.vertices

    # ==========================================
    # 2 VAE Encoding
    # ==========================================
    flat_input_images = input_images.permute(0, 1, 4, 2, 3).reshape(B * N_in, C_in, H_in, W_in)

    vae_raw_output = model.vae_encoder(flat_input_images)
    vae_encoded_maps_raw = vae_output_to_latent(vae_raw_output)

    vae_encoded_maps = model.vae_adaptor(vae_encoded_maps_raw)
    _, C_vae, H_vae, W_vae = vae_encoded_maps.shape

    # ==========================================
    # 3 Plucker
    # ==========================================
    fxfycxcy = cameras_input[..., :4].clone()
    poses_flat = cameras_input[..., 4:]
    w2c_input = poses_flat.view(B, N_in, 4, 4)
    c2w_input = torch.inverse(w2c_input)
    
    scale_x, scale_y = W_vae / W_in, H_vae / H_in
    fxfycxcy[..., 0] *= scale_x
    fxfycxcy[..., 1] *= scale_y
    fxfycxcy[..., 2] *= scale_x
    fxfycxcy[..., 3] *= scale_y

    ray_o, ray_d = compute_rays(c2w_input, fxfycxcy, H_vae, W_vae, device=model.device)
    plucker_coords = get_plucker_coordinates(ray_o, ray_d)
    plucker_flat = plucker_coords.view(B * N_in, 6, H_vae, W_vae)
    
    # ==========================================
    # 4 Neck DINO
    # ==========================================
    combined_features = torch.cat([vae_encoded_maps, plucker_flat], dim=1)
    context_sequence = combined_features.view(B, N_in, C_vae + 6, H_vae, W_vae).flatten(3).permute(0, 1, 3, 2).reshape(B, N_in * H_vae * W_vae, C_vae + 6)
    
    neck_output_seq = model.neck(context_sequence)

    if target_feature == "features_from_neck":
        features_from_neck_noenhance_map = neck_output_seq.transpose(1, 2).reshape(
        B, model.hparams.neck_config.params.final_output_dim, model.h_neck, model.w_neck
        )
        return features_from_neck_noenhance_map

    origin_image = batch['cond_origin_imgs'][:, 0].to(model.device).permute(0, 3, 1, 2)
    dino_features = model.dino_encoder(origin_image)
    img_dino = torch.stack(dino_features['f_list']).permute(1, 0, 2, 3)

    features_enhanced = model.enhance(neck_output_seq, img_dino)
    if hasattr(model, "_blend_enhance_features"):
        features_evolved, _, _ = model._blend_enhance_features(
            neck_output_seq, features_enhanced, is_train=False
        )
    else:
        features_evolved = features_enhanced
    
    if target_feature == "features_from_enhance":
        return features_evolved
        
    # ==========================================
    # 5
    # ==========================================
    code_for_decoder = model.idol_decoder.upsample_conv(features_evolved.float())
    
    if target_feature == "code_for_decoder":
         return code_for_decoder

    # ======== Projector Logic (synced with teacher_model.forward) ========
    input_images_bchw = input_images.permute(0, 1, 4, 2, 3).contiguous()
    input_w2c = cameras_input[..., 4:].reshape(B, N_in, 4, 4)
    input_intrinsics = cameras_input[..., :4]
    projected_uv_numer = None
    visibility_sum = None

    for view_idx in range(N_in):
        view_projected_uv, view_visibility = model.projector(
            input_images_bchw[:, view_idx].float(),
            deformed_vertices.float(),
            input_w2c[:, view_idx].float(),
            input_intrinsics[:, view_idx].float(),
        )
        if view_visibility.dim() == 3:
            view_visibility = view_visibility[:, None]
        elif view_visibility.dim() == 4 and view_visibility.shape[-1] == 1:
            view_visibility = view_visibility.permute(0, 3, 1, 2)
        view_visibility = view_visibility.to(dtype=view_projected_uv.dtype, device=view_projected_uv.device)

        weighted_uv = view_projected_uv * view_visibility
        projected_uv_numer = weighted_uv if projected_uv_numer is None else projected_uv_numer + weighted_uv
        visibility_sum = view_visibility if visibility_sum is None else visibility_sum + view_visibility

    projected_uv = projected_uv_numer / visibility_sum.clamp_min(1e-6)
    visibility_mask = visibility_sum.clamp(0.0, 1.0)

    if target_feature == "projected_uv":
         return projected_uv
    if target_feature == "visibility_mask":
         return visibility_mask

    decoder_input_rgb = code_for_decoder
    if hasattr(model, "_build_decoder_refiner_input"):
        decoder_input_rgb = model._build_decoder_refiner_input(
            code_for_decoder, projected_uv, visibility_mask
        )
    if target_feature in ("code_for_decoder_refine", "decoder_refiner_input"):
         return decoder_input_rgb
    
    refiner_output = model.idol_decoder.nerual_refiner(decoder_input_rgb)
    if hasattr(model, "_blend_refiner_code"):
        final_code_raw, _, _ = model._blend_refiner_code(
            decoder_input_rgb, refiner_output, is_train=False
        )
    else:
        final_code_raw = refiner_output
    final_code = model.code_activation(final_code_raw)
    
    if target_feature == "final_code":
        return final_code
    
    return final_code

def main():
    parser = get_parser()
    opt = parser.parse_args()

    main_print("--- Initializing for GT-UV Generation (DiGS Teacher Model) ---")
    config = OmegaConf.load(opt.config)
    os.makedirs(opt.output_dir, exist_ok=True)
    
    if opt.gpus:
        device = f"cuda:{opt.gpus.strip(',').split(',')[0]}"
    else:
        device = "cpu"
    main_print(f"Using device: {device}")

    main_print("Loading DiGS teacher model...")
    model = DiGSTeacherModel(**config.model.params)

    main_print(f"Loading pretrained weights from: {opt.resume}")
    checkpoint = torch.load(opt.resume, weights_only=False, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    
    model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()

    main_print(f"Loading '{opt.split}' dataset...")
    if 'shuffle' in config.dataset.params[opt.split]:
        config.dataset.params[opt.split].shuffle = False
    data_module = instantiate_from_config(config.dataset)
    data_module.setup(stage="fit")
    
    if opt.split == "train":
        dataloader = data_module.train_dataloader()
    elif opt.split == "validation":
        dataloader = data_module.val_dataloader()
    else:
        raise ValueError(f"Invalid split '{opt.split}'")

    main_print(f"Starting generation... Output will be saved to: {opt.output_dir}")
    main_print(f"Extracting target feature: {opt.target_feature}")
    item_idx = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Generating GT-UVs for {opt.split} split")):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            # Fix scene_id handling
            if 'scene_id' in batch:
                scene_ids = batch['scene_id']
            else:
                scene_ids = [batch_idx] * batch['cond_imgs'].shape[0]

            try:
                # Check if all files in this batch already exist
                all_exist = True
                real_scene_ids = []
                for i in range(batch['cond_imgs'].shape[0]):
                    real_scene_id = scene_ids[i]
                    if isinstance(real_scene_id, torch.Tensor):
                        real_scene_id = int(real_scene_id.item())
                    real_scene_ids.append(real_scene_id)
                    output_filename = os.path.join(opt.output_dir, f"{real_scene_id:04d}.pt")
                    if opt.overwrite or not os.path.exists(output_filename):
                        all_exist = False
                
                if all_exist:
                    continue

                gt_uv_features = extract_features(model, batch, opt.target_feature)
                summarize_tensor_once(opt.target_feature, gt_uv_features)
                if not torch.isfinite(gt_uv_features).all():
                    main_print(f"[GTUV] Non-finite feature found at batch {batch_idx}; skip this batch.")
                    continue
                
                for i in range(gt_uv_features.shape[0]):
                    feature_tensor = gt_uv_features[i].cpu()
                    real_scene_id = real_scene_ids[i]

                    output_filename = os.path.join(opt.output_dir, f"{real_scene_id:04d}.pt")
                    torch.save(feature_tensor, output_filename)

                    item_idx += 1
            except Exception as e:
                main_print(f"Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    main_print(f"\n--- Generation Complete ---")
    main_print(f"Successfully saved {item_idx} GT-UV files to {opt.output_dir}")

if __name__ == "__main__":
    main()
