"""Soft-inpaint UV diffusion model.

The model projects a single-view observation into UV space, builds a soft
confidence map, uses diffusion to complete invisible UV regions, and decodes
the completed latent with Enhance and the IDOL decoder for multi-view
rendering.
"""

import os
import sys
import math
import time
import random
import shutil
import warnings
import argparse
from typing import Dict, Any, Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import Callback, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.strategies import DDPStrategy
from einops import rearrange
import torchvision
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Sana
from diffusion.model.builder import build_model
from diffusion.scheduler.iddpm import Scheduler
from diffusion.model.utils import get_weight_dtype

# Custom project modules.
sys.path.insert(0, os.getcwd())
from lib.utils.train_util import main_print, instantiate_from_config
from lib.models.decoders.uvmaps_decoder import UVNDecoder_gender
from lib.models.projectors_single import GeometricProjector, DINO_Enocder
from diffusers import AutoencoderDC
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as TorchMetricsLPIPS
from torchmetrics.image.psnr import PeakSignalNoiseRatio
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure

warnings.filterwarnings("ignore", category=FutureWarning)


# ===================================================================
# Utility functions.
# ===================================================================

def get_parser(**parser_kwargs):
    'Student UV inpaint diffusion model documentation.'
    def str2bool(v):
        if isinstance(v, bool): return v
        if v.lower() in ("yes", "true", "t", "y", "1"): return True
        elif v.lower() in ("no", "false", "f", "n", "0"): return False
        else: raise argparse.ArgumentTypeError('Boolean value expected.')

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument("-r", "--resume", type=str, default=None, help="resume from checkpoint")
    parser.add_argument("-b", "--base", type=str, default="configs/student_inpaint.yaml", help="config file")
    parser.add_argument("-n", "--name", type=str, default="", help="experiment name suffix")
    parser.add_argument("--num_nodes", type=int, default=1)
    parser.add_argument("--gpus", type=str, default="0,")
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("-l", "--logdir", type=str, default="logs")
    parser.add_argument("--is_debug", action="store_true")
    return parser


def omegaconf_to_dict(config):
    """OmegaConf -> Python dict"""
    if isinstance(config, (dict, list)):
        return config
    elif hasattr(config, '_content'):
        return OmegaConf.to_container(config, resolve=True)
    return config


def timestep_embedding(timesteps, dim, max_period=10000):
    """Sinusoidal timestep embedding used by the UNet ablation backbone."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def valid_group_count(channels, max_groups=32):
    groups = min(int(max_groups), int(channels))
    while groups > 1 and int(channels) % groups != 0:
        groups -= 1
    return groups


class UVUNetResBlock(nn.Module):
    """Small residual block for the UNet SANA ablation."""

    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        groups_in = valid_group_count(in_ch)
        groups_out = valid_group_count(out_ch)
        self.norm1 = nn.GroupNorm(groups_in, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups_out, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UVConditionUNet(nn.Module):
    """
    Lightweight UNet replacement for the SANA backbone ablation.

    It keeps the same forward signature as SanaMS: forward(x, timestep, y, mask).
    The sequence condition is reshaped to its closest image-like factorization
    and injected as a spatial feature map, then the network predicts the same
    flow target as SANA.
    """

    def __init__(
        self,
        in_channels=32,
        out_channels=32,
        cond_channels=64,
        base_channels=128,
        channel_mult=(1, 2, 4),
        time_embed_dim=256,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.cond_channels = int(cond_channels)
        self.base_channels = int(base_channels)
        self.time_embed_dim = int(time_embed_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
            nn.SiLU(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Conv2d(self.cond_channels, self.base_channels, 1),
            nn.SiLU(),
            nn.Conv2d(self.base_channels, self.base_channels, 3, padding=1),
        )
        self.in_proj = nn.Conv2d(self.in_channels + self.base_channels, self.base_channels, 3, padding=1)

        c1 = self.base_channels * int(channel_mult[0])
        c2 = self.base_channels * int(channel_mult[1])
        c3 = self.base_channels * int(channel_mult[2])
        self.down1 = UVUNetResBlock(self.base_channels, c1, self.time_embed_dim)
        self.downsample1 = nn.Conv2d(c1, c1, 4, stride=2, padding=1)
        self.down2 = UVUNetResBlock(c1, c2, self.time_embed_dim)
        self.downsample2 = nn.Conv2d(c2, c2, 4, stride=2, padding=1)
        self.mid = UVUNetResBlock(c2, c3, self.time_embed_dim)
        self.up2 = UVUNetResBlock(c3 + c2, c2, self.time_embed_dim)
        self.up1 = UVUNetResBlock(c2 + c1, c1, self.time_embed_dim)
        self.out = nn.Sequential(
            nn.GroupNorm(valid_group_count(c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, self.out_channels, 3, padding=1),
        )

    @staticmethod
    def _factor_tokens(length):
        # Prefer the input-image latent aspect ratio used in this project: 896/640.
        target_ratio = 896.0 / 640.0
        best_h, best_w, best_err = length, 1, float("inf")
        for h in range(1, int(math.sqrt(length * target_ratio)) + 32):
            if h <= 0 or length % h != 0:
                continue
            w = length // h
            if h < w:
                h, w = w, h
            err = abs((h / max(w, 1)) - target_ratio)
            if err < best_err:
                best_h, best_w, best_err = h, w, err
        return best_h, best_w

    def _condition_to_map(self, y, size):
        if y is None:
            raise ValueError("UVConditionUNet requires y condition tokens.")
        if y.dim() == 4:
            y = y.squeeze(1)
        b, length, channels = y.shape
        if channels != self.cond_channels:
            raise ValueError(f"Expected condition dim {self.cond_channels}, got {channels}.")
        h, w = self._factor_tokens(length)
        cond = y.transpose(1, 2).reshape(b, channels, h, w)
        cond = self.cond_proj(cond.float())
        return F.interpolate(cond, size=size, mode="bilinear", align_corners=False)

    def forward(self, x, timestep, y=None, mask=None, data_info=None, **kwargs):
        del mask, data_info, kwargs
        cond = self._condition_to_map(y, x.shape[-2:])
        t_emb = timestep_embedding(timestep, self.time_embed_dim).to(dtype=x.dtype)
        t_emb = self.time_mlp(t_emb.float()).to(dtype=x.dtype)
        h0 = self.in_proj(torch.cat([x, cond.to(dtype=x.dtype)], dim=1))
        h1 = self.down1(h0, t_emb)
        h2 = self.down2(self.downsample1(h1), t_emb)
        hm = self.mid(self.downsample2(h2), t_emb)
        u2 = F.interpolate(hm, size=h2.shape[-2:], mode="nearest")
        u2 = self.up2(torch.cat([u2, h2], dim=1), t_emb)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="nearest")
        u1 = self.up1(torch.cat([u1, h1], dim=1), t_emb)
        return self.out(u1)


# ===================================================================
# Implementation note.
# ===================================================================

class DiGSStudentInpaintModel(pl.LightningModule):
    'Student UV inpaint diffusion model documentation.'

    def __init__(
        self,
        # Optimizer and scheduler configuration.
        dino_encoder_config,
        vae_encoder_config,
        projector_config,
        enhance_config,
        idol_decoder_config,
        diffusion_model_config,
        diffusion_scheduler_config,
        diffusion_backend: str = "sana",
        unet_config: dict = None,
        # Implementation note.
        getuv_pretrained_path=None,
        sana_pretrained_path=None,
        diffusion_pretrained_path=None,
        protect_teacher_modules_from_diffusion_ckpt: bool = True,
        diffusion_ckpt_load_prefixes: Tuple[str, ...] = ("diffusion_model.",),
        student_target_mode: str = "teacher_gt",
        # Implementation note.
        learning_rate: float = 1e-4,
        diffusion_loss_lambda: float = 1.0,
        image_loss_lambda: float = 0.5,
        lambda_mse: float = 1.0,
        lambda_lpips: float = 1.0,
        lambda_l1: float = 0.0,
        lambda_ssim: float = 0.0,
        lambda_offset: float = 0.5,
        lambda_highfreq: float = 0.0,
        lambda_latent_highfreq: float = 0.0,
        lambda_head_l1: float = 0.0,
        lambda_head_lpips: float = 0.0,
        lambda_head_highfreq: float = 0.0,
        head_crop_size: int = 224,
        head_mask_threshold: float = 0.1,
        use_projected_texture_in_decoder: bool = True,
        use_projected_rgb_in_decoder: bool = True,
        decoder_projected_texture_size: int = 1024,
        finetune_decoder_texture_fusion: bool = True,
        decoder_texture_fusion_lr: float = None,
        synthetic_pixel_loss_weight: float = 0.2,
        synthetic_perceptual_loss_weight: float = 0.5,
        synthetic_detail_loss_weight: float = 0.5,
        synthetic_regularization_weight: float = 0.5,
        freeze_diffusion_backbone: bool = False,
        full_finetune_diffusion: bool = True,
        train_diffusion_y_embedder: bool = True,
        condition_train_keywords: Tuple[str, ...] = ("y_embedder",),
        condition_lr: float = None,
        diffusion_lr: float = None,
        enhance_lr: float = None,
        use_enhance_residual_blend: bool = True,
        enhance_residual_scale: float = 0.25,
        enhance_bypass_prob: float = 0.10,
        use_refiner_residual_blend: bool = True,
        refiner_residual_scale: float = 0.25,
        refiner_bypass_prob: float = 0.05,
        # Implementation note.
        training_stage: str = "diffusion_only",
        phase_switch_step: int = 4000,
        image_loss_ramp_steps: int = 1000,
        min_diffusion_loss_weight_with_image: float = 0.25,
        # Implementation note.
        weighting_scheme: str = "logit_normal",
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        # Implementation note.
        confidence_blur_kernel: int = 5,
        confidence_quality_penalty: float = 0.5,
        confidence_max: float = 0.75,
        confidence_power: float = 1.5,
        confidence_min_valid_latent: float = 1e-6,
        confidence_boundary_penalty: float = 0.35,
        confidence_boundary_kernel: int = 5,
        confidence_invisible_loss_boost: float = 0.5,
        # SMPL/camera robustness
        smpl_perturb_prob: float = 0.7,
        smpl_global_orient_noise_std: float = 0.025,
        smpl_body_pose_noise_std: float = 0.02,
        smpl_trans_noise_std: float = 0.01,
        smpl_shape_noise_std: float = 0.01,
        camera_perturb_prob: float = 0.35,
        camera_rot_noise_std: float = 0.01,
        camera_trans_noise_std: float = 0.005,
        camera_focal_noise_std: float = 0.01,
        camera_principal_noise_std: float = 0.005,
        projected_uv_dropout_prob: float = 0.10,
        projected_uv_patch_dropout_prob: float = 0.20,
        projected_uv_noise_std: float = 0.01,
        visibility_corrupt_prob: float = 0.20,
        dino_condition_dropout_prob: float = 0.10,
        vae_condition_dropout_prob: float = 0.10,
        normal_condition_dropout_prob: float = 0.05,
        cfg_train_uncond_prob: float = 0.10,
        val_cfg_scale: float = 1.0,
        cfg_rescale: float = 0.0,
        force_unconditional_condition: bool = False,
        compute_val_uv_consistency: bool = True,
        uv_consistency_size: int = 256,
        uv_consistency_max_pairs: int = 6,
        uv_consistency_min_overlap: float = 0.01,
        val_sampling_steps: int = 10,
        diffusion_forward_fp32: bool = True,
        force_diffusion_model_fp32: bool = True,
        condition_clip_value: float = 12.0,
        latent_clip_value: float = 8.0,
        skip_nonfinite_checkpoint_tensors: bool = True,
        debug_check_params_every_n_steps: int = 100,
        stop_on_nonfinite_grad: bool = True,
        debug_nan_checks: bool = True,
        debug_nan_every_n_steps: int = 1,
        # Implementation note.
        optimizer_config: dict = None,
        lr_scheduler_config: dict = None,
        vis_freq: int = 50,
        enable_diffusion_stage_vis: bool = True,
        diffusion_vis_max_views: int = 5,
        logdir: str = 'logs',
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()
        if str(self.hparams.student_target_mode).lower() in ("render_only", "no_teacher_render"):
            self.hparams.training_stage = "with_image_loss"
            self.hparams.diffusion_loss_lambda = 0.0

        # ============================================================
        # 1. VAE Encoder, DINO Encoder, Geometric Projector
        # ============================================================
        main_print("Initializing frozen components: DINO Encoder, VAE Encoder, Projector...")

        # DINO Encoder
        self.dino_encoder = DINO_Enocder(**dino_encoder_config)

        # Frozen AutoencoderDC encoder. The student does not use the teacher VAE adaptor here.
        self.vae_encoder = AutoencoderDC.from_pretrained(
            vae_encoder_config.vae_pretrained
        ).encoder
        for param in self.vae_encoder.parameters():
            param.requires_grad = False
        self.vae_encoder.eval()

        # Enhance
        self.enhance = instantiate_from_config(enhance_config)
        enhance_out_channels = int(enhance_config.params.get("out_channels", 512))
        self.neck_to_enhance_adapter = nn.Conv2d(
            int(vae_encoder_config.finetune_out_channels),
            enhance_out_channels,
            kernel_size=1,
        )
        self._init_neck_to_enhance_adapter()

        # IDOL Decoder
        self.idol_decoder = UVNDecoder_gender(**idol_decoder_config['params'])
        refiner_in_dim = int(idol_decoder_config['params']['refiner_param']['in_dim'])
        self.decoder_texture_fusion = None
        if self.hparams.use_projected_texture_in_decoder:
            projected_channels = 3 if self.hparams.use_projected_rgb_in_decoder else refiner_in_dim
            self.decoder_texture_fusion = nn.Sequential(
                nn.Conv2d(refiner_in_dim + projected_channels + 1, refiner_in_dim, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(refiner_in_dim, refiner_in_dim, kernel_size=1),
            )
            # Zero init keeps the old decoder behavior at step 0, then learns details.
            nn.init.zeros_(self.decoder_texture_fusion[-1].weight)
            nn.init.zeros_(self.decoder_texture_fusion[-1].bias)

        # Geometric projector backed by the SMPL model inside the IDOL decoder.
        projector_smpl = self.idol_decoder.deformer.body_model
        self.projector = GeometricProjector(smpl_model=projector_smpl, **projector_config)
        self.decoder_projector = None
        if self.hparams.use_projected_texture_in_decoder and self.hparams.use_projected_rgb_in_decoder:
            decoder_projector_config = dict(omegaconf_to_dict(projector_config))
            decoder_projector_config["uv_map_size"] = int(self.hparams.decoder_projected_texture_size)
            self.decoder_projector = GeometricProjector(
                smpl_model=projector_smpl,
                **decoder_projector_config,
            )
        self.consistency_projector = None
        if bool(getattr(self.hparams, "compute_val_uv_consistency", True)):
            consistency_projector_config = dict(omegaconf_to_dict(projector_config))
            consistency_projector_config["uv_map_size"] = int(getattr(self.hparams, "uv_consistency_size", 256))
            self.consistency_projector = GeometricProjector(
                smpl_model=projector_smpl,
                **consistency_projector_config,
            )

        # The decoder expects activated UV codes.
        self.code_activation = nn.Tanh()

        # ============================================================
        # 2. SANA UNet backbone
        # ============================================================
        diffusion_model_config_dict = omegaconf_to_dict(diffusion_model_config)
        self.diffusion_backend = str(diffusion_backend).lower()
        if self.diffusion_backend == "unet":
            main_print("Initializing UVConditionUNet for the SANA backbone ablation...")
            unet_cfg = omegaconf_to_dict(unet_config or {})
            self.diffusion_model = UVConditionUNet(
                in_channels=diffusion_model_config_dict.get("in_channels", 32),
                out_channels=diffusion_model_config_dict.get("out_channels", 32),
                cond_channels=diffusion_model_config_dict.get("caption_channels", 64),
                **unet_cfg,
            )
        elif self.diffusion_backend == "sana":
            main_print("Initializing SanaMS diffusion model...")
            self.diffusion_model = build_model(
                diffusion_model_config['model'],
                **diffusion_model_config_dict
            )
        else:
            raise ValueError(f"Unknown diffusion_backend: {diffusion_backend}. Use 'sana' or 'unet'.")

        # Diffusion training scheduler.
        self.train_diffusion = Scheduler(
            str(diffusion_scheduler_config['params']['diffusion_steps']),
            noise_schedule=diffusion_scheduler_config['params']['noise_schedule'],
            predict_flow_v=diffusion_scheduler_config['params']['predict_flow_v'],
            learn_sigma=diffusion_scheduler_config['params']['learn_sigma'],
            pred_sigma=diffusion_scheduler_config['params']['pred_sigma'],
            snr=False,
        )

        # ============================================================
        # 3.
        # ============================================================
        self._load_and_freeze_components(
            getuv_pretrained_path, sana_pretrained_path, diffusion_pretrained_path
        )

        # ============================================================
        # 4.
        # ============================================================
        self.lpips_metric = TorchMetricsLPIPS(net_type='vgg', normalize=True).eval()
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).eval()
        self.train_psnr = PeakSignalNoiseRatio(data_range=1.0).eval()
        self.val_psnr = PeakSignalNoiseRatio(data_range=1.0).eval()
        self.fid_metric = FrechetInceptionDistance(feature=64).eval()

        # ============================================================
        # 5.
        # ============================================================
        self.vis_freq = vis_freq
        self.logdir = logdir
        self.decoder_finetuning_enabled = False
        self.training_stage = training_stage
        self.phase_switch_step = phase_switch_step
        self.scale_factor = 0.41407
        self.automatic_optimization = True
        self.warmup_steps = 2000 if training_stage == "with_image_loss" else 5000

        self.optimizer_config = optimizer_config or {
            'lr': learning_rate, 'weight_decay': 0.001,
            'eps': 1e-6, 'betas': [0.9, 0.999]
        }

        # Implementation note.
        self.val_ssim_scores = []
        self.val_lpips_scores = []
        self.validation_inference_times = []
        self.sanity_psnr_scores = []
        self.sanity_ssim_scores = []
        self.sanity_lpips_scores = []

    # ==================================================================
    # Implementation note.
    # ==================================================================

    def _load_and_freeze_components(self, getuv_path, sana_base_path, diffusion_path):
        """Load pretrained teacher/diffusion weights and freeze teacher-side modules."""
        loaded_base = False

        def load_matching_state_dict(state_dict, source_name):
            current = self.state_dict()
            filtered = {}
            skipped = []
            skipped_nonfinite = []
            for key, value in state_dict.items():
                if key in current and hasattr(value, "shape") and current[key].shape != value.shape:
                    skipped.append((key, tuple(value.shape), tuple(current[key].shape)))
                    continue
                if (
                    bool(getattr(self.hparams, "skip_nonfinite_checkpoint_tensors", True))
                    and torch.is_tensor(value)
                    and torch.is_floating_point(value)
                    and not torch.isfinite(value).all().item()
                ):
                    skipped_nonfinite.append(key)
                    continue
                filtered[key] = value
            missing, unexpected = self.load_state_dict(filtered, strict=False)
            if skipped:
                examples = ", ".join(
                    f"{k}: ckpt{old}->model{new}" for k, old, new in skipped[:5]
                )
                main_print(f"Skipped {len(skipped)} shape-mismatched tensors from {source_name}: {examples}")
            if skipped_nonfinite:
                examples = ", ".join(skipped_nonfinite[:8])
                main_print(
                    f"Skipped {len(skipped_nonfinite)} non-finite tensors from {source_name}: {examples}. "
                    "Use an earlier clean checkpoint if this happens."
                )
            return missing, unexpected

        def keep_only_requested_diffusion_keys(state_dict):
            prefixes = tuple(getattr(self.hparams, "diffusion_ckpt_load_prefixes", ("diffusion_model.",)))
            if not prefixes:
                prefixes = ("diffusion_model.",)
            kept = {k: v for k, v in state_dict.items() if k.startswith(prefixes)}
            removed = len(state_dict) - len(kept)
            if removed > 0:
                main_print(
                    f"Protected teacher modules while loading diffusion checkpoint: "
                    f"kept {len(kept)} keys with prefixes={prefixes}, removed {removed} non-diffusion keys."
                )
            return kept

        # 1. teacher
        if getuv_path and os.path.exists(getuv_path):
            main_print(f"Loading teacher-side components from {getuv_path}...")
            ckpt = torch.load(getuv_path, map_location='cpu', weights_only=False)
            state_dict = ckpt.get('state_dict', ckpt)
            load_matching_state_dict(state_dict, getuv_path)
            main_print("Loaded DINO, VAE, projector, Enhance, and IDOL decoder weights.")
            loaded_base = True

        # Implementation note.
        self.dino_encoder.eval()
        self.vae_encoder.eval()
        self.projector.eval()
        if self.decoder_projector is not None:
            self.decoder_projector.eval()
        if self.consistency_projector is not None:
            self.consistency_projector.eval()
        frozen_condition_modules = [self.dino_encoder, self.vae_encoder, self.projector]
        if self.decoder_projector is not None:
            frozen_condition_modules.append(self.decoder_projector)
        if self.consistency_projector is not None:
            frozen_condition_modules.append(self.consistency_projector)
        for module in frozen_condition_modules:
            for param in module.parameters():
                param.requires_grad = False

        # Load diffusion weights. The UNet ablation skips SANA checkpoints by design.
        if self.diffusion_backend == "unet":
            if diffusion_path:
                main_print(
                    f"UNet ablation backend is enabled; skip SANA diffusion checkpoint: {diffusion_path}"
                )
            if sana_base_path:
                main_print(
                    f"UNet ablation backend is enabled; skip SANA base checkpoint: {sana_base_path}"
                )
        elif diffusion_path and os.path.exists(diffusion_path):
            main_print(f"Loading diffusion checkpoint from {diffusion_path}...")
            ckpt = torch.load(diffusion_path, map_location='cpu', weights_only=False)
            state_dict = ckpt.get('state_dict', ckpt)

            if loaded_base and bool(getattr(self.hparams, "protect_teacher_modules_from_diffusion_ckpt", True)):
                state_dict = keep_only_requested_diffusion_keys(state_dict)

            if loaded_base:
                # Keep teacher-side modules protected when loading student checkpoints.
                skip_prefixes = (
                    'dino_encoder.', 'projector.', 'vae_encoder.',
                    # 'idol_decoder.', 'enhance.',
                    # 'diffusion_model.y_embedder.y_proj.fc1.',
                    # 'diffusion_model.y_embedder.y_embedding'
                )
                keys_to_remove = [k for k in state_dict if k.startswith(skip_prefixes)]
                for k in keys_to_remove:
                    del state_dict[k]

            missing, unexpected = load_matching_state_dict(state_dict, diffusion_path)
            main_print(f"Diffusion weights loaded (missing: {len(missing)}, unexpected: {len(unexpected)})")

        elif sana_base_path and os.path.exists(sana_base_path):
            main_print(f"Initializing SanaMS from base checkpoint: {sana_base_path}")
            sana_sd = torch.load(sana_base_path, map_location='cpu', weights_only=False)["state_dict"]
            # The text embedder is replaced by UV conditioning and must be trained separately.
            sana_sd = {k: v for k, v in sana_sd.items() if not k.startswith('y_embedder.')}
            self.diffusion_model.load_state_dict(sana_sd, strict=False)

        # 3. Decoder
        self._configure_diffusion_trainable_modules()
        self._force_diffusion_model_float32()

        for param in self.idol_decoder.parameters():
            param.requires_grad = False
        self.idol_decoder.eval()
        if self.decoder_texture_fusion is not None:
            for param in self.decoder_texture_fusion.parameters():
                param.requires_grad = False
            self.decoder_texture_fusion.eval()

        if self.hparams.training_stage == "diffusion_only":
            main_print("Stage: diffusion_only; freezing IDOL Decoder and Enhance.")
            for param in self.enhance.parameters():
                param.requires_grad = False
            for param in self.neck_to_enhance_adapter.parameters():
                param.requires_grad = False
            self.enhance.eval()
            self.neck_to_enhance_adapter.eval()
        else:
            main_print("Stage: with_image_loss; enabling Enhance fine-tuning.")
            self.decoder_finetuning_enabled = True
            for param in self.enhance.parameters():
                param.requires_grad = True
            for param in self.neck_to_enhance_adapter.parameters():
                param.requires_grad = True
            self.enhance.train()
            self.neck_to_enhance_adapter.train()
            if self.decoder_texture_fusion is not None and self.hparams.finetune_decoder_texture_fusion:
                for param in self.decoder_texture_fusion.parameters():
                    param.requires_grad = True
                self.decoder_texture_fusion.train()

        self.code_activation.eval()

    def _configure_diffusion_trainable_modules(self):
        """
        Full fine-tuning policy for the inpaint student.

        This file follows the older diff0208_32.py style: load the pretrained
        diffusion transformer, keep the teacher/getuv modules frozen, and update
        the diffusion model parameters directly. Extra legacy yaml fields are
        accepted by **kwargs and ignored.
        """
        train_diffusion = bool(getattr(self.hparams, "full_finetune_diffusion", True))
        if bool(getattr(self.hparams, "freeze_diffusion_backbone", False)):
            train_diffusion = False

        for param in self.diffusion_model.parameters():
            param.requires_grad = train_diffusion

        trainable_tensors = sum(1 for p in self.diffusion_model.parameters() if p.requires_grad)
        trainable_values = sum(p.numel() for p in self.diffusion_model.parameters() if p.requires_grad)
        total_values = sum(p.numel() for p in self.diffusion_model.parameters())
        self.diffusion_model.train(train_diffusion)
        main_print(
            "Diffusion full fine-tune policy: "
            f"train_diffusion={train_diffusion}, "
            f"trainable_tensors={trainable_tensors}, "
            f"trainable_values={trainable_values:,}/{total_values:,}"
        )

    def _force_diffusion_model_float32(self):
        """
        Sana forwards cast inputs to self.dtype. If checkpoint/model params are bf16,
        disabling autocast outside is not enough and y-condition backprop can overflow.
        Full diffusion fine-tuning is much more stable when the model dtype is fp32.
        """
        if not bool(getattr(self.hparams, "force_diffusion_model_fp32", True)):
            return
        self.diffusion_model.float()
        try:
            dtype = next(self.diffusion_model.parameters()).dtype
        except StopIteration:
            dtype = "unknown"
        main_print(f"Diffusion model dtype forced to {dtype} for stable backward.")

    # ==================================================================
    # Soft Confidence Map
    # ==================================================================

    def _perturb_smpl_params(self, smpl_params):
        """Create noisy SMPL observations for robust inverse mapping training."""
        if (not self.training) or self.hparams.smpl_perturb_prob <= 0:
            return smpl_params
        if torch.rand(1, device=smpl_params.device).item() >= self.hparams.smpl_perturb_prob:
            return smpl_params

        noisy = smpl_params.clone()

        def add_noise(start, end, std):
            if std <= 0 or noisy.shape[-1] < end:
                return
            noisy[:, start:end] = noisy[:, start:end] + torch.randn_like(noisy[:, start:end]) * std

        # Layout: scale(1), transl(3), global_orient(3), body_pose(63), betas(10), hands/jaw/eyes/expression.
        add_noise(1, 4, self.hparams.smpl_trans_noise_std)
        add_noise(4, 7, self.hparams.smpl_global_orient_noise_std)
        add_noise(7, 70, self.hparams.smpl_body_pose_noise_std)
        add_noise(70, 80, self.hparams.smpl_shape_noise_std)
        return noisy

    def _axis_angle_to_matrix(self, axis_angle):
        """Batch Rodrigues rotation for small camera perturbations."""
        theta = torch.linalg.norm(axis_angle, dim=-1, keepdim=True).clamp_min(1e-8)
        axis = axis_angle / theta
        x, y, z = axis.unbind(dim=-1)
        zeros = torch.zeros_like(x)
        K = torch.stack([
            zeros, -z, y,
            z, zeros, -x,
            -y, x, zeros,
        ], dim=-1).reshape(-1, 3, 3)
        eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0)
        sin_t = torch.sin(theta).view(-1, 1, 1)
        cos_t = torch.cos(theta).view(-1, 1, 1)
        return eye + sin_t * K + (1.0 - cos_t) * torch.bmm(K, K)

    def _perturb_camera(self, camera):
        """Noisy camera used only for projector conditions; GT/render cameras stay clean."""
        if (not self.training) or self.hparams.camera_perturb_prob <= 0:
            return camera
        if torch.rand(1, device=camera.device).item() >= self.hparams.camera_perturb_prob:
            return camera

        noisy = camera.clone().contiguous()
        intr = noisy[..., :4]
        if self.hparams.camera_focal_noise_std > 0:
            focal_scale = 1.0 + torch.randn_like(intr[..., :2]) * self.hparams.camera_focal_noise_std
            intr[..., :2] = intr[..., :2] * focal_scale
        if self.hparams.camera_principal_noise_std > 0:
            principal_scale = intr[..., 2:4].abs().clamp_min(1.0)
            intr[..., 2:4] = intr[..., 2:4] + torch.randn_like(intr[..., 2:4]) * principal_scale * self.hparams.camera_principal_noise_std

        w2c = noisy[..., 4:].clone().reshape(-1, 4, 4)
        if self.hparams.camera_rot_noise_std > 0:
            rot_noise = torch.randn(w2c.shape[0], 3, device=w2c.device, dtype=w2c.dtype) * self.hparams.camera_rot_noise_std
            R_noise = self._axis_angle_to_matrix(rot_noise)
            w2c[:, :3, :3] = torch.bmm(R_noise, w2c[:, :3, :3])
        if self.hparams.camera_trans_noise_std > 0:
            w2c[:, :3, 3] = w2c[:, :3, 3] + torch.randn_like(w2c[:, :3, 3]) * self.hparams.camera_trans_noise_std
        noisy[..., 4:] = w2c.reshape(noisy[..., 4:].shape).clone()
        return noisy

    def _augment_projected_condition(self, projected_uv, visibility_mask):
        """
        Corrupt visible UV conditions during training so the diffusion model learns
        to repair SMPL/camera projection errors instead of copying them blindly.
        """
        if not self.training:
            return projected_uv, visibility_mask

        if visibility_mask.dim() == 3:
            visibility_mask = visibility_mask[:, None]
        elif visibility_mask.dim() == 4 and visibility_mask.shape[-1] == 1:
            visibility_mask = visibility_mask.permute(0, 3, 1, 2)
        visibility_mask = visibility_mask.to(dtype=projected_uv.dtype, device=projected_uv.device)

        if self.hparams.projected_uv_dropout_prob > 0:
            if torch.rand(1, device=projected_uv.device).item() < self.hparams.projected_uv_dropout_prob:
                return torch.zeros_like(projected_uv), torch.zeros_like(visibility_mask)

        if self.hparams.projected_uv_patch_dropout_prob > 0:
            keep_prob = 1.0 - float(self.hparams.projected_uv_patch_dropout_prob)
            coarse_h = max(4, projected_uv.shape[-2] // 8)
            coarse_w = max(4, projected_uv.shape[-1] // 8)
            keep = (torch.rand(projected_uv.shape[0], 1, coarse_h, coarse_w, device=projected_uv.device) < keep_prob).float()
            keep = F.interpolate(keep, size=projected_uv.shape[-2:], mode='nearest')
            projected_uv = projected_uv * keep
            visibility_mask = visibility_mask * keep

        if self.hparams.projected_uv_noise_std > 0:
            noise = torch.randn_like(projected_uv) * self.hparams.projected_uv_noise_std
            projected_uv = projected_uv + noise * visibility_mask

        if self.hparams.visibility_corrupt_prob > 0:
            if torch.rand(1, device=projected_uv.device).item() < self.hparams.visibility_corrupt_prob:
                visibility_mask = visibility_mask * torch.empty_like(visibility_mask).uniform_(0.65, 1.0)

        return projected_uv, visibility_mask

    def compute_confidence_map(self, visibility_mask, projected_uv,
                                latent_h=32, latent_w=32):
        'Student UV inpaint diffusion model documentation.'
        if visibility_mask.dim() == 3:
            visibility_mask = visibility_mask.unsqueeze(1)

        # 1. latent
        base_conf = F.interpolate(
            visibility_mask.float(),
            size=(latent_h, latent_w),
            mode='bilinear', align_corners=False
        )

        # 2.
        k = self.hparams.confidence_blur_kernel
        base_conf = F.avg_pool2d(base_conf, kernel_size=k, stride=1, padding=k // 2)

        boundary_k = max(3, int(self.hparams.confidence_boundary_kernel))
        if boundary_k % 2 == 0:
            boundary_k += 1
        dilated = F.max_pool2d(base_conf, kernel_size=boundary_k, stride=1, padding=boundary_k // 2)
        eroded = -F.max_pool2d(-base_conf, kernel_size=boundary_k, stride=1, padding=boundary_k // 2)
        boundary = (dilated - eroded).clamp(0.0, 1.0)
        base_conf = base_conf * (1.0 - self.hparams.confidence_boundary_penalty * boundary)

        if projected_uv is not None:
            uv_energy = F.interpolate(
                projected_uv.abs().mean(dim=1, keepdim=True),
                size=(latent_h, latent_w),
                mode='bilinear', align_corners=False
            )
            valid_latent = (uv_energy > self.hparams.confidence_min_valid_latent).float()
            base_conf = base_conf * valid_latent

        confidence = base_conf.clamp(0.0, 1.0)
        confidence = confidence.pow(self.hparams.confidence_power)
        confidence = confidence.clamp(0.0, self.hparams.confidence_max)
        return confidence

    def _high_frequency_residual(self, tensor):
        residuals = []
        for kernel_size in (3, 5):
            pad = kernel_size // 2
            low = F.avg_pool2d(tensor, kernel_size, stride=1, padding=pad)
            residuals.append(tensor - low)
        return sum(residuals) / len(residuals)

    def _high_frequency_l1_loss(self, rendered, target, mask=None):
        diff = (self._high_frequency_residual(rendered) - self._high_frequency_residual(target)).abs()
        if mask is None:
            return diff.mean()
        denom = mask.sum() * rendered.shape[1] + 1e-6
        return (diff * mask).sum() / denom

    def _domain_loss_scale(self, domain_ids, synthetic_weight, scan_weight=1.0):
        """domain_id: 0=scan/w2c, 1=synthetic/ndc."""
        if domain_ids is None:
            return torch.tensor(float(scan_weight), device=self.device)
        domain_ids = domain_ids.to(self.device).float().view(-1)
        scan = torch.full_like(domain_ids, float(scan_weight))
        synthetic = torch.full_like(domain_ids, float(synthetic_weight))
        return torch.where(domain_ids > 0.5, synthetic, scan).mean()

    def _should_debug_nan(self):
        if not bool(getattr(self.hparams, "debug_nan_checks", True)):
            return False
        every = max(1, int(getattr(self.hparams, "debug_nan_every_n_steps", 1)))
        return int(getattr(self, "global_step", 0)) % every == 0

    def _tensor_debug_summary(self, name, tensor):
        if tensor is None:
            main_print(f"[NaNDebug] {name}: None")
            return
        if not torch.is_tensor(tensor):
            main_print(f"[NaNDebug] {name}: non-tensor type={type(tensor)} value={tensor}")
            return
        with torch.no_grad():
            x = tensor.detach()
            finite = torch.isfinite(x)
            total = x.numel()
            finite_count = int(finite.sum().item()) if total > 0 else 0
            finite_ratio = finite_count / max(1, total)
            if finite_count > 0:
                vals = x[finite].float()
                min_v = vals.min().item()
                max_v = vals.max().item()
                mean_v = vals.mean().item()
                std_v = vals.std(unbiased=False).item() if vals.numel() > 1 else 0.0
            else:
                min_v = max_v = mean_v = std_v = float("nan")
            main_print(
                f"[NaNDebug] step={getattr(self, 'global_step', -1)} {name}: "
                f"shape={tuple(x.shape)} dtype={x.dtype} device={x.device} "
                f"finite={finite_count}/{total} ({finite_ratio:.4f}) "
                f"min={min_v:.6g} max={max_v:.6g} mean={mean_v:.6g} std={std_v:.6g}"
            )

    def _check_finite(self, name, tensor, batch_idx=None):
        if not self._should_debug_nan():
            return True
        if tensor is None:
            main_print(f"[NaNDebug] batch={batch_idx} {name} is None")
            return False
        if not torch.is_tensor(tensor):
            return True
        with torch.no_grad():
            ok = torch.isfinite(tensor).all().item()
        if not ok:
            main_print(f"[NaNDebug] non-finite tensor found at batch={batch_idx}: {name}")
            self._tensor_debug_summary(name, tensor)
        return bool(ok)

    def _clip_finite_tensor(self, name, tensor, clip_value, batch_idx=None):
        if tensor is None:
            return tensor
        tensor = torch.nan_to_num(tensor.float(), nan=0.0, posinf=float(clip_value), neginf=-float(clip_value))
        if clip_value is not None and float(clip_value) > 0:
            tensor = tensor.clamp(-float(clip_value), float(clip_value))
        self._check_finite(name, tensor, batch_idx)
        return tensor

    def _run_diffusion_model(self, x_in, t_input, y_in, mask):
        model_kwargs = dict(y=y_in, mask=mask, data_info={})
        if bool(getattr(self.hparams, "diffusion_forward_fp32", True)) and x_in.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                pred = self.diffusion_model(x_in.float(), t_input, **model_kwargs)
        else:
            pred = self.diffusion_model(x_in, t_input, **model_kwargs)
        if isinstance(pred, tuple):
            pred = pred[0]
        return pred.float()

    def _forward_diffusion(self, x_t, t_input, y, mask, batch_idx=None, cfg_scale=1.0):
        x_in = self._clip_finite_tensor("train_or_val/x_t_for_model", x_t, self.hparams.latent_clip_value, batch_idx)
        y_in = self._clip_finite_tensor("train_or_val/y_for_model", y, self.hparams.condition_clip_value, batch_idx)
        cfg_scale = float(cfg_scale)
        if self.training or cfg_scale <= 1.0:
            return self._run_diffusion_model(x_in, t_input, y_in, mask)

        y_uncond = torch.zeros_like(y_in)
        x_cat = torch.cat([x_in, x_in], dim=0)
        t_cat = torch.cat([t_input, t_input], dim=0)
        y_cat = torch.cat([y_uncond, y_in], dim=0)
        mask_cat = torch.cat([mask, mask], dim=0) if mask is not None else None
        pred_uncond, pred_cond = self._run_diffusion_model(x_cat, t_cat, y_cat, mask_cat).chunk(2, dim=0)
        guided = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

        # Optional CFG rescale prevents over-guidance from exploding the flow.
        rescale = float(getattr(self.hparams, "cfg_rescale", 0.0))
        if rescale > 0:
            dims = tuple(range(1, guided.dim()))
            cond_std = pred_cond.std(dim=dims, keepdim=True).clamp_min(1e-6)
            guided_std = guided.std(dim=dims, keepdim=True).clamp_min(1e-6)
            guided_rescaled = guided * (cond_std / guided_std)
            guided = rescale * guided_rescaled + (1.0 - rescale) * guided
        return guided.float()

    def _should_check_params(self):
        if not bool(getattr(self.hparams, "debug_nan_checks", True)):
            return False
        every = int(getattr(self.hparams, "debug_check_params_every_n_steps", 0))
        return every > 0 and int(getattr(self, "global_step", 0)) % every == 0

    def _check_module_parameters_finite(self, module_name, module, include_grads=False, max_items=8):
        bad = []
        for name, param in module.named_parameters():
            tensors = [("param", param.data)]
            if include_grads and param.grad is not None:
                tensors.append(("grad", param.grad))
            for kind, tensor in tensors:
                if torch.is_tensor(tensor) and torch.is_floating_point(tensor):
                    with torch.no_grad():
                        if not torch.isfinite(tensor).all().item():
                            bad.append((name, kind, tensor))
                            break
            if len(bad) >= max_items:
                break
        if bad:
            main_print(f"[NaNDebug] non-finite {module_name} tensors detected:")
            for name, kind, tensor in bad:
                self._tensor_debug_summary(f"{module_name}.{name}.{kind}", tensor)
            return False
        return True

    def on_after_backward(self):
        if not bool(getattr(self.hparams, "stop_on_nonfinite_grad", True)):
            return
        if not bool(getattr(self.hparams, "debug_nan_checks", True)):
            return
        ok = self._check_module_parameters_finite("diffusion_model", self.diffusion_model, include_grads=True)
        if not ok:
            raise FloatingPointError(
                "Non-finite diffusion gradient/parameter detected before optimizer step. "
                "Stop now and resume from the previous clean checkpoint."
            )

    def _build_decoder_refiner_input(self, code_for_decoder, projected_uv, visibility_mask):
        """Fuse projected latent details into the IDOL refiner input."""
        if self.decoder_texture_fusion is None or projected_uv is None or visibility_mask is None:
            return code_for_decoder

        target_size = code_for_decoder.shape[-2:]
        projected_uv = projected_uv.to(dtype=code_for_decoder.dtype, device=code_for_decoder.device)
        if projected_uv.shape[-2:] != target_size:
            projected_uv = F.interpolate(projected_uv, size=target_size, mode='bilinear', align_corners=False)

        if visibility_mask.dim() == 3:
            visibility_mask = visibility_mask[:, None]
        elif visibility_mask.dim() == 4 and visibility_mask.shape[-1] == 1:
            visibility_mask = visibility_mask.permute(0, 3, 1, 2)
        visibility_mask = visibility_mask.to(dtype=code_for_decoder.dtype, device=code_for_decoder.device)
        if visibility_mask.shape[-2:] != target_size:
            visibility_mask = F.interpolate(visibility_mask, size=target_size, mode='nearest')

        visible_projected = projected_uv * visibility_mask
        fusion_input = torch.cat([code_for_decoder, visible_projected, visibility_mask], dim=1)
        return code_for_decoder + self.decoder_texture_fusion(fusion_input)

    def _init_neck_to_enhance_adapter(self):
        """Initialize latent-to-enhance proxy as a deterministic channel tiling map."""
        with torch.no_grad():
            self.neck_to_enhance_adapter.weight.zero_()
            self.neck_to_enhance_adapter.bias.zero_()
            in_ch = self.neck_to_enhance_adapter.weight.shape[1]
            out_ch = self.neck_to_enhance_adapter.weight.shape[0]
            for out_idx in range(out_ch):
                self.neck_to_enhance_adapter.weight[out_idx, out_idx % in_ch, 0, 0] = 1.0

    def _sample_dependency_scale(self, base_scale, bypass_prob, is_train):
        scale = float(base_scale)
        if is_train and float(bypass_prob) > 0:
            if torch.rand((), device=self.device).item() < float(bypass_prob):
                scale = 0.0
        return scale

    def _latent_tokens_to_enhance_map(self, latent_seq, target_like):
        B, L, C = latent_seq.shape
        spatial = int(math.sqrt(L))
        if spatial * spatial != L:
            raise ValueError(f"latent token length {L} is not a square number.")
        latent_map = latent_seq.transpose(1, 2).reshape(B, C, spatial, spatial)
        if latent_map.shape[-2:] != target_like.shape[-2:]:
            latent_map = F.interpolate(latent_map, size=target_like.shape[-2:], mode='bilinear', align_corners=False)
        latent_map = latent_map.to(dtype=target_like.dtype, device=target_like.device)
        return self.neck_to_enhance_adapter(latent_map)

    def _blend_enhance_features(self, latent_seq, enhanced_map, is_train):
        """Use Enhance as a residual semantic/detail helper instead of replacing the latent."""
        if not bool(getattr(self.hparams, "use_enhance_residual_blend", True)):
            return enhanced_map, torch.tensor(1.0, device=self.device), torch.tensor(0.0, device=self.device)
        scale = self._sample_dependency_scale(
            getattr(self.hparams, "enhance_residual_scale", 1.0),
            getattr(self.hparams, "enhance_bypass_prob", 0.0),
            is_train,
        )
        scale_t = torch.tensor(scale, dtype=enhanced_map.dtype, device=enhanced_map.device)
        latent_proxy = self._latent_tokens_to_enhance_map(latent_seq, enhanced_map)
        residual = enhanced_map - latent_proxy
        blended = latent_proxy + scale_t * residual
        return blended, scale_t.detach(), residual.detach().abs().mean()

    def _blend_refiner_code(self, decoder_input, refiner_output, is_train):
        """Use StyleUNet refiner as a residual correction to the aligned decoder code."""
        if not bool(getattr(self.hparams, "use_refiner_residual_blend", True)):
            return refiner_output, torch.tensor(1.0, device=self.device), torch.tensor(0.0, device=self.device)
        if decoder_input.shape != refiner_output.shape:
            main_print(
                "Warning: decoder/refiner code shapes differ; fallback to full refiner output. "
                f"decoder={tuple(decoder_input.shape)}, refiner={tuple(refiner_output.shape)}"
            )
            return refiner_output, torch.tensor(1.0, device=self.device), torch.tensor(0.0, device=self.device)
        scale = self._sample_dependency_scale(
            getattr(self.hparams, "refiner_residual_scale", 1.0),
            getattr(self.hparams, "refiner_bypass_prob", 0.0),
            is_train,
        )
        scale_t = torch.tensor(scale, dtype=refiner_output.dtype, device=refiner_output.device)
        residual = refiner_output - decoder_input
        blended = decoder_input + scale_t * residual
        return blended, scale_t.detach(), residual.detach().abs().mean()

    def _decode_uv_latent_to_render_code(self, uv_latent, dino_feature, projected_uv, visibility_mask):
        """Decode a 32-channel UV latent through the same frozen teacher decoder path."""
        if uv_latent is None:
            return None
        uv_latent = uv_latent.to(self.device)
        if uv_latent.dim() == 3:
            uv_latent = uv_latent.unsqueeze(0)
        expected_c = int(self.neck_to_enhance_adapter.weight.shape[1])
        if uv_latent.dim() != 4:
            raise ValueError(f"Expected gt_uv_feature/pred latent to be BCHW, got {tuple(uv_latent.shape)}")
        if uv_latent.shape[1] != expected_c and uv_latent.shape[-1] == expected_c:
            uv_latent = uv_latent.permute(0, 3, 1, 2).contiguous()
        if uv_latent.shape[1] != expected_c:
            raise ValueError(
                f"Expected {expected_c}-channel gt_uv_feature, got shape {tuple(uv_latent.shape)}. "
                "For diffusion GT visualization, regenerate GT UV with --target_feature features_from_neck."
            )

        B = uv_latent.shape[0]
        latent_seq = uv_latent.flatten(2).transpose(1, 2)
        enhanced_raw = self.enhance(latent_seq, dino_feature)
        enhanced, _, _ = self._blend_enhance_features(latent_seq, enhanced_raw, is_train=False)
        code_for_decoder = self.idol_decoder.upsample_conv(enhanced.float())
        decoder_input = self._build_decoder_refiner_input(code_for_decoder, projected_uv, visibility_mask)
        refiner_output = self.idol_decoder.nerual_refiner(decoder_input)
        final_code_raw, _, _ = self._blend_refiner_code(decoder_input, refiner_output, is_train=False)
        return self.code_activation(final_code_raw)

    def _build_teacher_style_gt_visual_context(self, batch):
        """Build the same auxiliary decode context used when exporting teacher GT UV."""
        try:
            all_cond_imgs = batch['cond_imgs'].to(self.device)
            all_cond_target_imgs = batch['cond_target_imgs'].to(self.device)
            cond_intrinsics_input = batch.get('cond_intrinsics_input', batch['cond_intrinsics']).to(self.device)
            cond_intrinsics_target = batch.get('cond_intrinsics_target', cond_intrinsics_input).to(self.device)
            cond_poses_w2c = batch.get('cond_poses_w2c', batch['cond_poses']).to(self.device)
            B, N_total_views, _, _, _ = all_cond_imgs.shape

            all_input_cameras = torch.cat(
                [cond_intrinsics_input, cond_poses_w2c.reshape(B, N_total_views, -1)],
                dim=-1,
            )
            all_target_cameras = torch.cat(
                [cond_intrinsics_target, cond_poses_w2c.reshape(B, N_total_views, -1)],
                dim=-1,
            )
            preferred_indices = [1, 3, 5, 7, 0, 2, 4, 6, 8]
            indices = [i for i in preferred_indices if i < N_total_views]
            if len(indices) < 2:
                return None
            target_indices = indices[:min(4, len(indices) - 1)]
            input_indices = indices[len(target_indices):]
            if not input_indices:
                input_indices = [indices[0]]
                target_indices = indices[1:min(5, len(indices))]

            input_images = torch.stack([all_cond_imgs[b, input_indices] for b in range(B)])
            target_images = torch.stack([all_cond_target_imgs[b, target_indices] for b in range(B)])
            cameras_input = torch.stack([all_input_cameras[b, input_indices] for b in range(B)])
            cameras_target = torch.stack([all_target_cameras[b, target_indices] for b in range(B)])

            origin_image = batch['cond_origin_imgs'][:, 0].to(self.device).permute(0, 3, 1, 2)
            dino_features = self.dino_encoder(origin_image)
            dino_feature = torch.stack(dino_features['f_list']).permute(1, 0, 2, 3)

            smpl_params = batch['cond_smpl_param'].to(self.device)
            smpl_outputs = self.idol_decoder.deformer.forword_body_model(smpl_params)
            vertices = smpl_outputs.vertices
            input_bchw = input_images.permute(0, 1, 4, 2, 3).contiguous()
            input_w2c = cameras_input[..., 4:].reshape(B, len(input_indices), 4, 4)
            input_intrinsics = cameras_input[..., :4]

            projector = self.decoder_projector if self.decoder_projector is not None else self.projector
            projected_uv_numer = None
            visibility_sum = None
            for view_idx in range(len(input_indices)):
                view_projected_uv, view_visibility = projector(
                    input_bchw[:, view_idx].float(),
                    vertices.float(),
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
            return {
                "dino_feature": dino_feature,
                "projected_uv": projected_uv,
                "visibility_mask": visibility_mask,
                "smpl_params": smpl_params,
                "cameras_target": cameras_target,
                "target_images": target_images,
            }
        except Exception as e:
            main_print(f"[DiffusionVis] failed to build teacher-style GT context; fallback to student context: {e}")
            return None

    def _maybe_log_diffusion_stage_images(self, pred_clean_latent, saved_gt_uv_feature,
                                          dino_feature, smpl_params, cameras_target,
                                          target_images, projected_uv, visibility_mask,
                                          batch_idx, batch=None):
        """Render diffusion-only training snapshots using the real cached gt_uv_feature."""
        if not bool(getattr(self.hparams, "enable_diffusion_stage_vis", True)):
            return
        if self.global_step <= 0 or self.global_step % self.vis_freq != 0:
            return
        if getattr(self.trainer, "global_rank", 0) != 0:
            return
        if saved_gt_uv_feature is None:
            if batch_idx == 0 or self.global_step % max(1, self.vis_freq * 10) == 0:
                main_print("[DiffusionVis] gt_uv_feature is missing; cannot render saved-GT baseline.")
            return

        try:
            with torch.no_grad():
                self._tensor_debug_summary("diffusion_vis/saved_gt_uv_feature", saved_gt_uv_feature)
                teacher_vis = self._build_teacher_style_gt_visual_context(batch) if batch is not None else None
                if teacher_vis is not None:
                    gt_dino_feature = teacher_vis["dino_feature"]
                    gt_projected_uv = teacher_vis["projected_uv"]
                    gt_visibility_mask = teacher_vis["visibility_mask"]
                    cameras_vis_full = teacher_vis["cameras_target"]
                    targets_vis_full = teacher_vis["target_images"]
                    gt_smpl_params = teacher_vis["smpl_params"]
                else:
                    gt_dino_feature = dino_feature
                    gt_projected_uv = projected_uv
                    gt_visibility_mask = visibility_mask
                    cameras_vis_full = cameras_target
                    targets_vis_full = target_images
                    gt_smpl_params = smpl_params

                num_views = min(
                    int(getattr(self.hparams, "diffusion_vis_max_views", 5)),
                    int(cameras_vis_full.shape[1]),
                )
                cameras_vis = cameras_vis_full[:, :num_views].to(self.device)
                targets_vis = targets_vis_full[:, :num_views].to(self.device)

                pred_code = self._decode_uv_latent_to_render_code(
                    pred_clean_latent.detach(), dino_feature, projected_uv, visibility_mask
                )
                gt_code_from_saved_uv = self._decode_uv_latent_to_render_code(
                    saved_gt_uv_feature.detach(), gt_dino_feature, gt_projected_uv, gt_visibility_mask
                )

                pred_out = self.idol_decoder(
                    pred_code, smpl_params.to(self.device), cameras_vis,
                    num_views, return_loss=False
                )
                gt_out = self.idol_decoder(
                    gt_code_from_saved_uv, gt_smpl_params.to(self.device), cameras_vis,
                    num_views, return_loss=False
                )
                self._log_train_images(
                    pred_out['image'][0].detach(),
                    targets_vis[0].detach(),
                    gt_out['image'][0].detach(),
                    suffix="diffusion_stage_saved_gt",
                )
        except Exception as e:
            main_print(f"[DiffusionVis] failed to render diffusion-stage images: {e}")

    def _select_target_head_masks(self, batch, target_indices):
        mask_keys = (
            'cond_target_head_masks',
            'cond_target_sam2_head_masks',
            'cond_head_masks',
            'cond_sam2_head_masks',
            'head_masks',
            'sam2_head_masks',
        )
        for key in mask_keys:
            if key not in batch or batch[key] is None:
                continue
            masks = batch[key]
            if masks.dim() == 4:
                masks = masks.unsqueeze(-1)
            if masks.dim() != 5:
                continue

            if target_indices is None:
                selected = masks
            elif masks.shape[1] >= max(target_indices) + 1:
                selected = torch.stack([masks[b, target_indices] for b in range(masks.shape[0])])
            elif masks.shape[1] == len(target_indices):
                selected = masks
            else:
                continue
            return selected.to(self.device).float()
        return None

    def _prepare_flat_mask(self, masks, target_hw):
        if masks is None:
            return None
        if masks.dim() == 5 and masks.shape[-1] == 1:
            flat_mask = rearrange(masks, 'b n h w c -> (b n) c h w').contiguous().float()
        elif masks.dim() == 5 and masks.shape[2] == 1:
            flat_mask = rearrange(masks, 'b n c h w -> (b n) c h w').contiguous().float()
        else:
            return None
        if flat_mask.shape[-2:] != target_hw:
            flat_mask = F.interpolate(flat_mask, size=target_hw, mode='bilinear', align_corners=False)
        return (flat_mask > self.hparams.head_mask_threshold).float()

    def _crop_masked_regions(self, rendered, target, mask, crop_size):
        if mask is None:
            return None, None
        rendered_crops, target_crops = [], []
        _, _, height, width = rendered.shape
        for idx in range(rendered.shape[0]):
            mask_i = mask[idx:idx + 1]
            coords = (mask_i[0, 0] > self.hparams.head_mask_threshold).nonzero(as_tuple=False)
            if coords.numel() == 0:
                continue

            y0, x0 = coords.min(dim=0).values
            y1, x1 = coords.max(dim=0).values
            box_size = max((y1 - y0 + 1).item(), (x1 - x0 + 1).item())
            pad = max(2, int(box_size * 0.15))
            y0 = max(0, y0.item() - pad)
            x0 = max(0, x0.item() - pad)
            y1 = min(height - 1, y1.item() + pad)
            x1 = min(width - 1, x1.item() + pad)

            rendered_masked = rendered[idx:idx + 1] * mask_i + (1.0 - mask_i)
            target_masked = target[idx:idx + 1] * mask_i + (1.0 - mask_i)
            rendered_crop = rendered_masked[:, :, y0:y1 + 1, x0:x1 + 1]
            target_crop = target_masked[:, :, y0:y1 + 1, x0:x1 + 1]
            rendered_crops.append(F.interpolate(rendered_crop, size=(crop_size, crop_size), mode='bilinear', align_corners=False))
            target_crops.append(F.interpolate(target_crop, size=(crop_size, crop_size), mode='bilinear', align_corners=False))

        if not rendered_crops:
            return None, None
        return torch.cat(rendered_crops, dim=0), torch.cat(target_crops, dim=0)

    # ==================================================================
    # teacher_model
    # ==================================================================

    @torch.no_grad()
    def get_control_features(self, single_view_image, single_view_camera,
                              smpl_params, origin_image):
        'Student UV inpaint diffusion model documentation.'
        B, H_in, W_in, C_in = single_view_image.shape
        single_view_reshaped = single_view_image.permute(0, 3, 1, 2)  # [B, C, H, W]

        # 1. VAE
        vae_raw_output = self.vae_encoder(single_view_reshaped)
        if hasattr(vae_raw_output, 'latent_dist'):
            vae_encoded_maps = vae_raw_output.latent_dist.sample()
        elif isinstance(vae_raw_output, (tuple, list)):
            vae_encoded_maps = vae_raw_output[0]
        else:
            vae_encoded_maps = vae_raw_output
        _, C_vae, H_vae, W_vae = vae_encoded_maps.shape

        # 2. teacher_model
        # camera: [fxfycxcy(4) | w2c_flat(16)]
        fxfycxcy = single_view_camera[..., :4].clone()
        w2c = single_view_camera[..., 4:].view(B, 4, 4)

        # # VAE feature map
        # scale_x = W_vae / W_in
        # scale_y = H_vae / H_in
        # fxfycxcy[..., 0] *= scale_x
        # fxfycxcy[..., 1] *= scale_y
        # fxfycxcy[..., 2] *= scale_x
        # fxfycxcy[..., 3] *= scale_y

        focal_in = fxfycxcy[..., :2]

        # 3. Geometric Projector UV +
        smlp_outputs = self.idol_decoder.deformer.forword_body_model(smpl_params)
        deformed_vertices = smlp_outputs.vertices
        faces = self.idol_decoder.deformer.body_model.faces_tensor

        intrinsics = single_view_camera[..., :4]
        with torch.autocast(device_type="cuda", enabled=False):
            projected_uv, visibility_mask = self.projector(
                features_view=vae_encoded_maps.float(),
                deformed_vertices=deformed_vertices.float(),
                cameras_w2c=w2c.float(),
                cameras_intrinsics=intrinsics.float()
            )
            projected_decoder_texture = None
            if self.decoder_projector is not None:
                projected_decoder_texture, _ = self.decoder_projector(
                    features_view=single_view_reshaped.float(),
                    deformed_vertices=deformed_vertices.float(),
                    cameras_w2c=w2c.float(),
                    cameras_intrinsics=intrinsics.float(),
                )

        # 4. VAE
        normal_maps = self._render_normal_maps(
            deformed_vertices, faces, w2c, focal_in, H_in, W_in
        )
        normal_maps_reshaped = normal_maps.reshape(B, 3, H_in, W_in)
        normal_raw_output = self.vae_encoder(normal_maps_reshaped)
        if hasattr(normal_raw_output, 'latent_dist'):
            normal_features = normal_raw_output.latent_dist.sample()
        elif isinstance(normal_raw_output, (tuple, list)):
            normal_features = normal_raw_output[0]
        else:
            normal_features = normal_raw_output

        # 5. DINO
        with torch.no_grad():
            dino_feature_dict = self.dino_encoder(origin_image)
        dino_context = dino_feature_dict['f_global']  # [B, 1024, 768]
        img_dino = torch.stack(dino_feature_dict['f_list']).permute(1, 0, 2, 3)

        # 6.
        vae_feature = vae_encoded_maps.reshape(B, -1, H_vae * W_vae).permute(0, 2, 1)
        normal_features_flat = normal_features.flatten(2).transpose(1, 2)

        # 10% classifier-free guidance
        if self.training:
            if torch.rand(1, device=self.device).item() < self.hparams.dino_condition_dropout_prob:
                dino_context = torch.zeros_like(dino_context)
                img_dino = torch.zeros_like(img_dino)
            if torch.rand(1, device=self.device).item() < self.hparams.vae_condition_dropout_prob:
                vae_feature = torch.zeros_like(vae_feature)
            if torch.rand(1, device=self.device).item() < self.hparams.normal_condition_dropout_prob:
                normal_features_flat = torch.zeros_like(normal_features_flat)

        # : [normal_feat(32) + vae_feat(32)] = 64 dim
        y_context = torch.cat([normal_features_flat, vae_feature], dim=2)
        y = y_context.unsqueeze(1)           # [B, 1, 1024, 64]
        mask = torch.ones(B, 1, H_vae * W_vae, device=self.device, dtype=torch.bool)
        if bool(getattr(self.hparams, "force_unconditional_condition", False)):
            y = torch.zeros_like(y)
        elif self.training and float(getattr(self.hparams, "cfg_train_uncond_prob", 0.0)) > 0:
            # True classifier-free guidance training: occasionally remove the
            # entire condition, so validation can use y_cond - y_uncond guidance.
            if torch.rand(1, device=self.device).item() < float(self.hparams.cfg_train_uncond_prob):
                y = torch.zeros_like(y)

        return y, mask, img_dino, projected_uv, visibility_mask, vae_encoded_maps, projected_decoder_texture

    # ==================================================================
    # Implementation note.
    # ==================================================================

    def _render_normal_maps(self, vertices, faces, w2c, focal, h, w):
        'Student UV inpaint diffusion model documentation.'
        B = vertices.shape[0]
        device = vertices.device

        # ()
        v0, v1, v2 = vertices[:, faces[:, 0]], vertices[:, faces[:, 1]], vertices[:, faces[:, 2]]
        face_normals_world = F.normalize(torch.cross(v1 - v0, v2 - v0, dim=2), dim=2)

        # Implementation note.
        R = w2c[:, :3, :3]
        face_normals_cam = torch.einsum('bij,bfj->bfi', R, face_normals_world)

        # Implementation note.
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            pix_to_face, _ = self.projector.mapper.mesh_renderer.render_fragments(
                vertices.float(),
                transform_matrix=w2c.float(),
                focal_length=focal.float()
            )

        # Implementation note.
        mask = pix_to_face >= 0
        safe_indices = pix_to_face.clone()
        safe_indices[~mask] = 0
        
        _, H_rend, W_rend, _ = pix_to_face.shape
        indices_expanded = safe_indices.long().view(B, H_rend * W_rend, 1).expand(-1, -1, 3)
        gathered = torch.gather(face_normals_cam, 1, indices_expanded)
        rendered = gathered.view(B, H_rend, W_rend, 3)
        rendered[~mask.squeeze(-1)] = 0.0

        rendered = rendered.permute(0, 3, 1, 2)
        
        # If rendering size differs from requested h, w, interpolate to match
        if H_rend != h or W_rend != w:
            rendered = F.interpolate(rendered, size=(h, w), mode="bilinear", align_corners=False)
            
        return rendered

    # ==================================================================
    # Implementation note.
    # ==================================================================

    def training_step(self, batch, batch_idx):
        try:
            B = batch['cond_imgs'].shape[0]

            # 1.
            all_cond_imgs = batch['cond_imgs'][:, 1:]
            all_cond_target_imgs = batch['cond_target_imgs'][:, 1:]
            all_origin_imgs = batch['cond_origin_imgs'][:, 1:]
            cond_intrinsics_input_all = batch.get('cond_intrinsics_input', batch['cond_intrinsics'])
            cond_intrinsics_target_all = batch.get('cond_intrinsics_target', cond_intrinsics_input_all)
            cond_intrinsics_input = cond_intrinsics_input_all[:, 1:]
            cond_intrinsics_target = cond_intrinsics_target_all[:, 1:]
            cond_poses = batch.get('cond_poses_w2c', batch['cond_poses'])[:, 1:]
            gt_code = batch.get('gt_uv_feature')
            saved_gt_uv_feature = gt_code

            B, N_views, H, W, C = all_cond_imgs.shape
            all_input_cameras = torch.cat([cond_intrinsics_input, cond_poses.reshape(B, N_views, -1)], dim=-1)
            all_target_cameras = torch.cat([cond_intrinsics_target, cond_poses.reshape(B, N_views, -1)], dim=-1)

            # Skip invalid cached GT features instead of poisoning the optimizer.
            if gt_code is not None and (torch.isnan(gt_code).any() or torch.isinf(gt_code).any()):
                main_print(f"[ERROR] GT code contains NaN/Inf; skipping batch {batch_idx}")
                return None

            # Randomly select one input view and several target views.
            all_indices = list(range(N_views))
            input_indices = random.sample(all_indices, 1)
            other_indices = [i for i in all_indices if i not in input_indices]
            target_indices = random.sample(other_indices, min(5, len(other_indices)))

            single_view_image = all_cond_imgs[:, input_indices[0]].to(self.device)
            target_images = torch.stack([all_cond_target_imgs[b, target_indices] for b in range(B)])
            single_view_camera = all_input_cameras[:, input_indices[0]].to(self.device)
            cameras_target = torch.stack([all_target_cameras[b, target_indices] for b in range(B)])
            origin_image = all_origin_imgs[:, input_indices[0]].to(self.device).permute(0, 3, 1, 2)
            smpl_params = batch['cond_smpl_param'].to(self.device)
            smpl_params_projector = self._perturb_smpl_params(smpl_params)
            single_view_camera_projector = self._perturb_camera(single_view_camera)
            domain_ids = batch.get('data_domain_id', None)
            if self._should_check_params():
                if not self._check_module_parameters_finite("diffusion_model", self.diffusion_model):
                    raise FloatingPointError(
                        "diffusion_model already contains NaN/Inf parameters. "
                        "Do not resume from this checkpoint; use an earlier clean checkpoint."
                    )

            # Build conditioning features from the selected input view.
            with torch.no_grad():
                y, mask, dino_feature, projected_uv, visibility_mask, vae_encoded_maps, projected_decoder_texture =\
                    self.get_control_features(single_view_image, single_view_camera_projector, smpl_params_projector, origin_image)

            projected_uv, visibility_mask = self._augment_projected_condition(projected_uv, visibility_mask)
            for name, tensor in (
                ("train/y_condition", y),
                ("train/projected_uv", projected_uv),
                ("train/visibility_mask", visibility_mask),
                ("train/projected_decoder_texture", projected_decoder_texture),
            ):
                if tensor is not None and not self._check_finite(name, tensor, batch_idx):
                    return None
            target_mode = str(self.hparams.student_target_mode).lower()
            render_only = target_mode in ("render_only", "no_teacher_render")
            if target_mode == "projected_uv":
                # Rebuttal ablation: remove teacher pseudo-GT and train against the
                # inverse-mapped UV condition itself. This is intentionally weaker,
                # but gives a clean "w/o teacher supervision" control.
                gt_code = projected_uv.detach()
            elif render_only:
                # Render-only ablation: do not use teacher pseudo-GT or diffusion
                # loss. This detached proxy only initializes the noisy trajectory;
                # gradients come from render-space image losses below.
                gt_code = projected_uv.detach()
            elif target_mode == "teacher_gt" and gt_code is None:
                raise ValueError(
                    "gt_uv_feature is missing. Set dataset.load_gt_uv=true for "
                    "student_target_mode='teacher_gt', or use student_target_mode='render_only'."
                )
            elif target_mode not in ("teacher_gt", "projected_uv", "render_only", "no_teacher_render"):
                raise ValueError(f"Unknown student_target_mode: {self.hparams.student_target_mode}")
            if not self._check_finite("train/gt_code_or_proxy", gt_code, batch_idx):
                return None

            # 4. Soft Confidence Map
            confidence = self.compute_confidence_map(visibility_mask, projected_uv)
            if not self._check_finite("train/confidence", confidence, batch_idx):
                self._tensor_debug_summary("train/visibility_mask", visibility_mask)
                self._tensor_debug_summary("train/projected_uv", projected_uv)
                return None

            # --- 5. Confidence-Weighted Flow Matching ---
            gt_latents = gt_code * self.scale_factor
            vae_latents = projected_uv * self.scale_factor
            if not self._check_finite("train/gt_latents", gt_latents, batch_idx):
                return None
            if not self._check_finite("train/vae_latents", vae_latents, batch_idx):
                return None

            x0 = gt_latents                              # GT latent
            pure_noise = torch.randn_like(x0)

            # High-confidence regions start from the projected VAE latent; others start from noise.
            x1_soft = confidence * vae_latents + (1 - confidence) * pure_noise

            t = torch.rand((B,), device=self.device)
            t_expand = t.view(B, 1, 1, 1)

            x_t = (1 - t_expand) * x0 + t_expand * x1_soft
            v_target = x1_soft - x0
            for name, tensor in (
                ("train/x1_soft", x1_soft),
                ("train/x_t", x_t),
                ("train/v_target", v_target),
            ):
                if not self._check_finite(name, tensor, batch_idx):
                    return None

            t_input = (t * self.train_diffusion.num_timesteps).long()
            model_pred = self._forward_diffusion(x_t, t_input, y, mask, batch_idx=batch_idx)
            if not self._check_finite("train/model_pred", model_pred, batch_idx):
                self._tensor_debug_summary("train/x_t", x_t)
                self._tensor_debug_summary("train/y_condition", y)
                self._check_module_parameters_finite("diffusion_model", self.diffusion_model)
                return None

            # Confidence-weighted loss
            loss_weight = 1.0 + (1.0 - confidence) * self.hparams.confidence_invisible_loss_boost
            if not self._check_finite("train/loss_weight", loss_weight, batch_idx):
                return None
            diffusion_loss = (F.mse_loss(model_pred, v_target, reduction='none') * loss_weight).mean()
            latent_highfreq_loss = torch.tensor(0.0, device=self.device)
            if self.hparams.lambda_latent_highfreq > 0:
                pred_hf = self._high_frequency_residual(model_pred)
                target_hf = self._high_frequency_residual(v_target)
                latent_highfreq_loss = (F.mse_loss(pred_hf, target_hf, reduction='none') * loss_weight).mean()
                diffusion_loss = diffusion_loss + self.hparams.lambda_latent_highfreq * latent_highfreq_loss
            if render_only:
                diffusion_loss = torch.tensor(0.0, device=self.device)
                latent_highfreq_loss = torch.tensor(0.0, device=self.device)
            if not self._check_finite("train/diffusion_loss", diffusion_loss, batch_idx):
                self._tensor_debug_summary("train/model_pred", model_pred)
                self._tensor_debug_summary("train/v_target", v_target)
                self._tensor_debug_summary("train/loss_weight", loss_weight)
                return None

            # Decode the predicted clean latent when image-space supervision is enabled.
            pred_clean_latent = (x_t - t_expand * model_pred) / self.scale_factor
            if not self._check_finite("train/pred_clean_latent", pred_clean_latent, batch_idx):
                return None

            # Enable image-space fine-tuning after the warm-up phase.
            if not self.decoder_finetuning_enabled and self.global_step > self.phase_switch_step:
                self.training_stage = "with_image_loss"
                self.decoder_finetuning_enabled = True
                main_print(f"\n--- Step {self.global_step}: switching to with_image_loss stage ---")
                for param in self.enhance.parameters():
                    param.requires_grad = True
                self.enhance.train()
                for param in self.neck_to_enhance_adapter.parameters():
                    param.requires_grad = True
                self.neck_to_enhance_adapter.train()
                if self.decoder_texture_fusion is not None and self.hparams.finetune_decoder_texture_fusion:
                    for param in self.decoder_texture_fusion.parameters():
                        param.requires_grad = True
                    self.decoder_texture_fusion.train()

            image_loss = torch.tensor(0.0, device=self.device)
            loss_dict = {}

            if self.training_stage == "with_image_loss" and self.hparams.image_loss_lambda > 0:
                image_loss, loss_dict = self._compute_image_loss(
                    pred_clean_latent, dino_feature, smpl_params,
                    origin_image, batch, cameras_target, target_images,
                    projected_decoder_texture if projected_decoder_texture is not None else projected_uv,
                    visibility_mask, len(target_indices),
                    [idx + 1 for idx in target_indices],
                    domain_ids=domain_ids,
                    prefix="train/"
                )
                if not self._check_finite("train/image_loss", image_loss, batch_idx):
                    return None

            # 7.
            if self.training_stage == "with_image_loss":
                if self.hparams.training_stage == "with_image_loss":
                    ramp = 1.0
                else:
                    ramp_steps = max(1, int(self.hparams.image_loss_ramp_steps))
                    ramp = min(1.0, max(0.0, (self.global_step - self.phase_switch_step) / ramp_steps))
                img_lambda = self.hparams.image_loss_lambda * ramp
                diff_floor = float(self.hparams.min_diffusion_loss_weight_with_image)
                diff_lambda = self.hparams.diffusion_loss_lambda * max(diff_floor, 1.0 - ramp)
            else:
                img_lambda = 0.0
                diff_lambda = self.hparams.diffusion_loss_lambda

            total_loss = diff_lambda * diffusion_loss + img_lambda * image_loss
            if not self._check_finite("train/total_loss", total_loss, batch_idx):
                main_print(
                    f"[NaNDebug] weights: diff_lambda={float(diff_lambda):.6g}, "
                    f"img_lambda={float(img_lambda):.6g}, stage={self.training_stage}, "
                    f"target_mode={target_mode}"
                )
                self._tensor_debug_summary("train/diffusion_loss", diffusion_loss)
                self._tensor_debug_summary("train/image_loss", image_loss)
                return None

            # 8.
            lr = self.optimizers().param_groups[0]['lr']
            self.log('train/total_loss', total_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=B)
            self.log('train/diffusion_loss', diffusion_loss, on_step=True, on_epoch=True, batch_size=B)
            self.log('train/latent_highfreq_loss', latent_highfreq_loss, on_step=True, on_epoch=True, batch_size=B)
            self.log('train/image_loss', image_loss, on_step=True, on_epoch=True, batch_size=B)
            self.log('train/lr', lr, on_step=True, batch_size=B)
            self.log('train/confidence_mean', confidence.mean(), on_step=True, batch_size=B)
            if loss_dict:
                self.log_dict(loss_dict, on_step=True, on_epoch=True, batch_size=B)

            # 9.
            if (self.global_step > 0 and self.global_step % self.vis_freq == 0
                    and self.trainer.global_rank == 0
                    and 'rendered_images' in dir()):
                pass  # _compute_image_loss

            if self.training_stage != "with_image_loss":
                self._maybe_log_diffusion_stage_images(
                    pred_clean_latent=pred_clean_latent,
                    saved_gt_uv_feature=saved_gt_uv_feature,
                    dino_feature=dino_feature,
                    smpl_params=smpl_params,
                    cameras_target=cameras_target,
                    target_images=target_images,
                    projected_uv=projected_decoder_texture if projected_decoder_texture is not None else projected_uv,
                    visibility_mask=visibility_mask,
                    batch_idx=batch_idx,
                    batch=batch,
                )

            return total_loss

        except Exception as e:
            main_print(f"[ERROR] Training step failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    # ==================================================================
    # Implementation note.
    # ==================================================================

    def _compute_image_loss(self, pred_latent, dino_feature, smpl_params,
                             origin_image, batch, cameras_target, target_images,
                             projected_uv, visibility_mask, num_target_views,
                             target_indices=None, domain_ids=None, prefix="train/"):
        'Student UV inpaint diffusion model documentation.'
        B = pred_latent.shape[0]
        smpl_params = smpl_params.to(self.device)

        # Enhance
        latent_seq = pred_latent.flatten(2).transpose(1, 2).reshape(B, 1024, 32)
        enhanced_raw = self.enhance(latent_seq, dino_feature)
        enhanced, enhance_scale, enhance_residual_abs = self._blend_enhance_features(
            latent_seq, enhanced_raw, is_train=True
        )
        code_for_decoder = self.idol_decoder.upsample_conv(enhanced.float())
        for name, tensor in (
            ("image_loss/pred_latent", pred_latent),
            ("image_loss/enhanced", enhanced),
            ("image_loss/code_for_decoder", code_for_decoder),
        ):
            if not self._check_finite(name, tensor):
                return torch.tensor(float("nan"), device=self.device), {}


        decoder_input = self._build_decoder_refiner_input(
            code_for_decoder, projected_uv, visibility_mask
        )
        refiner_output = self.idol_decoder.nerual_refiner(decoder_input)
        final_code_raw, refiner_scale, refiner_residual_abs = self._blend_refiner_code(
            decoder_input, refiner_output, is_train=True
        )
        final_code = self.code_activation(final_code_raw)
        for name, tensor in (
            ("image_loss/decoder_input", decoder_input),
            ("image_loss/refiner_output", refiner_output),
            ("image_loss/final_code", final_code),
        ):
            if not self._check_finite(name, tensor):
                return torch.tensor(float("nan"), device=self.device), {}

        # GT baseline ()
        with torch.no_grad():
            gt_code = self.code_activation(code_for_decoder)

        try:
            rendered_out = self.idol_decoder(
                final_code, smpl_params, cameras_target,
                num_target_views, return_loss=False
            )
            rendered_images = rendered_out['image']
            if not self._check_finite("image_loss/rendered_images", rendered_images):
                return torch.tensor(float("nan"), device=self.device), {}
            if not self._check_finite("image_loss/target_images", target_images):
                return torch.tensor(float("nan"), device=self.device), {}

            with torch.no_grad():
                gt_out = self.idol_decoder(
                    gt_code, smpl_params, cameras_target,
                    num_target_views, return_loss=False
                )

            raw_offsets = rendered_out.get('offset')
            head_masks = self._select_target_head_masks(batch, target_indices)
            image_loss, loss_dict = self._calculate_image_losses(
                rendered_images, target_images,
                raw_offsets, head_masks=head_masks, domain_ids=domain_ids, prefix=prefix
            )
            loss_dict[f'{prefix}enhance_scale'] = enhance_scale.detach()
            loss_dict[f'{prefix}enhance_residual_abs'] = enhance_residual_abs.detach()
            loss_dict[f'{prefix}refiner_scale'] = refiner_scale.detach()
            loss_dict[f'{prefix}refiner_residual_abs'] = refiner_residual_abs.detach()
            if not self._check_finite("image_loss/total", image_loss):
                return image_loss, loss_dict

            # Implementation note.
            if (self.global_step > 0 and self.global_step % self.vis_freq == 0
                    and self.trainer.global_rank == 0):
                try:
                    self._log_train_images(
                        rendered_images[0, 1:].detach(),
                        target_images[0, 1:].detach(),
                        gt_out['image'][0, 1:].detach()
                    )
                except Exception:
                    pass

            return image_loss, loss_dict

        except Exception as e:
            main_print(f"[WARNING] Image rendering failed: {e}")
            return torch.tensor(0.0, device=self.device), {}

    def _calculate_image_losses(self, rendered_img, target_img, raw_offsets, head_masks=None, domain_ids=None, prefix=""):
        'Student UV inpaint diffusion model documentation.'
        losses = {}
        total = torch.tensor(0.0, device=rendered_img.device)

        rendered = rearrange(rendered_img, 'b n h w c -> (b n) c h w').clamp(0, 1).float()
        target = rearrange(target_img, 'b n h w c -> (b n) c h w').clamp(0, 1).float()
        if not self._check_finite(f"{prefix}rendered_flat", rendered):
            return torch.tensor(float("nan"), device=rendered.device), losses
        if not self._check_finite(f"{prefix}target_flat", target):
            return torch.tensor(float("nan"), device=rendered.device), losses
        pixel_scale = self._domain_loss_scale(domain_ids, self.hparams.synthetic_pixel_loss_weight)
        perceptual_scale = self._domain_loss_scale(domain_ids, self.hparams.synthetic_perceptual_loss_weight)
        detail_scale = self._domain_loss_scale(domain_ids, self.hparams.synthetic_detail_loss_weight)
        regularization_scale = self._domain_loss_scale(domain_ids, self.hparams.synthetic_regularization_weight)
        for name, tensor in (
            (f"{prefix}pixel_scale", pixel_scale),
            (f"{prefix}perceptual_scale", perceptual_scale),
            (f"{prefix}detail_scale", detail_scale),
            (f"{prefix}regularization_scale", regularization_scale),
        ):
            if not self._check_finite(name, tensor):
                return torch.tensor(float("nan"), device=rendered.device), losses
        if domain_ids is not None:
            losses[f'{prefix}synthetic_ratio'] = domain_ids.to(self.device).float().mean().detach()

        # MSE
        loss_mse = F.mse_loss(rendered, target)
        if not self._check_finite(f"{prefix}mse", loss_mse):
            return torch.tensor(float("nan"), device=rendered.device), losses
        if self.hparams.lambda_mse > 0:
            total += self.hparams.lambda_mse * pixel_scale * loss_mse
        losses[f'{prefix}mse'] = loss_mse.detach()

        # L1
        if self.hparams.lambda_l1 > 0:
            loss_l1 = F.l1_loss(rendered, target)
            if not self._check_finite(f"{prefix}l1", loss_l1):
                return torch.tensor(float("nan"), device=rendered.device), losses
            total += self.hparams.lambda_l1 * pixel_scale * loss_l1
            losses[f'{prefix}l1'] = loss_l1.detach()

        # LPIPS
        if self.hparams.lambda_lpips > 0:
            try:
                self.lpips_metric.to(rendered.device)
                loss_lpips = self.lpips_metric(rendered, target)
                if not self._check_finite(f"{prefix}lpips", loss_lpips):
                    return torch.tensor(float("nan"), device=rendered.device), losses
                total += self.hparams.lambda_lpips * perceptual_scale * loss_lpips
                losses[f'{prefix}lpips'] = loss_lpips.detach()
            except Exception:
                pass

        if self.hparams.lambda_highfreq > 0:
            loss_highfreq = self._high_frequency_l1_loss(rendered, target)
            if not self._check_finite(f"{prefix}highfreq", loss_highfreq):
                return torch.tensor(float("nan"), device=rendered.device), losses
            total += self.hparams.lambda_highfreq * detail_scale * loss_highfreq
            losses[f'{prefix}highfreq'] = loss_highfreq.detach()

        head_mask = self._prepare_flat_mask(head_masks, rendered.shape[-2:])
        if head_mask is not None and head_mask.sum() > 0:
            if self.hparams.lambda_head_l1 > 0:
                denom = head_mask.sum() * rendered.shape[1] + 1e-6
                loss_head_l1 = ((rendered - target).abs() * head_mask).sum() / denom
                total += self.hparams.lambda_head_l1 * pixel_scale * loss_head_l1
                losses[f'{prefix}head_l1'] = loss_head_l1.detach()
            if self.hparams.lambda_head_highfreq > 0:
                loss_head_highfreq = self._high_frequency_l1_loss(rendered, target, head_mask)
                total += self.hparams.lambda_head_highfreq * detail_scale * loss_head_highfreq
                losses[f'{prefix}head_highfreq'] = loss_head_highfreq.detach()
            if self.hparams.lambda_head_lpips > 0:
                rendered_head, target_head = self._crop_masked_regions(
                    rendered, target, head_mask, self.hparams.head_crop_size
                )
                if rendered_head is not None:
                    try:
                        self.lpips_metric.to(rendered.device)
                        loss_head_lpips = self.lpips_metric(rendered_head, target_head).mean()
                        total += self.hparams.lambda_head_lpips * perceptual_scale * loss_head_lpips
                        losses[f'{prefix}head_lpips'] = loss_head_lpips.detach()
                    except Exception:
                        pass

        # SSIM
        if self.hparams.lambda_ssim > 0:
            try:
                self.ssim_metric.to(rendered.device)
                ssim_val = self.ssim_metric(rendered, target)
                total += self.hparams.lambda_ssim * pixel_scale * (1.0 - ssim_val)
                losses[f'{prefix}ssim'] = ssim_val.detach()
            except Exception:
                pass

        # Offset
        if self.hparams.lambda_offset > 0 and raw_offsets is not None:
            ofs = raw_offsets.reshape(-1, *raw_offsets.shape[2:])
            loss_ofs = torch.mean(ofs ** 2)
            if not self._check_finite(f"{prefix}offset", loss_ofs):
                return torch.tensor(float("nan"), device=rendered.device), losses
            total += self.hparams.lambda_offset * regularization_scale * loss_ofs
            losses[f'{prefix}offset'] = loss_ofs.detach()

        # PSNR
        psnr_metric = self.val_psnr if prefix.startswith("val/") else self.train_psnr
        psnr_metric.to(rendered.device)
        psnr = psnr_metric(rendered, target)
        losses[f'{prefix}psnr'] = psnr.detach()

        losses[f'{prefix}total_image_loss'] = total.detach() if isinstance(total, torch.Tensor) else torch.tensor(total)
        if not self._check_finite(f"{prefix}total_image_loss", total):
            return torch.tensor(float("nan"), device=rendered.device), losses
        return total, losses

    def _compute_uv_consistency_metrics(self, rendered_images, smpl_params, cameras):
        """
        Quantify cross-view consistency in canonical UV space.

        Multiple rendered views are inverse-mapped back to the same UV atlas.
        We then compare RGB values on overlapping visible UV pixels. This gives
        a direct metric for the paper claim that the avatar is 3D-consistent by
        construction instead of only view-by-view plausible.
        """
        if self.consistency_projector is None:
            return {}
        b, n, h, w, c = rendered_images.shape
        if n < 2 or c != 3:
            return {}

        max_pairs = int(getattr(self.hparams, "uv_consistency_max_pairs", 6))
        min_overlap = float(getattr(self.hparams, "uv_consistency_min_overlap", 0.01))
        smpl_params = smpl_params.to(rendered_images.device)
        cameras = cameras.to(rendered_images.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            smpl_outputs = self.idol_decoder.deformer.forword_body_model(smpl_params)
            vertices = smpl_outputs.vertices.float().repeat_interleave(n, dim=0)
            features = rendered_images.clamp(0, 1).permute(0, 1, 4, 2, 3).reshape(b * n, 3, h, w).float()
            cameras_flat = cameras.reshape(b * n, -1)
            intrinsics = cameras_flat[:, :4].float()
            w2c = cameras_flat[:, 4:].reshape(b * n, 4, 4).float()
            uv_rgb, uv_vis = self.consistency_projector(
                features_view=features,
                deformed_vertices=vertices,
                cameras_w2c=w2c,
                cameras_intrinsics=intrinsics,
            )

        if uv_vis.dim() == 3:
            uv_vis = uv_vis[:, None]
        elif uv_vis.dim() == 4 and uv_vis.shape[-1] == 1:
            uv_vis = uv_vis.permute(0, 3, 1, 2)
        uv_rgb = uv_rgb.reshape(b, n, 3, uv_rgb.shape[-2], uv_rgb.shape[-1])
        uv_vis = uv_vis.reshape(b, n, 1, uv_vis.shape[-2], uv_vis.shape[-1]).float()

        l1_values, mse_values, overlap_values = [], [], []
        pair_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                overlap = (uv_vis[:, i] * uv_vis[:, j]).clamp(0, 1)
                overlap_ratio = overlap.mean(dim=(1, 2, 3))
                valid = overlap_ratio > min_overlap
                if not valid.any():
                    continue
                diff = (uv_rgb[:, i] - uv_rgb[:, j]).abs()
                denom = overlap.sum(dim=(1, 2, 3)).clamp_min(1.0) * 3.0
                pair_l1 = (diff * overlap).sum(dim=(1, 2, 3)) / denom
                pair_mse = ((diff ** 2) * overlap).sum(dim=(1, 2, 3)) / denom
                l1_values.append(pair_l1[valid])
                mse_values.append(pair_mse[valid])
                overlap_values.append(overlap_ratio[valid])
                pair_count += 1
                if pair_count >= max_pairs:
                    break
            if pair_count >= max_pairs:
                break

        if not l1_values:
            return {}
        l1 = torch.cat(l1_values).mean()
        mse = torch.cat(mse_values).mean().clamp_min(1e-8)
        overlap = torch.cat(overlap_values).mean()
        psnr = -10.0 * torch.log10(mse)
        return {
            "val/uv_consistency_l1": l1.detach(),
            "val/uv_consistency_mse": mse.detach(),
            "val/uv_consistency_psnr": psnr.detach(),
            "val/uv_consistency_overlap": overlap.detach(),
        }

    # ==================================================================
    # Soft Blending Euler Sampler
    # ==================================================================

    def _get_val_target_indices(self, num_views):
        """Use the fixed validation view set used by the internal training code."""
        target_indices = [idx for idx in [0, 2, 4, 6, 8] if idx < num_views]
        if not target_indices:
            target_indices = [0]
        return target_indices

    def _save_high_psnr_images(self, rendered_img, target_img, batch, target_indices=None, prefix=""):
        """Save validation render/target pairs and the driving inputs for diagnosis."""
        if not self.logdir:
            return
        rendered_img = rendered_img.detach().cpu().clamp(0, 1)
        target_img = target_img.detach().cpu().clamp(0, 1)
        if rendered_img.shape[0] != 1:
            main_print("Warning: _save_high_psnr_images expects batch size 1. Skipping save.")
            return

        scene_id = "unknown_scene"
        scene_ids = batch.get("scene_id")
        if scene_ids is not None:
            scene_id_val = scene_ids[0]
            if isinstance(scene_id_val, torch.Tensor):
                scene_id = str(scene_id_val.item()) if scene_id_val.numel() == 1 else str(scene_id_val.tolist())
            else:
                scene_id = str(scene_id_val)
        elif "fname" in batch and batch["fname"]:
            scene_id = os.path.splitext(os.path.basename(batch["fname"][0]))[0]
        scene_id = scene_id.replace(os.sep, "_").replace("/", "_")

        save_dir = os.path.join(self.logdir, "high_psnr_scenes", f"{prefix}{scene_id}")
        os.makedirs(save_dir, exist_ok=True)

        num_views = rendered_img.shape[1]
        if target_indices is None:
            target_indices = list(range(num_views))
        with open(os.path.join(save_dir, "target_indices.txt"), "w", encoding="utf-8") as f:
            f.write(",".join(str(int(idx)) for idx in target_indices))

        for i in range(num_views):
            view_id = int(target_indices[i]) if i < len(target_indices) else i
            rendered_view_pil = Image.fromarray((rendered_img[0, i] * 255).byte().numpy())
            target_view_pil = Image.fromarray((target_img[0, i] * 255).byte().numpy())
            rendered_view_pil.save(os.path.join(save_dir, f"rendered_view_{view_id}.png"))
            target_view_pil.save(os.path.join(save_dir, f"target_view_{view_id}.png"))

        video_ref_img_paths = batch.get("video_ref_img_path")
        if video_ref_img_paths and video_ref_img_paths[0]:
            src_path = video_ref_img_paths[0]
            if os.path.exists(src_path):
                try:
                    shutil.copy(src_path, os.path.join(save_dir, "source_reference_image.png"))
                except Exception as e:
                    main_print(f"Could not copy reference image {src_path}: {e}")

        smpl_params = batch.get("cond_smpl_param")
        if smpl_params is not None:
            torch.save(smpl_params.detach().cpu().squeeze(0), os.path.join(save_dir, "smpl_params.pt"))

        cond_intrinsics = batch.get("cond_intrinsics_target", batch.get("cond_intrinsics"))
        cond_poses = batch.get("cond_poses_w2c", batch.get("cond_poses"))
        if cond_intrinsics is not None and cond_poses is not None:
            cond_intrinsics = cond_intrinsics.detach().cpu()
            cond_poses = cond_poses.detach().cpu()
            B_cam, N_total, _ = cond_intrinsics.shape
            valid_indices = [idx for idx in target_indices if idx < N_total]
            if valid_indices:
                all_cameras = torch.cat([cond_intrinsics, cond_poses.reshape(B_cam, N_total, -1)], dim=-1)
                cameras_target = torch.stack([all_cameras[b, valid_indices] for b in range(B_cam)])
                torch.save(cameras_target.squeeze(0), os.path.join(save_dir, "cameras.pt"))

        main_print(f"Saved validation rendered/target images for scene '{scene_id}' to {save_dir}")

    def validation_step(self, batch, batch_idx):
        try:
            self.eval()
            with torch.no_grad():
                B, N_views, H, W, C = batch['cond_imgs'].shape
                cond_intrinsics_input = batch.get('cond_intrinsics_input', batch['cond_intrinsics'])
                cond_intrinsics_target = batch.get('cond_intrinsics_target', cond_intrinsics_input)
                cond_poses = batch.get('cond_poses_w2c', batch['cond_poses'])
                all_input_cameras = torch.cat([cond_intrinsics_input, cond_poses.reshape(B, N_views, -1)], dim=-1)
                all_target_cameras = torch.cat([cond_intrinsics_target, cond_poses.reshape(B, N_views, -1)], dim=-1)
                smpl_params = batch['cond_smpl_param']

                # Implementation note.
                view_idx = 0
                single_view_image = batch['cond_imgs'][:, view_idx].to(self.device)
                single_view_camera = all_input_cameras[:, view_idx].to(self.device)
                origin_image = batch['cond_origin_imgs'][:, 0].to(self.device).permute(0, 3, 1, 2)

                start_time = time.time()

                # Implementation note.
                y, mask_cond, dino_feature, projected_uv, vis_mask, vae_encoded, projected_decoder_texture =\
                    self.get_control_features(single_view_image, single_view_camera, smpl_params, origin_image)

                # confidence map
                confidence = self.compute_confidence_map(vis_mask, projected_uv)

                # latent
                vae_latents = projected_uv * self.scale_factor
                    

                # Soft blending
                noise_init = torch.randn_like(vae_latents)
                x_curr = confidence * vae_latents + (1 - confidence) * noise_init

                # Euler ODE + soft blending
                num_steps = max(1, int(self.hparams.val_sampling_steps))
                dt = 1.0 / num_steps
                for i in range(num_steps):
                    t_value = 1.0 - i / num_steps
                    t_tensor = torch.full((B,), t_value, device=self.device)
                    t_input = (t_tensor * self.train_diffusion.num_timesteps).long()

                    v_pred = self._forward_diffusion(
                        x_curr,
                        t_input,
                        y,
                        mask_cond,
                        batch_idx=batch_idx,
                        cfg_scale=float(getattr(self.hparams, "val_cfg_scale", 1.0)),
                    )
                    x_denoised = x_curr - v_pred * dt

                    # soft blending t0
                    blend = confidence * t_value
                    known_at_t = vae_latents
                    x_curr = blend * known_at_t + (1 - blend) * x_denoised

                pred_latent = x_curr / self.scale_factor

                # Implementation note.
                target_indices = self._get_val_target_indices(N_views)
                num_target_views = len(target_indices)
                cameras_for_decoder = torch.stack(
                    [all_target_cameras[b, target_indices] for b in range(B)]
                ).to(self.device)
                latent_seq = pred_latent.flatten(2).transpose(1, 2).reshape(B, 1024, 32)
                enhanced_raw = self.enhance(latent_seq, dino_feature)
                enhanced, _, _ = self._blend_enhance_features(
                    latent_seq,
                    enhanced_raw,
                    is_train=False,
                )
                code_for_decoder = self.idol_decoder.upsample_conv(enhanced.float())

                decoder_input = self._build_decoder_refiner_input(
                    code_for_decoder,
                    projected_decoder_texture if projected_decoder_texture is not None else projected_uv,
                    vis_mask
                )

                refiner_output = self.idol_decoder.nerual_refiner(decoder_input)
                final_code_raw, _, _ = self._blend_refiner_code(
                    decoder_input,
                    refiner_output,
                    is_train=False,
                )
                final_code = self.code_activation(final_code_raw)

                rendered_out = self.idol_decoder(
                    final_code, smpl_params, cameras_for_decoder, num_target_views, return_loss=False
                )
                rendered_images = rendered_out['image']

                end_time = time.time()
                self.validation_inference_times.append(end_time - start_time)

                # Implementation note.
                target_images = torch.stack(
                    [batch['cond_target_imgs'][b, target_indices] for b in range(B)]
                ).to(self.device)
                val_target_indices = target_indices
                head_masks = self._select_target_head_masks(batch, val_target_indices)
                _, loss_dict = self._calculate_image_losses(
                    rendered_images, target_images, None, head_masks=head_masks,
                    domain_ids=batch.get('data_domain_id', None), prefix="val/"
                )
                self.log_dict(
                    loss_dict, on_step=False, on_epoch=True,
                    sync_dist=torch.distributed.is_available() and torch.distributed.is_initialized(),
                    batch_size=B,
                )
                consistency_dict = self._compute_uv_consistency_metrics(
                    rendered_images,
                    smpl_params,
                    cameras_for_decoder,
                )
                if consistency_dict:
                    self.log_dict(
                        consistency_dict, on_step=False, on_epoch=True,
                        sync_dist=torch.distributed.is_available() and torch.distributed.is_initialized(),
                        batch_size=B,
                    )

                # Implementation note.
                r_flat = rearrange(rendered_images, 'b n h w c -> (b n) c h w').clamp(0, 1).float()
                t_flat = rearrange(target_images, 'b n h w c -> (b n) c h w').clamp(0, 1).float()
                self.val_psnr.to(r_flat.device)
                self.ssim_metric.to(r_flat.device)
                self.lpips_metric.to(r_flat.device)

                ssim_val = self.ssim_metric(r_flat, t_flat)
                lpips_val = self.lpips_metric(r_flat, t_flat)
                self.val_ssim_scores.append(ssim_val.item())
                self.val_lpips_scores.append(lpips_val.item())

                if self.trainer.sanity_checking:
                    psnr_val = loss_dict.get('val/psnr', torch.tensor(0.0))
                    self.sanity_psnr_scores.append(psnr_val.item() if isinstance(psnr_val, torch.Tensor) else psnr_val)
                    self.sanity_ssim_scores.append(ssim_val.item())
                    self.sanity_lpips_scores.append(lpips_val.item())

                # 20 batch
                if self.trainer.global_rank == 0:
                    self._save_high_psnr_images(
                        rendered_images,
                        target_images,
                        batch,
                        target_indices=val_target_indices,
                        prefix=f"epoch{self.current_epoch}_batch{batch_idx}_",
                    )

                if batch_idx < 20 and self.trainer.global_rank == 0:
                    try:
                        # Raw (refiner)
                        no_refine = self.code_activation(code_for_decoder)
                        raw_out = self.idol_decoder(no_refine, smpl_params, cameras_for_decoder, num_target_views, return_loss=False)
                        self._log_val_images(
                            single_view_image.cpu(),
                            rendered_images[0].cpu(),
                            raw_out['image'][0].cpu(),
                            target_images[0].cpu(),
                            f"batch{batch_idx}"
                        )
                    except Exception:
                        pass

        except Exception as e:
            main_print(f"[ERROR] Validation failed: {e}")
            import traceback
            traceback.print_exc()

    # ==================================================================
    # Epoch
    # ==================================================================

    def on_sanity_check_start(self):
        for lst in [self.sanity_psnr_scores, self.sanity_ssim_scores,
                     self.sanity_lpips_scores, self.validation_inference_times]:
            lst.clear()

    def on_sanity_check_end(self):
        if self.sanity_psnr_scores:
            main_print("-" * 40)
            main_print('Sanity Check:')
            main_print(f"  PSNR:  {sum(self.sanity_psnr_scores)/len(self.sanity_psnr_scores):.4f}")
            main_print(f"  SSIM:  {sum(self.sanity_ssim_scores)/len(self.sanity_ssim_scores):.4f}")
            main_print(f"  LPIPS: {sum(self.sanity_lpips_scores)/len(self.sanity_lpips_scores):.4f}")
            main_print("-" * 40)
        for lst in [self.sanity_psnr_scores, self.sanity_ssim_scores,
                     self.sanity_lpips_scores, self.validation_inference_times]:
            lst.clear()

    def on_validation_epoch_end(self):
        try:
            avg_psnr = self.val_psnr.compute()
            avg_ssim = sum(self.val_ssim_scores) / max(len(self.val_ssim_scores), 1)
            avg_lpips = sum(self.val_lpips_scores) / max(len(self.val_lpips_scores), 1)

            if self.trainer.global_rank == 0:
                main_print(f"Epoch {self.current_epoch} validation:")
                main_print(f"  PSNR:  {avg_psnr.item():.4f}")
                main_print(f"  SSIM:  {avg_ssim:.4f}")
                main_print(f"  LPIPS: {avg_lpips:.4f}")
                if self.validation_inference_times:
                    avg_t = sum(self.validation_inference_times) / len(self.validation_inference_times)
                    main_print(f"  Inference time: {avg_t:.3f}s")

            sync_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
            self.log("val/psnr_epoch", avg_psnr, on_epoch=True, prog_bar=True, sync_dist=sync_dist)
            self.log("val/ssim_epoch", avg_ssim, on_epoch=True, prog_bar=True, sync_dist=sync_dist)
            self.log("val/lpips_epoch", avg_lpips, on_epoch=True, prog_bar=True, sync_dist=sync_dist)

        except Exception as e:
            main_print(f"Metric computation error: {e}")
        finally:
            self.val_psnr.reset()
            self.val_ssim_scores.clear()
            self.val_lpips_scores.clear()
            self.validation_inference_times.clear()

        # FID
        if self.global_rank == 0:
            try:
                fid = self.fid_metric.compute()
                self.log("val/fid", fid, on_epoch=True, prog_bar=True)
            except Exception:
                pass
            finally:
                self.fid_metric.reset()

    def on_train_epoch_end(self):
        self.train_psnr.reset()

    # ==================================================================
    # Implementation note.
    # ==================================================================

    def _log_train_images(self, rendered_views, target_views, gt_views, suffix="train"):
        'Student UV inpaint diffusion model documentation.'
        if not (self.logger and self.logdir):
            return
        try:
            rendered = rendered_views.clamp(0, 1).permute(0, 3, 1, 2)
            target = target_views.clamp(0, 1).permute(0, 3, 1, 2)
            gt = gt_views.clamp(0, 1).permute(0, 3, 1, 2)

            n = min(4, rendered.shape[0])
            grid_r = torchvision.utils.make_grid(rendered[:n], nrow=n)
            grid_t = torchvision.utils.make_grid(target[:n], nrow=n)
            grid_g = torchvision.utils.make_grid(gt[:n], nrow=n)
            combined = torch.cat([grid_t, grid_r, grid_g], dim=-2)

            path = os.path.join(self.logdir, 'train_vis', f'{suffix}_step_{self.global_step:08d}.png')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torchvision.utils.save_image(combined, path)
        except Exception as e:
            main_print(f"Training image save failed: {e}")

    def _log_val_images(self, input_img, rendered_views, raw_views,
                         target_views, suffix=""):
        'Student UV inpaint diffusion model documentation.'
        try:
            save_dir = os.path.join(self.logdir, "val_images", f"epoch_{self.current_epoch}")
            os.makedirs(save_dir, exist_ok=True)

            target = target_views.clamp(0, 1).permute(0, 3, 1, 2)
            rendered = rendered_views.clamp(0, 1).permute(0, 3, 1, 2)
            raw = raw_views.clamp(0, 1).permute(0, 3, 1, 2)

            blank = torch.ones_like(target[0:1])
            row_t = torch.cat([blank, target], dim=0)
            row_r = torch.cat([blank, rendered], dim=0)
            row_w = torch.cat([blank, raw], dim=0)
            all_imgs = torch.cat([row_t, row_r, row_w], dim=0)
            all_imgs = all_imgs.clamp(0, 1)

            torchvision.utils.save_image(
                all_imgs,
                os.path.join(save_dir, f"cmp_{suffix}_step{self.global_step}.png"),
                nrow=target.shape[0] + 1
            )
        except Exception as e:
            main_print(f"Validation image save failed: {e}")

    # ==================================================================
    # Implementation note.
    # ==================================================================

    def configure_optimizers(self):
        base_lr = self.hparams.optimizer_config.get('lr', 1e-5)

        diffusion_params = []
        for name, param in self.named_parameters():
            if name.startswith('diffusion_model') and param.requires_grad:
                diffusion_params.append(param)
        enhance_params = [
            p for module in (self.enhance, self.neck_to_enhance_adapter)
            for p in module.parameters()
            if p.requires_grad
        ]
        fusion_params = [
            p for p in self.decoder_texture_fusion.parameters() if p.requires_grad
        ] if self.decoder_texture_fusion is not None else []

        param_groups = []
        if diffusion_params:
            diffusion_lr = getattr(self.hparams, "diffusion_lr", None) or base_lr
            param_groups.append({'params': diffusion_params, 'lr': diffusion_lr})
        if enhance_params and self.hparams.image_loss_lambda > 0:
            param_groups.append({'params': enhance_params, 'lr': self.hparams.enhance_lr or base_lr * 0.1})
        if fusion_params and self.hparams.image_loss_lambda > 0:
            fusion_lr = self.hparams.decoder_texture_fusion_lr or base_lr * 0.1
            param_groups.append({'params': fusion_params, 'lr': fusion_lr})
        if not param_groups:
            raise RuntimeError("No trainable parameter groups were configured.")

        main_print(
            f"Full fine-tune optimizer groups: diffusion={len(diffusion_params)}, "
            f"enhance={len(enhance_params)}, texture_fusion={len(fusion_params)}"
        )

        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.hparams.optimizer_config.get('weight_decay', 0.001),
            eps=self.hparams.optimizer_config.get('eps', 1e-6),
            betas=self.hparams.optimizer_config.get('betas', [0.9, 0.999])
        )

        def lr_lambda(step):
            if step < self.warmup_steps:
                return step / self.warmup_steps
            return 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step', 'frequency': 1}
        }

    # ==================================================================
    # Checkpoint
    # ==================================================================

    def on_load_checkpoint(self, checkpoint):
        """Keep teacher/getuv modules anchored to getuv_pretrained_path when resuming a student ckpt."""
        if not bool(getattr(self.hparams, "protect_teacher_modules_from_diffusion_ckpt", True)):
            return
        if not getattr(self.hparams, "getuv_pretrained_path", None):
            return
        sd = checkpoint.get("state_dict", {})
        protected_prefixes = (
            "dino_encoder.",
            "vae_encoder.",
            "projector.",
            "decoder_projector.",
            "consistency_projector.",
            "enhance.",
            "neck_to_enhance_adapter.",
            "idol_decoder.",
            "decoder_texture_fusion.",
            "code_activation.",
        )
        keys_to_remove = [k for k in sd if k.startswith(protected_prefixes)]
        for k in keys_to_remove:
            del sd[k]
        if keys_to_remove:
            main_print(
                f"Protected teacher modules on resume: removed {len(keys_to_remove)} "
                "teacher/enhance/decoder keys from student checkpoint."
            )

    def on_save_checkpoint(self, checkpoint):
        """Drop frozen DINO backbone tensors from student checkpoints."""
        sd = checkpoint['state_dict']
        keys_to_remove = [k for k in sd if k.startswith("dino_encoder.dino_model.")]
        if keys_to_remove and self.trainer.global_rank == 0:
            main_print(f"Removed {len(keys_to_remove)} DINO backbone tensors from checkpoint.")
        for k in keys_to_remove:
            del sd[k]


# ===================================================================
# Callbacks
# ===================================================================

class SetupCallback(Callback):
    def __init__(self, resume, logdir, ckptdir, cfgdir, config):
        super().__init__()
        self.resume = resume
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config

    @rank_zero_only
    def on_fit_start(self, trainer, pl_module):
        os.makedirs(self.logdir, exist_ok=True)
        os.makedirs(self.ckptdir, exist_ok=True)
        os.makedirs(self.cfgdir, exist_ok=True)
        OmegaConf.save(self.config, os.path.join(self.cfgdir, "config.yaml"))


class CodeSnapshot(Callback):
    def __init__(self, savedir):
        super().__init__()
        self.savedir = savedir

    @rank_zero_only
    def on_fit_start(self, trainer, pl_module):
        try:
            import glob
            os.makedirs(self.savedir, exist_ok=True)
            for pattern in ['*.py', '*.yaml', 'lib/**/*.py']:
                for f in glob.glob(pattern, recursive=True):
                    if '__pycache__' not in f and '.pyc' not in f:
                        dest = os.path.join(self.savedir, os.path.dirname(f))
                        os.makedirs(dest, exist_ok=True)
                        shutil.copy2(f, dest)
            main_print(f"Code snapshot saved to: {self.savedir}")
        except Exception as e:
            main_print(f"Code snapshot failed: {e}")


# ===================================================================
# Implementation note.
# ===================================================================

if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    parser = get_parser()
    opt, _ = parser.parse_known_args()

    if not os.path.exists(opt.base):
        raise FileNotFoundError(f"Config file not found: {opt.base}")

    exp_name = f"-{opt.name}" if opt.name else ""
    model_name = "student_inpaint_model"
    logdir = os.path.join(opt.logdir, f"{model_name}{exp_name}")

    config = OmegaConf.load(opt.base)
    lightning_config = config.get("lightning", OmegaConf.create())
    trainer_config = lightning_config.get("trainer", OmegaConf.create())

    if opt.is_debug:
        trainer_config['fast_dev_run'] = True
        trainer_config['limit_train_batches'] = 2
        trainer_config['limit_val_batches'] = 2
        main_print("Debug mode enabled.")

    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    codedir = os.path.join(logdir, "code")
    seed_everything(opt.seed, workers=True)

    devices = [int(g) for g in opt.gpus.strip(",").split(',')]
    trainer_config['devices'] = devices
    trainer_config['num_nodes'] = opt.num_nodes
    find_unused_parameters = bool(trainer_config.pop("find_unused_parameters", False))
    config.model.params.logdir = logdir

    model = DiGSStudentInpaintModel(**config.model.params)

    # Logger
    logger_name = f"{model_name}{exp_name}"
    log_params = {'save_dir': opt.logdir, 'name': logger_name}

    # Checkpoint
    default_ckpt = {
        "dirpath": ckptdir, "verbose": True, "save_last": True,
        "every_n_train_steps": 400, "save_top_k": -1, "save_weights_only": True,
    }
    ckpt_cfg = lightning_config.get("modelcheckpoint", OmegaConf.create())
    ckpt_cfg = OmegaConf.merge(default_ckpt, ckpt_cfg.get("params", {}))

    callbacks = [
        SetupCallback(opt.resume, logdir, ckptdir, cfgdir, config),
        ModelCheckpoint(**ckpt_cfg),
        LearningRateMonitor(logging_interval="step"),
        CodeSnapshot(codedir),
    ]

    trainer = Trainer(
        **trainer_config,
        logger=[pl_loggers.TensorBoardLogger(**log_params), pl_loggers.CSVLogger(**log_params)],
        callbacks=callbacks,
        strategy=DDPStrategy(find_unused_parameters=find_unused_parameters),
    )
    trainer.logdir = logdir

    data = instantiate_from_config(config.dataset)

    main_print("Starting training...")
    ckpt_path = opt.resume if opt.resume and os.path.exists(opt.resume) else None
    if ckpt_path:
        main_print(f"Resuming from checkpoint: {ckpt_path}")

    try:
        trainer.fit(model, data, ckpt_path=ckpt_path)
        main_print("Training complete.")
    except Exception as e:
        main_print(f"Training error: {e}")
        import traceback
        traceback.print_exc()
