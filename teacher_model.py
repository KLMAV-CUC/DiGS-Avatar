"""
This script is designed to generate ground truth "uvcodes" for a subsequent diffusion model.
It implements a multi-view to single-representation pipeline.

Core Logic:
1.  Multi-View Input: The model accepts multiple views of a person.
2.  VAE Encoding: Each view is passed through a pretrained VAE Encoder (from VQVAEmodels) to extract latent features.
3.  Feature Fusion: The latent feature maps from all views are fused into a single map by averaging them. This creates a canonical representation.
4.  Neck Processing: The single, fused feature map is processed by a Transformer-based Neck module to refine the features.
5.  IDOL Decoding: The refined features are passed to a pretrained IDOL Decoder to render the final image (e.g., UV map).
6.  Training: The entire pipeline is trained end-to-end by comparing the rendered output with the target (ground truth) images, using reconstruction losses like MSE, LPIPS, etc.
"""

import os, sys
import shutil
import subprocess
import argparse
import math
import warnings
from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import Callback, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.strategies import DDPStrategy
import shutil 
import random 
import torch
import torchvision
from torch.nn import functional as F
from einops import rearrange
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure
from torchmetrics.image.psnr import PeakSignalNoiseRatio
from torchmetrics.image.fid import FrechetInceptionDistance
from PIL import Image
# --- Custom Imports ---
from lib.utils.train_util import main_print, instantiate_from_config
from lib.models.decoders.vit_head_patch import VitHead
from lib.models.decoders.styleunet import StyleUNet

from lib.models.decoders.uvmaps_decoder import UVNDecoder_gender
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as TorchMetricsLPIPS
from lib.models.transformer_sa.neck import MultiViewFusionNeck
from lib.ops.activation import TruncExp
import torch.nn as nn
from lib.models.projectors_single import GeometricProjector, DINO_Enocder
import cv2 
import numpy as np 
import matplotlib.pyplot as plt 
from diffusers import AutoencoderDC 
import time
import os
# Keep pretrained model caches local to the repository by default. Users can
# override this with TORCH_HOME when they want to share a global cache.
os.environ.setdefault("TORCH_HOME", os.path.join(os.getcwd(), "pretrained", "torch"))

warnings.filterwarnings("ignore", category=FutureWarning)

def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool): return v
        if v.lower() in ("yes", "true", "t", "y", "1"): return True
        elif v.lower() in ("no", "false", "f", "n", "0"): return False
        else: raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument("-r", "--resume", type=str, default=None, help="resume from checkpoint")
    parser.add_argument("-b", "--base", type=str, default="configs/teacher.yaml", help="path to base configs")
    parser.add_argument("-n", "--name", type=str, default="", help="experiment name suffix")
    parser.add_argument("--num_nodes", type=int, default=1, help="number of nodes to use")
    parser.add_argument("--gpus", type=str, default="0,", help="gpu ids to use")
    parser.add_argument("-s", "--seed", type=int, default=42, help="seed for seed_everything")
    parser.add_argument("-l", "--logdir", type=str, default="logs", help="directory for logging data")
    parser.add_argument("--is_debug", action="store_true", help="debug mode")
    return parser

def compute_rays(c2w, fxfycxcy, h, w, device="cuda"):
    b, v = c2w.size()[:2]
    c2w = c2w.reshape(b * v, 4, 4)
    fxfycxcy_flat = fxfycxcy.reshape(b * v, 4)

    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    y, x = y.float(), x.float()
    
    x_cam = (x - fxfycxcy_flat[:, 2:3, None, None]) / fxfycxcy_flat[:, 0:1, None, None]
    y_cam = (y - fxfycxcy_flat[:, 3:4, None, None]) / fxfycxcy_flat[:, 1:2, None, None]
    z_cam = torch.ones_like(x_cam)

    # (b*v, 3, h, w)
    ray_d_cam = torch.stack([x_cam, y_cam, z_cam], dim=1)
    
    # (b*v, h*w, 3)
    ray_d_flat = ray_d_cam.flatten(2).transpose(1, 2).contiguous()
    
    # (b*v, h*w, 3)
    ray_d_world = torch.bmm(ray_d_flat, c2w[:, :3, :3].transpose(1, 2)).contiguous()
    ray_d_world = F.normalize(ray_d_world, p=2, dim=2)
    
    # (b*v, h*w, 3)
    ray_o_world = c2w[:, :3, 3][:, None, :].expand_as(ray_d_world)

    ray_o = rearrange(ray_o_world, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w).contiguous()
    ray_d = rearrange(ray_d_world, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w).contiguous()

    return ray_o, ray_d

def get_plucker_coordinates(ray_o, ray_d):
    o_cross_d = torch.cross(ray_o, ray_d, dim=2)
    return torch.cat([o_cross_d, ray_d], dim=2) # (B, N, 6, H, W)


# --- Lightning Module Definition ---
class DiGSTeacherModel(pl.LightningModule):
    def __init__(
        self,
        dino_encoder_config,
        vae_encoder_config, 
        neck_config,            
        idol_decoder_config,
        enhance_config,

        vae_ckpt_path=None,    # Checkpoint for Neck, Decoder, and potentially VAE
        dino_encoder_ckpt_path=None, # Checkpoint for DINO Encoder
        
        loss_config=None,
        optimizer_config=None,
        scheduler_config=None,
        logdir=None,
        vis_freq=500,
        init_iter=500,

        finetune_dino_encoder: bool = True, 
        dino_encoder_lr: float = 1e-5,      

        finetune_vae_encoder: bool = True,
        vae_encoder_lr: float = 1e-5, 
        
        finetune_neck: bool = True,          
        neck_lr: float = 5e-5,             

        finetune_idol_decoder: bool = True, 
        idol_decoder_lr: float = 5e-5,

        finetune_enhance: bool = True,        
        enhance_lr: float = 5e-5,            

        finetune_idol_vithead: bool = None,
        idol_vithead_lr: float = None,

        finetune_idol_refiner: bool = None,
        idol_refiner_lr: float = None,

        use_projected_texture: bool = True,
        finetune_decoder_texture_fusion: bool = True,
        decoder_texture_fusion_lr: float = None,
        use_enhance_residual_blend: bool = True,
        enhance_residual_scale: float = 0.35,
        enhance_bypass_prob: float = 0.25,
        use_refiner_residual_blend: bool = True,
        refiner_residual_scale: float = 0.35,
        refiner_bypass_prob: float = 0.20,
        log_teacher_dependency_stats: bool = True,
        use_smpl_condition_token: bool = False,
        use_smpl_calibration: bool = False,
        smpl_param_dim: int = 189,
        smpl_condition_dim: int = 256,
        smpl_calibration_hidden_dim: int = 512,
        smpl_calibration_lr: float = 1e-5,
        smpl_calibration_start_step: int = 5000,
        smpl_calibration_ramp_steps: int = 10000,
        smpl_calibration_loss_weight: float = 0.05,
        smpl_delta_reg_weight: float = 0.10,
        smpl_delta_max_scale: float = 0.03,
        smpl_delta_max_transl: float = 0.03,
        smpl_delta_max_orient: float = 0.08,
        smpl_delta_max_pose: float = 0.08,
        smpl_delta_max_betas: float = 0.03,
        smpl_delta_max_hands: float = 0.04,
        smpl_delta_max_face: float = 0.03,
        finetune_idol_decoder_vithead: bool = False,
        idol_decoder_vithead_lr: float = 5e-5,
        val_perceptual_metric_interval: int = 5,
        val_debug_every_n_batches: int = 10,
        empty_cache_after_validation: bool = True,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters() # Implementation note.
        self._normalize_decoder_hparams()


        # 1. Encoder 
        main_print("Initializing Dino Encoder...")
        
        self.dino_encoder=DINO_Enocder(**self.hparams.dino_encoder_config)
        if not self.hparams.finetune_dino_encoder:
            main_print("DINO Encoder's conv layers will be FROZEN.")
            for param in self.dino_encoder.parameters():
                param.requires_grad = False
            self.dino_encoder.eval()
        else:
            main_print(f"DINO Encoder's conv layers will be TRAINED with LR: {self.hparams.dino_encoder_lr}.")

        # 1. VAE Encoder (from AutoencoderDC)
        main_print("Initializing VAE Encoder (AutoencoderDC)...")
        self.vae_encoder = AutoencoderDC.from_pretrained(
            self.hparams.vae_encoder_config.vae_pretrained
        ).encoder
        main_print("Freezing the entire AutoencoderDC Encoder first.")
        for param in self.vae_encoder.parameters():
            param.requires_grad = False
        self.vae_encoder.eval()

        # CNN Adaptor
        # AutoencoderDC default output channel is usually 16 or depending on latents
        # However, looking at diffusers, the output channel of standard AutoencoderDC encoder is 16.
        # We process whatever it outputs -> finetune_out_channels
        self.vae_adaptor = nn.Sequential(
            nn.Conv2d(32, self.hparams.vae_encoder_config.finetune_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.hparams.vae_encoder_config.finetune_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.hparams.vae_encoder_config.finetune_out_channels, self.hparams.vae_encoder_config.finetune_out_channels, kernel_size=1)
        )
        
        if self.hparams.finetune_vae_encoder:
            main_print(f"VAE Adaptor will be TRAINED with LR: {self.hparams.vae_encoder_lr}.")
            for param in self.vae_adaptor.parameters():
                param.requires_grad = True
        else:
            main_print("VAE Adaptor will be FROZEN.")
            for param in self.vae_adaptor.parameters():
                param.requires_grad = False
            self.vae_adaptor.eval()
    
        # 2. Neck (MODIFIED: Instantiate new MultiViewFusionNeck)
        main_print("Initializing Neck (MultiViewFusionNeck)...")
        # Ensure Neck's input dim matches VAE's output dim
        # if self.hparams.neck_config.params.embed_dim != self.hparams.vae_encoder_config.z_channels:
        #     main_print(f"WARNING: Overriding neck_config.params.embed_dim from {self.hparams.neck_config.params.embed_dim} to {self.hparams.vae_encoder_config.z_channels} to match VAE output.")
        #     self.hparams.neck_config.params.embed_dim = self.hparams.vae_encoder_config.z_channels + 6 # +6 for Plucker coordinates

        self.neck = instantiate_from_config(self.hparams.neck_config)
        self.num_queries_neck = self.hparams.neck_config.params.get("num_queries")
        self.h_neck = self.w_neck = int(math.sqrt(self.num_queries_neck))
        if self.h_neck * self.w_neck != self.num_queries_neck:
            raise ValueError(f"num_queries ({self.num_queries_neck}) is not a perfect square.")
        main_print(f"Neck initialized. Expected num_queries: {self.num_queries_neck} -> {self.h_neck}x{self.w_neck}")

        self.enhance = instantiate_from_config(self.hparams.enhance_config)
        self.enhance_out_channels = int(self.hparams.enhance_config.params.get("out_channels", 512))
        enhance_stage_resolutions = self.hparams.enhance_config.params.get("stage_resolutions", [self.h_neck])
        self.enhance_output_size = int(enhance_stage_resolutions[-1])
        neck_final_dim = int(self.hparams.neck_config.params.get("final_output_dim", 32))
        dino_feature_dim = int(self.hparams.enhance_config.params.get("d_app", 768))
        self.neck_to_enhance_adapter = nn.Conv2d(neck_final_dim, self.enhance_out_channels, kernel_size=1)
        self._init_neck_to_enhance_adapter()
        self.smpl_param_dim = int(self.hparams.smpl_param_dim)
        self.smpl_param_encoder = nn.Sequential(
            nn.LayerNorm(self.smpl_param_dim),
            nn.Linear(self.smpl_param_dim, int(self.hparams.smpl_condition_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(self.hparams.smpl_condition_dim), int(self.hparams.smpl_condition_dim)),
        )
        self.smpl_token_proj = nn.Sequential(
            nn.LayerNorm(self.smpl_param_dim),
            nn.Linear(self.smpl_param_dim, dino_feature_dim),
        )
        self.smpl_calibration_head = nn.Sequential(
            nn.LayerNorm(neck_final_dim + dino_feature_dim + int(self.hparams.smpl_condition_dim)),
            nn.Linear(neck_final_dim + dino_feature_dim + int(self.hparams.smpl_condition_dim), int(self.hparams.smpl_calibration_hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(self.hparams.smpl_calibration_hidden_dim), int(self.hparams.smpl_calibration_hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(self.hparams.smpl_calibration_hidden_dim), self.smpl_param_dim),
        )
        nn.init.zeros_(self.smpl_calibration_head[-1].weight)
        nn.init.zeros_(self.smpl_calibration_head[-1].bias)

        # 3. IDOL Decoder
        if not hasattr(self.hparams.idol_decoder_config, 'params'):
            raise ValueError("idol_decoder_config in YAML must have a 'params' sub-dictionary.")
        
        # Critical: Align VitHead's in_channels and num_patches with Neck's output
        vithead_in_channels_expected = self.hparams.neck_config.params.output_embed_dim
        vithead_num_patches_expected = self.num_queries_neck 

        # if self.hparams.idol_decoder_config.params.reshape_type == 'VitHead':
        #     if self.hparams.idol_decoder_config.params.vithead_param.in_channels != vithead_in_channels_expected:
        #         main_print(f"WARNING: Overriding idol_decoder_config.params.vithead_param.in_channels from {self.hparams.idol_decoder_config.params.vithead_param.in_channels} to {vithead_in_channels_expected} to match neck output C.")
        #         self.hparams.idol_decoder_config.params.vithead_param.in_channels = vithead_in_channels_expected
            
        #     if self.hparams.idol_decoder_config.params.vithead_param.num_patches != vithead_num_patches_expected:
        #          main_print(f"WARNING: Overriding idol_decoder_config.params.vithead_param.num_patches from {self.hparams.idol_decoder_config.params.vithead_param.num_patches} to {vithead_num_patches_expected} to match neck output spatial resolution.")
        #          self.hparams.idol_decoder_config.params.vithead_param.num_patches = vithead_num_patches_expected
        
        self.idol_decoder = UVNDecoder_gender(**self.hparams.idol_decoder_config.params)

        refiner_in_dim = int(self.hparams.idol_decoder_config.params.refiner_param.in_dim)
        self.decoder_texture_fusion = None
        if self.hparams.use_projected_texture:
            self.decoder_texture_fusion = nn.Sequential(
                nn.Conv2d(refiner_in_dim + 4, refiner_in_dim, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(refiner_in_dim, refiner_in_dim, kernel_size=1),
            )
            # Start as an exact no-op so old decoder/refiner checkpoints remain stable.
            nn.init.zeros_(self.decoder_texture_fusion[-1].weight)
            nn.init.zeros_(self.decoder_texture_fusion[-1].bias)

        # if code_activation['type'] == 'tanh':
        self.code_activation = torch.nn.Tanh()
        # else:
        # self.code_activation = TruncExp() #build_module(code_activation)
        # self.upsample = nn.Sequential(
        #     nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False))

        projector_smpl = self.idol_decoder.deformer.body_model
         # 2.: Geometric Projector
        main_print("Initializing Geometric Projector...")
        self.projector = GeometricProjector(
            smpl_model=projector_smpl,
            **self.hparams.projector_config.params)

        # Load all pretrained weights from the single checkpoint path
        self._load_pretrained_weights(self.hparams.vae_ckpt_path, self.hparams.dino_encoder_ckpt_path)

        # Set training status for Neck
        if self.hparams.finetune_neck:
            main_print(f"Neck will be fine-tuned with LR: {self.hparams.neck_lr}.")
            for param in self.neck.parameters():
                param.requires_grad = True
            for param in self.neck_to_enhance_adapter.parameters():
                param.requires_grad = True
        else:
            main_print("Neck is FROZEN.")
            for param in self.neck.parameters():
                param.requires_grad = False
            for param in self.neck_to_enhance_adapter.parameters():
                param.requires_grad = False
            self.neck.eval()
            self.neck_to_enhance_adapter.eval()

        self._apply_decoder_trainable_state(verbose=True)
        # Set training status for Enhance   
        if self.hparams.finetune_enhance:
            main_print(f"Enhance will be fine-tuned with LR: {self.hparams.enhance_lr}.")
            for param in self.enhance.parameters():
                param.requires_grad = True
        else:
            main_print("Enhance is FROZEN.")
            for param in self.enhance.parameters():
                param.requires_grad = False
            self.enhance.eval()
        smpl_condition_trainable = bool(self.hparams.use_smpl_condition_token)
        smpl_calibration_trainable = bool(self.hparams.use_smpl_calibration)
        smpl_module_states = (
            (self.smpl_param_encoder, smpl_calibration_trainable),
            (self.smpl_token_proj, smpl_condition_trainable),
            (self.smpl_calibration_head, smpl_calibration_trainable),
        )
        for module, is_trainable in smpl_module_states:
            for param in module.parameters():
                param.requires_grad = is_trainable
            module.train(is_trainable)
        main_print(
            f"SMPL condition token trainable: {smpl_condition_trainable}, "
            f"calibration head trainable: {smpl_calibration_trainable}, "
            f"LR: {self.hparams.smpl_calibration_lr}"
        )
        
        # 4. (Quantizer and Adapter losses are removed)
        self.loss_config = loss_config if loss_config else {}
        self.lambda_mse = self.loss_config.get('lambda_mse', 1.0)
        self.lambda_lpips = self.loss_config.get('lambda_lpips', 0.5)
        self.lambda_l1 = self.loss_config.get('lambda_l1', 0.0)
        self.lambda_ssim = self.loss_config.get('lambda_ssim', 0.0)
        self.lambda_offset = self.loss_config.get('lambda_offset', 0.0)
        self.lambda_scale = self.loss_config.get('lambda_scale', 0.0)
        self.lambda_sigma = self.loss_config.get('lambda_sigma', 0.0)
        self.synthetic_pixel_loss_weight = self.loss_config.get('synthetic_pixel_loss_weight', 0.2)
        self.synthetic_perceptual_loss_weight = self.loss_config.get('synthetic_perceptual_loss_weight', 0.5)
        self.synthetic_detail_loss_weight = self.loss_config.get('synthetic_detail_loss_weight', 0.5)
        self.synthetic_regularization_weight = self.loss_config.get('synthetic_regularization_weight', 0.5)
        self.lambda_grad = self.loss_config.get('lambda_grad', 0.0)
        self.lambda_highfreq = self.loss_config.get('lambda_highfreq', 0.0)
        self.lambda_face_l1 = self.loss_config.get('lambda_face_l1', 0.0)
        self.lambda_face_grad = self.loss_config.get('lambda_face_grad', 0.0)
        self.lambda_face_highfreq = self.loss_config.get('lambda_face_highfreq', 0.0)
        self.lambda_hand_l1 = self.loss_config.get('lambda_hand_l1', 0.0)
        self.lambda_hand_grad = self.loss_config.get('lambda_hand_grad', 0.0)
        self.lambda_head_lpips = self.loss_config.get('lambda_head_lpips', 0.0)
        self.lambda_head_highfreq = self.loss_config.get('lambda_head_highfreq', 0.0)
        self.lambda_identity = self.loss_config.get('lambda_identity', 0.0)
        self.face_loss_weight = self.loss_config.get('face_loss_weight', 4.0)
        self.hand_loss_weight = self.loss_config.get('hand_loss_weight', 3.0)
        self.head_crop_size = self.loss_config.get('head_crop_size', 224)
        self.identity_crop_size = self.loss_config.get('identity_crop_size', 112)
        self.head_mask_threshold = self.loss_config.get('head_mask_threshold', 0.1)
        self.lambda_smpl_silhouette = self.loss_config.get('lambda_smpl_silhouette', 0.0)
        self.lambda_smpl_keypoint_2d = self.loss_config.get('lambda_smpl_keypoint_2d', 0.0)
        self.smpl_geometry_loss_start_step = int(self.loss_config.get('smpl_geometry_loss_start_step', 5000))
        self.smpl_geometry_loss_ramp_steps = max(1, int(self.loss_config.get('smpl_geometry_loss_ramp_steps', 10000)))
        self.smpl_foreground_threshold = float(self.loss_config.get('smpl_foreground_threshold', 0.98))
        self.smpl_keypoint_conf_threshold = float(self.loss_config.get('smpl_keypoint_conf_threshold', 0.05))
        self.smpl_keypoint_indices = self.loss_config.get('smpl_keypoint_indices', None)
        self.target_keypoint_indices = self.loss_config.get('target_keypoint_indices', None)
        self.identity_model = None
        identity_model_path = self.loss_config.get('identity_model_path', None)
        if self.lambda_identity > 0 and identity_model_path:
            try:
                self.identity_model = torch.jit.load(identity_model_path, map_location='cpu').eval()
                for param in self.identity_model.parameters():
                    param.requires_grad = False
                main_print(f"Using identity model from {identity_model_path}.")
            except Exception as e:
                main_print(f"Warning: identity model load failed: {e}. Identity loss disabled.")
                self.lambda_identity = 0.0

        self.lpips_metric = None
        self.lpips_requires_minus_one = False
        
        lpips_type = self.loss_config.get('lpips_type', 'torchmetrics')
        if lpips_type == 'torchmetrics':
            try:
                self.lpips_metric = TorchMetricsLPIPS(net_type='vgg', normalize=True)
                main_print("Using LPIPS from torchmetrics.")
            except TypeError:
                self.lpips_metric = TorchMetricsLPIPS(net_type='vgg')
                self.lpips_requires_minus_one = True
                main_print("Using LPIPS from torchmetrics with [-1, 1] inputs.")
            except ImportError:
                    main_print("Warning: torchmetrics LPIPS not found, LPIPS loss disabled.")
                    self.lambda_lpips = 0
        else:
                main_print(f"Warning: Unsupported lpips_type '{lpips_type}'. LPIPS loss disabled.")
                self.lambda_lpips = 0
        
        
        try:
            self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)
            main_print("Using SSIM from torchmetrics.")
        except ImportError:
                main_print("Warning: torchmetrics SSIM not found, SSIM loss disabled.")
                self.lambda_ssim = 0
        

        self.psnr_metric = PeakSignalNoiseRatio(data_range=1.0) 
        self.fid_metric = FrechetInceptionDistance(feature=64) 
        self.val_fid_real_features = [] 
        self.val_fid_fake_features = []

        self.validation_inference_times = [] # [Added]

        self.psnr_metric.eval()
        self.fid_metric.eval()
        if hasattr(self, 'ssim_metric') and self.ssim_metric is not None:
            self.ssim_metric.eval()
        if self.lpips_metric is not None:
            self.lpips_metric.eval()

        self.logdir = self.hparams.logdir
        if not self.hparams.optimizer_config:
             self.hparams.optimizer_config ={'target': 'torch.optim.AdamW', 'params': {'lr': 1e-4}}
        self.train_step_outputs = []
        self.automatic_optimization = True

    def _normalize_decoder_hparams(self):
        """Keep old configs runnable while exposing explicit decoder switches."""
        if self.hparams.finetune_idol_vithead is None:
            self.hparams.finetune_idol_vithead = bool(self.hparams.finetune_idol_decoder)
        if self.hparams.idol_vithead_lr is None:
            self.hparams.idol_vithead_lr = self.hparams.idol_decoder_lr

        if self.hparams.finetune_idol_refiner is None:
            self.hparams.finetune_idol_refiner = bool(self.hparams.finetune_idol_decoder_vithead)
        if self.hparams.idol_refiner_lr is None:
            self.hparams.idol_refiner_lr = self.hparams.idol_decoder_vithead_lr

        if self.hparams.decoder_texture_fusion_lr is None:
            self.hparams.decoder_texture_fusion_lr = self.hparams.idol_refiner_lr

        # Legacy aliases used by older checkpoints and a few call sites.
        self.hparams.finetune_idol_decoder_vithead = self.hparams.finetune_idol_refiner
        self.hparams.idol_decoder_vithead_lr = self.hparams.idol_refiner_lr

    def _init_neck_to_enhance_adapter(self):
        """Initialize the neck-only Enhance proxy as a channel tiling map."""
        with torch.no_grad():
            self.neck_to_enhance_adapter.weight.zero_()
            self.neck_to_enhance_adapter.bias.zero_()
            in_ch = self.neck_to_enhance_adapter.weight.shape[1]
            out_ch = self.neck_to_enhance_adapter.weight.shape[0]
            for out_idx in range(out_ch):
                self.neck_to_enhance_adapter.weight[out_idx, out_idx % in_ch, 0, 0] = 1.0

    def _smpl_head_vector(self, smpl_params):
        """Pad/trim SMPL vectors only for the calibration MLP interface."""
        if smpl_params.shape[1] == self.smpl_param_dim:
            return smpl_params.float()
        if smpl_params.shape[1] > self.smpl_param_dim:
            return smpl_params[:, :self.smpl_param_dim].float()
        pad = torch.zeros(
            smpl_params.shape[0],
            self.smpl_param_dim - smpl_params.shape[1],
            dtype=smpl_params.dtype,
            device=smpl_params.device,
        )
        return torch.cat([smpl_params, pad], dim=1).float()

    def _smpl_delta_limits(self, smpl_params):
        """Per-parameter residual clamp for 189-D SMPL-X vectors."""
        dim = smpl_params.shape[1]
        limits = torch.full(
            (1, dim),
            float(self.hparams.smpl_delta_max_face),
            dtype=smpl_params.dtype,
            device=smpl_params.device,
        )
        ranges = [
            (0, 1, self.hparams.smpl_delta_max_scale),
            (1, 4, self.hparams.smpl_delta_max_transl),
            (4, 7, self.hparams.smpl_delta_max_orient),
            (7, 70, self.hparams.smpl_delta_max_pose),
            (70, 80, self.hparams.smpl_delta_max_betas),
            (80, 170, self.hparams.smpl_delta_max_hands),
            (170, 189, self.hparams.smpl_delta_max_face),
        ]
        for start, end, value in ranges:
            if start < dim:
                limits[:, start:min(end, dim)] = float(value)
        return limits

    def _smpl_calibration_weight(self, is_train):
        if not bool(getattr(self.hparams, "use_smpl_calibration", True)):
            return 0.0
        start = int(getattr(self.hparams, "smpl_calibration_start_step", 0))
        ramp = max(1, int(getattr(self.hparams, "smpl_calibration_ramp_steps", 1)))
        if not is_train:
            return float(max(0.0, min(1.0, (self.global_step - start) / ramp)))
        return float(max(0.0, min(1.0, (self.global_step - start) / ramp)))

    def _append_smpl_condition_token(self, img_dino, smpl_params):
        """Append a learned SMPL token to DINO image tokens for GASA conditioning."""
        if not bool(getattr(self.hparams, "use_smpl_condition_token", True)):
            return img_dino
        smpl_vec = self._smpl_head_vector(smpl_params)
        smpl_token = self.smpl_token_proj(smpl_vec).to(dtype=img_dino.dtype, device=img_dino.device)
        smpl_token = smpl_token[:, None, None, :].expand(-1, img_dino.shape[1], -1, -1)
        return torch.cat([img_dino, smpl_token], dim=2)

    def _predict_calibrated_smpl(self, smpl_params, neck_output_seq, img_dino, is_train):
        """Predict a small residual correction and blend it into the provided SMPL."""
        if not bool(getattr(self.hparams, "use_smpl_calibration", True)):
            zero = torch.tensor(0.0, dtype=smpl_params.dtype, device=smpl_params.device)
            return smpl_params, torch.zeros_like(smpl_params), zero, zero

        smpl_vec = self._smpl_head_vector(smpl_params)
        # The SMPL head should use image/UV evidence, but geometry losses should
        # not drag the teacher appearance branches into solving pose errors.
        neck_pool = neck_output_seq.detach().float().mean(dim=1)
        dino_pool = img_dino.detach().float().mean(dim=(1, 2))
        smpl_embed = self.smpl_param_encoder(smpl_vec)
        raw_delta = self.smpl_calibration_head(torch.cat([neck_pool, dino_pool, smpl_embed], dim=1))
        raw_delta = raw_delta[:, :smpl_params.shape[1]].to(dtype=smpl_params.dtype, device=smpl_params.device)
        delta = torch.tanh(raw_delta) * self._smpl_delta_limits(smpl_params)
        blend_weight = self._smpl_calibration_weight(is_train)
        weight_t = torch.tensor(blend_weight, dtype=smpl_params.dtype, device=smpl_params.device)
        calibrated = smpl_params + weight_t * delta
        if smpl_params.shape[1] > 0:
            scale = calibrated[:, :1].clamp(0.2, 3.0)
            calibrated = torch.cat([scale, calibrated[:, 1:]], dim=1)
        return calibrated, delta, weight_t.detach(), delta.detach().abs().mean()

    def _compute_smpl_calibration_loss(self, raw_smpl_params, calibrated_smpl_params, smpl_delta, blend_weight):
        if not bool(getattr(self.hparams, "use_smpl_calibration", True)):
            return torch.tensor(0.0, dtype=raw_smpl_params.dtype, device=raw_smpl_params.device)
        prior_loss = F.smooth_l1_loss(calibrated_smpl_params, raw_smpl_params.detach())
        delta_reg = smpl_delta.pow(2).mean()
        return (
            float(getattr(self.hparams, "smpl_calibration_loss_weight", 0.0)) * prior_loss
            + float(getattr(self.hparams, "smpl_delta_reg_weight", 0.0)) * blend_weight * delta_reg
        )

    def _smpl_geometry_loss_weight(self, smpl_blend_weight):
        if not bool(getattr(self.hparams, "use_smpl_calibration", True)):
            return torch.tensor(0.0, device=self.device)
        progress = (float(self.global_step) - float(self.smpl_geometry_loss_start_step)) / float(self.smpl_geometry_loss_ramp_steps)
        progress = max(0.0, min(1.0, progress))
        if torch.is_tensor(smpl_blend_weight):
            return smpl_blend_weight.detach().to(self.device).float() * progress
        return torch.tensor(float(smpl_blend_weight) * progress, device=self.device)

    def _project_points_to_image(self, points, cameras, image_hw):
        """Project world-space points to target-view pixels with the dataset camera convention."""
        height, width = image_hw
        intrinsics = cameras[..., :4].float()
        w2c = cameras[..., 4:].reshape(cameras.shape[0], cameras.shape[1], 4, 4).float()
        points = points.float()
        ones = torch.ones(*points.shape[:-1], 1, dtype=points.dtype, device=points.device)
        points_h = torch.cat([points, ones], dim=-1)
        cam_points = torch.einsum('bnij,bvj->bnvi', w2c, points_h)
        z = cam_points[..., 2].clamp_min(1e-6)
        fx, fy, cx, cy = [intrinsics[..., i].unsqueeze(-1) for i in range(4)]
        x = fx * (cam_points[..., 0] / z) + cx
        y = fy * (cam_points[..., 1] / z) + cy
        xy = torch.stack([x, y], dim=-1)
        valid = cam_points[..., 2] > 1e-6
        xy_norm = torch.stack(
            [
                xy[..., 0] / max(float(width - 1), 1.0),
                xy[..., 1] / max(float(height - 1), 1.0),
            ],
            dim=-1,
        )
        return xy, xy_norm, valid

    def _select_target_silhouette_masks(self, batch, target_indices, target_hw):
        mask_keys = (
            'cond_target_masks',
            'cond_masks',
            'target_masks',
            'masks',
            'foreground_masks',
            'cond_target_alpha',
            'alpha_masks',
        )
        for key in mask_keys:
            if key not in batch or batch[key] is None:
                continue
            masks = batch[key].to(self.device).float()
            if masks.dim() == 3:
                masks = masks.unsqueeze(1).unsqueeze(-1)
            elif masks.dim() == 4:
                if masks.shape[-1] == 1:
                    masks = masks.unsqueeze(1)
                else:
                    masks = masks.unsqueeze(-1)
            if masks.dim() != 5:
                continue
            if masks.shape[1] >= max(target_indices) + 1:
                masks = torch.stack([masks[b, target_indices] for b in range(masks.shape[0])])
            elif masks.shape[1] != len(target_indices):
                continue
            flat = rearrange(masks, 'b n h w c -> (b n) c h w').contiguous()
            if flat.shape[-2:] != tuple(target_hw):
                flat = F.interpolate(flat, size=tuple(target_hw), mode='bilinear', align_corners=False)
            masks = rearrange(flat, '(b n) c h w -> b n h w c', b=masks.shape[0], n=len(target_indices))
            return masks[..., 0] > 0.5
        return None

    def _target_foreground_bbox(self, target_img, target_masks=None):
        target = target_img.detach().float()
        if target_masks is not None:
            foreground = target_masks.to(device=target.device).bool()
        else:
            foreground = target.mean(dim=-1) < self.smpl_foreground_threshold
        batch_size, num_views, height, width = foreground.shape
        ys = torch.linspace(0.0, 1.0, height, device=target.device, dtype=target.dtype).view(1, 1, height, 1)
        xs = torch.linspace(0.0, 1.0, width, device=target.device, dtype=target.dtype).view(1, 1, 1, width)
        xs = xs.expand(batch_size, num_views, height, width)
        ys = ys.expand(batch_size, num_views, height, width)
        big = torch.full_like(xs, 2.0)
        small = torch.full_like(xs, -1.0)
        x_min = torch.where(foreground, xs, big).flatten(2).min(dim=-1).values
        y_min = torch.where(foreground, ys, big).flatten(2).min(dim=-1).values
        x_max = torch.where(foreground, xs, small).flatten(2).max(dim=-1).values
        y_max = torch.where(foreground, ys, small).flatten(2).max(dim=-1).values
        valid = foreground.flatten(2).any(dim=-1)
        bbox = torch.stack([x_min, y_min, x_max, y_max], dim=-1).clamp(0.0, 1.0)
        return bbox, valid

    def _projected_points_bbox(self, points_xy_norm, valid):
        xy = points_xy_norm.clamp(-1.0, 2.0)
        x, y = xy[..., 0], xy[..., 1]
        big = torch.full_like(x, 2.0)
        small = torch.full_like(x, -1.0)
        x_min = torch.where(valid, x, big).min(dim=2).values
        y_min = torch.where(valid, y, big).min(dim=2).values
        x_max = torch.where(valid, x, small).max(dim=2).values
        y_max = torch.where(valid, y, small).max(dim=2).values
        bbox = torch.stack([x_min, y_min, x_max, y_max], dim=-1).clamp(0.0, 1.0)
        return bbox, valid.any(dim=2)

    def _bbox_center_size(self, bbox):
        center = 0.5 * (bbox[..., :2] + bbox[..., 2:])
        size = (bbox[..., 2:] - bbox[..., :2]).clamp_min(0.0)
        return center, size

    def _select_target_keypoints_2d(self, batch, target_indices):
        key_names = (
            'cond_target_keypoints_2d',
            'cond_keypoints_2d',
            'target_keypoints_2d',
            'keypoints_2d',
            'joints_2d',
            'openpose_keypoints',
        )
        for key in key_names:
            if key not in batch or batch[key] is None:
                continue
            keypoints = batch[key].to(self.device).float()
            if keypoints.dim() == 3:
                keypoints = keypoints.unsqueeze(1)
            if keypoints.dim() != 4:
                continue
            if keypoints.shape[1] >= max(target_indices) + 1:
                keypoints = torch.stack([keypoints[b, target_indices] for b in range(keypoints.shape[0])])
            elif keypoints.shape[1] != len(target_indices):
                continue
            return keypoints
        return None

    def _index_keypoints(self, keypoints, indices):
        if indices is None:
            return keypoints
        if hasattr(indices, "tolist"):
            indices = indices.tolist()
        indices = torch.as_tensor(list(indices), dtype=torch.long, device=keypoints.device)
        max_index = keypoints.shape[-2] - 1
        indices = indices[(indices >= 0) & (indices <= max_index)]
        if indices.numel() == 0:
            return keypoints[..., :0, :]
        return keypoints.index_select(-2, indices)

    def _compute_smpl_geometry_losses(self, smpl_outputs, cameras_target, target_img, batch, target_indices, smpl_blend_weight):
        geometry_weight = self._smpl_geometry_loss_weight(smpl_blend_weight)
        logs = {
            "smpl_geometry_weight": geometry_weight.detach(),
            "smpl_silhouette_bbox_loss": torch.tensor(0.0, device=self.device),
            "smpl_keypoint_2d_loss": torch.tensor(0.0, device=self.device),
        }
        total = torch.tensor(0.0, dtype=target_img.dtype, device=self.device)
        if geometry_weight.item() <= 0:
            return total, logs

        image_hw = target_img.shape[2:4]
        if self.lambda_smpl_silhouette > 0:
            _, vert_xy_norm, vert_valid = self._project_points_to_image(
                smpl_outputs.vertices, cameras_target, image_hw
            )
            pred_bbox, pred_valid = self._projected_points_bbox(vert_xy_norm, vert_valid)
            target_masks = self._select_target_silhouette_masks(batch, target_indices, image_hw)
            target_bbox, target_valid = self._target_foreground_bbox(target_img, target_masks)
            valid = pred_valid & target_valid
            if valid.any():
                pred_center, pred_size = self._bbox_center_size(pred_bbox[valid])
                target_center, target_size = self._bbox_center_size(target_bbox[valid])
                bbox_loss = (
                    F.smooth_l1_loss(pred_center, target_center)
                    + 0.5 * F.smooth_l1_loss(pred_size, target_size)
                    + 0.25 * F.smooth_l1_loss(pred_bbox[valid], target_bbox[valid])
                )
                total = total + self.lambda_smpl_silhouette * geometry_weight * bbox_loss
                logs["smpl_silhouette_bbox_loss"] = bbox_loss.detach()

        if self.lambda_smpl_keypoint_2d > 0 and getattr(smpl_outputs, "joints", None) is not None:
            target_keypoints = self._select_target_keypoints_2d(batch, target_indices)
            if target_keypoints is not None:
                _, joints_xy_norm, joints_valid = self._project_points_to_image(
                    smpl_outputs.joints, cameras_target, image_hw
                )
                target_keypoints = self._index_keypoints(target_keypoints, self.target_keypoint_indices)
                pred_keypoints = self._index_keypoints(joints_xy_norm, self.smpl_keypoint_indices)
                pred_valid = self._index_keypoints(joints_valid.unsqueeze(-1).float(), self.smpl_keypoint_indices).squeeze(-1) > 0.5
                joint_count = min(pred_keypoints.shape[-2], target_keypoints.shape[-2])
                if joint_count > 0:
                    pred_keypoints = pred_keypoints[..., :joint_count, :]
                    target_xy = target_keypoints[..., :joint_count, :2]
                    if target_keypoints.shape[-1] > 2:
                        conf = target_keypoints[..., :joint_count, 2] > self.smpl_keypoint_conf_threshold
                    else:
                        conf = torch.ones_like(pred_valid[..., :joint_count], dtype=torch.bool)
                    height, width = image_hw
                    if target_xy.detach().amax() > 2.0:
                        norm = torch.tensor([max(width - 1, 1), max(height - 1, 1)], device=target_xy.device, dtype=target_xy.dtype)
                        target_xy = target_xy / norm
                    valid = pred_valid[..., :joint_count] & conf
                    if valid.any():
                        kp_loss = F.smooth_l1_loss(pred_keypoints[valid], target_xy[valid])
                        total = total + self.lambda_smpl_keypoint_2d * geometry_weight * kp_loss
                        logs["smpl_keypoint_2d_loss"] = kp_loss.detach()
        return total, logs

    def _split_idol_decoder_parameters(self):
        refiner = getattr(self.idol_decoder, 'nerual_refiner', None)
        vithead = getattr(self.idol_decoder, 'upsample_conv', None)

        refiner_params = set(refiner.parameters()) if refiner is not None else set()
        vithead_params = set(vithead.parameters()) if vithead is not None else set()
        excluded_params = refiner_params | vithead_params
        core_params = [p for p in self.idol_decoder.parameters() if p not in excluded_params]
        return core_params, vithead, refiner

    @staticmethod
    def _set_params_trainable(params, trainable):
        for param in params:
            param.requires_grad = trainable

    def _apply_decoder_trainable_state(self, verbose=False):
        core_params, vithead, refiner = self._split_idol_decoder_parameters()
        train_core = bool(self.hparams.finetune_idol_decoder)
        train_vithead = bool(self.hparams.finetune_idol_vithead)
        train_refiner = bool(self.hparams.finetune_idol_refiner)
        train_texture_fusion = bool(
            self.decoder_texture_fusion is not None
            and self.hparams.finetune_decoder_texture_fusion
        )

        # Set the container first; child modules below may intentionally differ
        # from the heavy Gaussian core, e.g. training only the StyleUNet refiner.
        self.idol_decoder.train(train_core or train_vithead)
        self._set_params_trainable(core_params, train_core)
        if vithead is not None:
            self._set_params_trainable(vithead.parameters(), train_vithead)
            vithead.train(train_vithead)
        if refiner is not None:
            self._set_params_trainable(refiner.parameters(), train_refiner)
            refiner.train(train_refiner)
        if self.decoder_texture_fusion is not None:
            self._set_params_trainable(self.decoder_texture_fusion.parameters(), train_texture_fusion)
            self.decoder_texture_fusion.train(train_texture_fusion)

        if verbose:
            main_print(f"IDOL Decoder core trainable: {train_core}, LR: {self.hparams.idol_decoder_lr}")
            main_print(f"IDOL Decoder VitHead trainable: {train_vithead}, LR: {self.hparams.idol_vithead_lr}")
            main_print(f"IDOL Decoder refiner trainable: {train_refiner}, LR: {self.hparams.idol_refiner_lr}")
            main_print(
                f"Projected-texture fusion trainable: {train_texture_fusion}, "
                f"LR: {self.hparams.decoder_texture_fusion_lr}"
            )

    def _build_decoder_refiner_input(self, code_for_decoder, projected_uv, visibility_mask):
        """Fuse visible source-view texture into the code map without changing refiner shape."""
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

        visible_texture = projected_uv * visibility_mask
        fusion_input = torch.cat([code_for_decoder, visible_texture, visibility_mask], dim=1)
        return code_for_decoder + self.decoder_texture_fusion(fusion_input)

    def _sample_dependency_scale(self, base_scale, bypass_prob, is_train):
        """Optionally bypass a helper module so the UV latent path cannot hide behind it."""
        scale = float(base_scale)
        if is_train and float(bypass_prob) > 0:
            if torch.rand((), device=self.device).item() < float(bypass_prob):
                scale = 0.0
        return scale

    def _neck_tokens_to_enhance_map(self, neck_output_seq, target_like):
        """Project neck tokens into the same feature-map space as ProgressiveGASA."""
        B, L, C = neck_output_seq.shape
        spatial = int(math.sqrt(L))
        if spatial * spatial != L:
            raise ValueError(f"neck token length {L} is not a square number.")
        neck_map = neck_output_seq.transpose(1, 2).reshape(B, C, spatial, spatial)
        if neck_map.shape[-2:] != target_like.shape[-2:]:
            neck_map = F.interpolate(neck_map, size=target_like.shape[-2:], mode='bilinear', align_corners=False)
        return self.neck_to_enhance_adapter(neck_map.to(dtype=target_like.dtype, device=target_like.device))

    def _blend_enhance_features(self, neck_output_seq, enhanced_seq, is_train):
        """Treat Enhance as a residual semantic correction instead of the whole feature source."""
        if not bool(getattr(self.hparams, "use_enhance_residual_blend", True)):
            return enhanced_seq, torch.tensor(1.0, device=self.device), torch.tensor(0.0, device=self.device)

        scale = self._sample_dependency_scale(
            getattr(self.hparams, "enhance_residual_scale", 1.0),
            getattr(self.hparams, "enhance_bypass_prob", 0.0),
            is_train,
        )
        scale_t = torch.tensor(scale, dtype=enhanced_seq.dtype, device=enhanced_seq.device)
        neck_proxy = self._neck_tokens_to_enhance_map(neck_output_seq, enhanced_seq)
        residual = enhanced_seq - neck_proxy
        blended = neck_proxy + scale_t * residual
        return blended, scale_t.detach(), residual.detach().abs().mean()

    def _blend_refiner_code(self, decoder_input, refiner_output, is_train):
        """Treat StyleUNet refiner as a small correction to the aligned decoder code."""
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

    def _load_pretrained_weights(self, ckpt_path, dino_encoder_ckpt_path=None):
        if not ckpt_path or not os.path.exists(ckpt_path):
            main_print(f"Pretrained checkpoint not provided or not found at {ckpt_path}. Models will be trained from scratch or use their own initialization.")
            return

        main_print(f"Loading pretrained weights from checkpoint: {ckpt_path}")

        def load_submodule(module, state_dict, prefixes, module_name):
            """Helper to safely load weights for a submodule."""
            if module is None:
                return
            
            target_state_dict = {}
            found_prefix = None
            for prefix in prefixes:
                # Check if any key starts with this prefix
                if any(k.startswith(prefix) for k in state_dict):
                    target_state_dict = {k.replace(prefix, '', 1): v for k, v in state_dict.items() if k.startswith(prefix)}
                    found_prefix = prefix
                    break
            
            if target_state_dict:
                main_print(f"Found {module_name} weights with prefix '{found_prefix}'. Loading...")
                try:
                    missing, unexpected = module.load_state_dict(target_state_dict, strict=False)
                    if missing: 
                        main_print(f"  --> Missing keys in {module_name}: {len(missing)}")
                    if unexpected: 
                        main_print(f"  --> Unexpected keys for {module_name}: {len(unexpected)}")
                except Exception as e:
                    main_print(f"  --> Error loading {module_name}: {e}. Skipping (will be trained from scratch).")
            else:
                main_print(f"Warning: {module_name} weights not found in checkpoint. Skipping (will be trained from scratch).")

        # 1. VAE Encoder
        try:
            checkpoint = torch.load(ckpt_path, weights_only=False, map_location='cpu')
            full_state_dict = checkpoint.get('state_dict', checkpoint)

            # 1. VAE Adaptor (Newly added, AutoencoderDC handles itself)
            load_submodule(self.vae_adaptor, full_state_dict, 
                           ['vae_adaptor.', 'model.vae_adaptor.'], "VAE Adaptor")

            # 2. Neck
            load_submodule(self.neck, full_state_dict, 
                           ['neck.', 'model.neck.'], "Neck")

            # 3. IDOL Decoder
            load_submodule(self.idol_decoder, full_state_dict, 
                           ['idol_decoder.', 'model.idol_decoder.'], "IDOL Decoder")

            load_submodule(self.decoder_texture_fusion, full_state_dict,
                           ['decoder_texture_fusion.', 'model.decoder_texture_fusion.'],
                           "Decoder texture fusion")

            # 4. Upsample (Check existence first)
            if hasattr(self, 'upsample'):
                load_submodule(self.upsample, full_state_dict, 
                               ['upsample.', 'model.upsample.'], "Upsample")

            # 5. Enhance (Try loading from main checkpoint first)
            load_submodule(self.enhance, full_state_dict, 
                           ['enhance.', 'model.enhance.'], "Enhance")

            # --- DINO Encoder & Enhance (from separate checkpoint) ---
            if dino_encoder_ckpt_path and os.path.exists(dino_encoder_ckpt_path):
                main_print(f"Loading DINO Encoder weights from: {dino_encoder_ckpt_path}")
                try:
                    checkpoint_dino = torch.load(dino_encoder_ckpt_path, weights_only=False, map_location="cpu")
                    state_dict_dino = checkpoint_dino.get("state_dict", checkpoint_dino)
                    
                    # Filter DINO keys
                    filtered_state_dict = {}
                    for k, v in state_dict_dino.items():
                        if ( k.startswith("dino_encoder.projects") 
                            or k.startswith("dino_encoder.resize_layers") or k.startswith("dino_encoder.layer_rn") 
                            or k.startswith("dino_encoder.refinenet") or k.startswith("dino_encoder.project_l") or k.startswith("dino_encoder.skip_l") 
                            or k.startswith("dino_encoder.output_conv") or k.startswith("dino_encoder.fuse_l")):
                            filtered_state_dict[k] = v
                    
                    if filtered_state_dict:
                        self.load_state_dict(filtered_state_dict, strict=False)
                        main_print("Successfully loaded weights for Dino encoder.")
                    
                    # # Try loading Enhance from DINO checkpoint if available (as per original logic)
                    # load_submodule(self.enhance, state_dict_dino, 
                    #                ['enhance.', 'model.enhance.'], "Enhance (from DINO ckpt)")

                except Exception as e:
                    main_print(f"Error loading DINO checkpoint: {e}")
            
        except Exception as e:
            main_print(f"Error loading pretrained checkpoint: {e}")
            import traceback
            traceback.print_exc()

    def _save_high_psnr_images(self, rendered_img, target_img, batch, prefix=""):
        'DiGS teacher model documentation.'
        # batch size 1
        if rendered_img.shape[0] != 1:
            main_print("Warning: _save_high_psnr_images expects a batch size of 1. Skipping save.")
            return

        # get_gt_uv0922.py scene_id
        scene_id = "unknown_scene"
        scene_ids = batch.get('scene_id')
        if scene_ids is not None:
            # Implementation note.
            # scene_ids Tensor,
            scene_id_val = scene_ids[0]
            if isinstance(scene_id_val, torch.Tensor):
                scene_id = str(scene_id_val.item()) # TensorPython
            else:
                scene_id = str(scene_id_val)
            # Implementation note.
        elif 'fname' in batch and batch['fname']:
            scene_id = os.path.splitext(os.path.basename(batch['fname'][0]))[0]

        save_dir = os.path.join(self.logdir, 'high_psnr_scenes', scene_id)
        os.makedirs(save_dir, exist_ok=True)


        # rendered_img target_img (1, N, H, W, C)
        num_views = rendered_img.shape[1]
        for i in range(num_views):
            # Implementation note.
            rendered_view_pil = Image.fromarray((rendered_img[0, i].clamp(0, 1) * 255).byte().numpy())
            target_view_pil = Image.fromarray((target_img[0, i].clamp(0, 1) * 255).byte().numpy())
            rendered_view_pil.save(os.path.join(save_dir, f"rendered_view_{i}.png"))
            target_view_pil.save(os.path.join(save_dir, f"target_view_{i}.png"))
        
        # Implementation note.
        video_ref_img_paths = batch.get('video_ref_img_path')
        if video_ref_img_paths and video_ref_img_paths[0]: # Implementation note.
            src_path = video_ref_img_paths[0]
            if os.path.exists(src_path):
                try:
                    dest_path = os.path.join(save_dir, "source_reference_image.png")
                    shutil.copy(src_path, dest_path)
                    main_print(f"Saved source reference image to {dest_path}")
                except Exception as e:
                    main_print(f"Could not copy reference image {src_path}: {e}")
            else:
                main_print(f"Warning: Source reference image path not found: {src_path}")
        
        # Save the SMPL parameters used for this sample.
        smpl_params = batch.get('cond_smpl_param')
        if smpl_params is not None:
            # smpl_params shape is (1, 189), perfect for saving
            torch.save(smpl_params.squeeze(0), os.path.join(save_dir, "smpl_params.pt"))

        cond_intrinsics = batch.get('cond_intrinsics_target', batch['cond_intrinsics'])[:, 1:]
        cond_poses = batch.get('cond_poses_w2c', batch['cond_poses'])[:, 1:]

        # Save every available target camera for validation visualization.
        N_total = cond_intrinsics.shape[1]
        indices = list(range(N_total)) # [0, 1, 2, 3, 4, 5]
        

        if cond_intrinsics is not None and cond_poses is not None:
            B, N_total, _ = cond_intrinsics.shape
            # validation_idol.py
            # validation_idol.py
            all_cameras = torch.cat([cond_intrinsics, cond_poses.reshape(B, N_total, -1)], dim=-1)
            cameras_target = torch.stack([all_cameras[b, indices] for b in range(B)])

            # all_cameras shape is (1, N_views, 20), save the first element
            torch.save(cameras_target.squeeze(0), os.path.join(save_dir, "cameras.pt"))

        main_print(f"Saved high PSNR data for scene '{scene_id}' to {save_dir}")
    def _save_high_psnr_images_no(self, rendered_img, target_img, batch, prefix=""):
        'DiGS teacher model documentation.'
        # batch size 1
        if rendered_img.shape[0] != 1:
            main_print("Warning: _save_high_psnr_images expects a batch size of 1. Skipping save.")
            return

        # get_gt_uv0922.py scene_id
        scene_id = "unknown_scene"
        scene_ids = batch.get('scene_id')
        if scene_ids is not None:
            # Implementation note.
            # scene_ids Tensor,
            scene_id_val = scene_ids[0]
            if isinstance(scene_id_val, torch.Tensor):
                scene_id = str(scene_id_val.item()) # TensorPython
            else:
                scene_id = str(scene_id_val)
            # Implementation note.
        elif 'fname' in batch and batch['fname']:
            scene_id = os.path.splitext(os.path.basename(batch['fname'][0]))[0]

        save_dir = os.path.join(self.logdir, 'high_psnr_scenes', scene_id)
        os.makedirs(save_dir, exist_ok=True)


        # rendered_img target_img (1, N, H, W, C)
        num_views = rendered_img.shape[1]
        for i in range(num_views):
            # Implementation note.
            rendered_view_pil = Image.fromarray((rendered_img[0, i].clamp(0, 1) * 255).byte().numpy())
            target_view_pil = Image.fromarray((target_img[0, i].clamp(0, 1) * 255).byte().numpy())
            rendered_view_pil.save(os.path.join(save_dir, f"noise_view_{i}.png"))
            target_view_pil.save(os.path.join(save_dir, f"target_view_{i}.png"))
        
        # : SMPL
        # 1. SMPL
        smpl_params = batch.get('cond_smpl_param')
        if smpl_params is not None:
            # smpl_params shape is (1, 189), perfect for saving
            torch.save(smpl_params.squeeze(0), os.path.join(save_dir, "smpl_params.pt"))

        # 2.
        cond_intrinsics = batch.get('cond_intrinsics_target', batch['cond_intrinsics'])[:, 1:]
        cond_poses = batch.get('cond_poses_w2c', batch['cond_poses'])[:, 1:]

        indices = [0, 2, 4, 6, 8]  # 4 4
        

        if cond_intrinsics is not None and cond_poses is not None:
            B, N_total, _ = cond_intrinsics.shape
            # validation_idol.py
            all_cameras = torch.cat([cond_intrinsics, cond_poses.reshape(B, N_total, -1)], dim=-1)
            cameras_target = torch.stack([all_cameras[b, indices] for b in range(B)])

            # all_cameras shape is (1, N_views, 20), save the first element
            torch.save(cameras_target.squeeze(0), os.path.join(save_dir, "cameras.pt"))

        main_print(f"Saved high PSNR data for scene '{scene_id}' to {save_dir}")        
    def forward(self, batch, is_train=True):
        # ==========================================
        # 1
        # ==========================================
        # ()
        all_cond_imgs = batch['cond_imgs']
        all_cond_target_imgs = batch['cond_target_imgs']

        cond_intrinsics_input = batch.get('cond_intrinsics_input', batch['cond_intrinsics'])
        cond_intrinsics_target = batch.get('cond_intrinsics_target', cond_intrinsics_input)
        cond_poses_w2c = batch.get('cond_poses_w2c', batch['cond_poses'])

        B, N_total_views, H_in, W_in, C_in = all_cond_imgs.shape

        all_input_cameras = torch.cat([cond_intrinsics_input, cond_poses_w2c.reshape(B, N_total_views, -1)], dim=-1)
        all_target_cameras = torch.cat([cond_intrinsics_target, cond_poses_w2c.reshape(B, N_total_views, -1)], dim=-1)

        # Implementation note.
        if is_train:
            all_indices = list(range(N_total_views))
            num_input_views = min(5, max(1, N_total_views - 1))
            input_indices = random.sample(all_indices, num_input_views)
            other_indices = [i for i in all_indices if i not in input_indices]
            num_target_pick = min(4, len(other_indices))
            if num_target_pick == 0:
                raise ValueError(f"Not enough views to sample targets: N_total_views={N_total_views}")
            target_indices = random.sample(other_indices, num_target_pick)
        else:
            preferred_indices = [1, 3, 5, 7, 0, 2, 4, 6, 8]
            indices = [i for i in preferred_indices if i < N_total_views]
            if len(indices) < 2:
                raise ValueError(f"Validation requires at least 2 views, got {N_total_views}")
            # target
            # target_indices = [0,1,2,3,4,5,6,7,8,9,10,11,12]
            target_indices = indices[:min(4, len(indices) - 1)]
            input_indices = indices[len(target_indices):]
            if not input_indices:
                input_indices = [indices[0]]
                target_indices = indices[1:min(5, len(indices))]

        input_images = torch.stack([all_cond_imgs[b, input_indices] for b in range(B)])
        target_images = torch.stack([all_cond_target_imgs[b, target_indices] for b in range(B)])
        cameras_input = torch.stack([all_input_cameras[b, input_indices] for b in range(B)])
        cameras_target = torch.stack([all_target_cameras[b, target_indices] for b in range(B)])
        head_masks_target = self._select_target_head_masks(batch, target_indices)
        num_target_views = len(target_indices)

        B, N_in_views, _, _, _ = input_images.shape
        H_tgt, W_tgt = target_images.shape[2], target_images.shape[3]

        projector_image_size = tuple(self.hparams.projector_config.params.image_size)
        expected_projector_image_size = (H_in, W_in)
        if projector_image_size != expected_projector_image_size:
            raise ValueError(
                f"Projector image_size mismatch: config={projector_image_size}, "
                f"but cond_imgs resolution is {(H_in, W_in)}."
            )

        decoder_image_size = tuple(self.hparams.idol_decoder_config.params.image_size)
        expected_decoder_image_size = (W_tgt, H_tgt)
        if decoder_image_size != expected_decoder_image_size:
            raise ValueError(
                f"Decoder renderer image_size mismatch: config={decoder_image_size} interpreted as [W, H], "
                f"but cond_target_imgs resolution is {(H_tgt, W_tgt)} [H, W]."
            )
        
        # Provided SMPL-X parameters. The calibration head below predicts a
        # small residual correction, but starts as an exact no-op.
        raw_smpl_params = batch['cond_smpl_param']

        # ==========================================
        # 2 VAE
        # ==========================================
        # (B, N, H, W, C) -> (B*N, C, H, W)
        flat_input_images = input_images.permute(0, 1, 4, 2, 3).reshape(B * N_in_views, C_in, H_in, W_in)

        # AutoencoderDC Latent
        vae_raw_output = self.vae_encoder(flat_input_images)
        if hasattr(vae_raw_output, "latent_dist"):
            vae_encoded_maps_raw = vae_raw_output.latent_dist.sample()
        elif isinstance(vae_raw_output, tuple):
            vae_encoded_maps_raw = vae_raw_output[0]
        else:
            vae_encoded_maps_raw = vae_raw_output
        
        # CNN (16 -> 32)
        vae_encoded_maps = self.vae_adaptor(vae_encoded_maps_raw)
        
        _, C_vae, H_vae, W_vae = vae_encoded_maps.shape

        # ==========================================
        # 3 Plucker
        # ==========================================
        # cameras [B, N, 20]: (B, N, 4) (B, N, 16) pose
        if cameras_input.shape[-1] != 20: 
            raise ValueError(f"Unexpected cameras tensor shape: {cameras_input.shape}. Expected last dim to be 20.")
            
        fxfycxcy = cameras_input[..., :4].clone()  # (B, N_in_views, 4)
        poses_flat = cameras_input[..., 4:]  # (B, N_in_views, 16)
        w2c_input = poses_flat.view(B, N_in_views, 4, 4)
        c2w_input = torch.inverse(w2c_input)

        scale_x, scale_y = W_vae / W_in, H_vae / H_in
        fxfycxcy_scale = torch.tensor(
            [scale_x, scale_y, scale_x, scale_y],
            dtype=fxfycxcy.dtype,
            device=fxfycxcy.device,
        )
        fxfycxcy = fxfycxcy * fxfycxcy_scale

        ray_o, ray_d = compute_rays(c2w_input, fxfycxcy, H_vae, W_vae, device=self.device)
        plucker_coords = get_plucker_coordinates(ray_o, ray_d) # (B, N_in_views, 6, H, W)
        plucker_flat = plucker_coords.view(B * N_in_views, 6, H_vae, W_vae)

        # VAE
        combined_features = torch.cat([vae_encoded_maps, plucker_flat], dim=1) # (B*N_in_views, 38, H_vae, W_vae)
        # Transformer
        context_sequence = combined_features.view(B, N_in_views, C_vae + 6, H_vae, W_vae).flatten(3).permute(0, 1, 3, 2).reshape(B, N_in_views * H_vae * W_vae, C_vae + 6)
          
        # ==========================================
        # 4 Neck DINO
        # ==========================================
        # Neck (Cross-attention)
        neck_output_seq = self.neck(context_sequence) # (B, num_queries, C_neck_out)

        # (origin) DINO
        origin_image = batch['cond_origin_imgs'][:, 0].to(self.device).permute(0, 3, 1, 2)
        if self.hparams.finetune_dino_encoder:
            dino_features = self.dino_encoder(origin_image)
        else:
            with torch.no_grad():
                dino_features = self.dino_encoder(origin_image)
            
        img_dino = torch.stack(dino_features['f_list']).permute(1, 0, 2, 3)  # (B, N_layers, C, H, W)
        smpl_params, smpl_delta, smpl_blend_weight, smpl_delta_abs = self._predict_calibrated_smpl(
            raw_smpl_params, neck_output_seq, img_dino, is_train
        )
        smpl_calibration_loss = self._compute_smpl_calibration_loss(
            raw_smpl_params, smpl_params, smpl_delta, smpl_blend_weight
        )
        # Appearance losses should not train the calibration residual through
        # the condition token. Geometry losses below are the only intended
        # supervision for SMPL correction.
        smpl_params_for_appearance = smpl_params.detach()
        img_dino_for_enhance = self._append_smpl_condition_token(img_dino, smpl_params_for_appearance)

        # Enhance is useful for semantic/detail guidance, but using it as the
        # whole feature source can wash out UV alignment. Blend it as a residual
        # and randomly bypass it during training.
        features_enhanced = self.enhance(neck_output_seq, img_dino_for_enhance)
        features_evolved, enhance_scale, enhance_residual_abs = self._blend_enhance_features(
            neck_output_seq, features_enhanced, is_train
        )

        # ==========================================
        # 5
        # ==========================================
        # Implementation note.
        code_for_decoder = self.idol_decoder.upsample_conv(features_evolved.float())
        
        # origin_view (idx=0)
        # Project every selected input view into UV space and fuse by visibility.
        # input_images is NHWC; the projector expects BCHW, and the camera must
        # match the sampled input view rather than the dataset's view 0.
        input_images_bchw = input_images.permute(0, 1, 4, 2, 3).contiguous()
        projected_uv_numer = None
        visibility_sum = None
        input_w2c = cameras_input[..., 4:].reshape(B, N_in_views, 4, 4)
        input_intrinsics = cameras_input[..., :4]
        smlp_outputs = self.idol_decoder.deformer.forword_body_model(smpl_params)
        deformed_vertices = smlp_outputs.vertices  # (B, N_verts, 3)
        smpl_geometry_loss, smpl_geometry_logs = self._compute_smpl_geometry_losses(
            smlp_outputs,
            cameras_target,
            target_images,
            batch,
            target_indices,
            smpl_blend_weight,
        )

        for view_idx in range(N_in_views):
            with torch.no_grad():
                view_projected_uv, view_visibility = self.projector(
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

        # # (/)
        # with torch.no_grad():
        #     diff_to_white = torch.sum(torch.abs(projected_uv - 1.0), dim=1, keepdim=True)
        #     diff_to_black = torch.sum(torch.abs(projected_uv), dim=1, keepdim=True)
            
        # # ()
        #     valid_mask = ((diff_to_white > 1e-2) & (diff_to_black > 1e-4)).float()
            
        # # MaxPool
        #     uv_for_pool = projected_uv * valid_mask
        #     dilated_uv = F.max_pool2d(uv_for_pool, kernel_size=31, stride=1, padding=15)
            
        # # /
        #     projected_uv = valid_mask * projected_uv + (1.0 - valid_mask) * dilated_uv

        # Fuse projected RGB texture and visibility into the code map. The fusion
        # layer is zero-initialized, so pretrained refiner behavior is preserved
        # at the start of training and texture details are learned gradually.
        decoder_input_rgb = self._build_decoder_refiner_input(
            code_for_decoder, projected_uv, visibility_mask
        )
        # ==========================================
        # 6 IDOL Decoder
        # ==========================================
        original_idol_training_state = self.idol_decoder.training
        original_neck_training_state = self.neck.training

        # Refiner should correct the aligned code, not replace it. This keeps
        # the teacher's exported UV code meaningful for the student diffusion model.
        refiner_output = self.idol_decoder.nerual_refiner(decoder_input_rgb)
        final_code_raw, refiner_scale, refiner_residual_abs = self._blend_refiner_code(
            decoder_input_rgb, refiner_output, is_train
        )
        final_code = self.code_activation(final_code_raw)

        try:
            # 3D Gaussian Splatting
            rendered_output_dict = self.idol_decoder(
                final_code, smpl_params_for_appearance, cameras_target, num_target_views,
                return_loss=False, init=(self.global_step < self.hparams.init_iter), return_norm=False,
                dino_features_512=None
            )
        except Exception as e:
            main_print(f"Error during IDOL decoder forward: {e}")
            import traceback
            traceback.print_exc()
            raise e
        finally: 
            # Train/Eval
            if is_train:
                self._apply_decoder_trainable_state(verbose=False)
            elif self.idol_decoder.training != original_idol_training_state:
                self.idol_decoder.train(original_idol_training_state)
            if self.neck.training != original_neck_training_state:
                self.neck.train(original_neck_training_state)

        # ([0,1])
        output = {
            'rendered_image_enhance': rendered_output_dict['image'],
            'target_image': target_images, 
            'raw_offsets_enhance': rendered_output_dict['offset'],
            'scale_enhance': rendered_output_dict.get('scale', None),
            'sigma_enhance': rendered_output_dict.get('sigma', None),
            'face_mask': rendered_output_dict['face_masks'],
            'hand_mask': rendered_output_dict['hand_masks'],
            'head_mask': head_masks_target,
            'data_domain_id': batch.get('data_domain_id', None),
            'enhance_scale': enhance_scale,
            'enhance_residual_abs': enhance_residual_abs,
            'refiner_scale': refiner_scale,
            'refiner_residual_abs': refiner_residual_abs,
            'projected_visibility_mean': visibility_mask.detach().float().mean(),
            'smpl_calibration_loss': smpl_calibration_loss,
            'smpl_blend_weight': smpl_blend_weight,
            'smpl_delta_abs': smpl_delta_abs,
            'smpl_geometry_loss': smpl_geometry_loss,
            'smpl_geometry_logs': smpl_geometry_logs,
            'raw_smpl_params': raw_smpl_params.detach(),
            'calibrated_smpl_params': smpl_params.detach(),
            # Implementation note.
            'target_indices': target_indices,
            'input_indices': input_indices,
        }

        rendered_hw = tuple(output['rendered_image_enhance'].shape[2:4])
        target_hw = tuple(output['target_image'].shape[2:4])
        if rendered_hw != target_hw:
            raise ValueError(
                f"Rendered image resolution {rendered_hw} does not match target image resolution {target_hw}."
            )
        # if self.global_step > 0 and self.global_step % self.hparams.vis_freq == 0 and self.global_rank == 0:
        # with torch.no_grad():
        #     uv_attribute_maps = self.idol_decoder._decode_feature(code_for_decoder_enhance)
        #     output['uv_maps'] = uv_attribute_maps
        return output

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

            if masks.shape[1] >= max(target_indices) + 1:
                selected = torch.stack([masks[b, target_indices] for b in range(masks.shape[0])])
            elif masks.shape[1] == len(target_indices):
                selected = masks
            else:
                continue
            return selected.to(self.device).float()
        return None

    def _gradient_l1_loss(self, rendered, target, mask=None):
        rendered_dx = rendered[:, :, :, 1:] - rendered[:, :, :, :-1]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        rendered_dy = rendered[:, :, 1:, :] - rendered[:, :, :-1, :]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]

        diff_x = (rendered_dx - target_dx).abs()
        diff_y = (rendered_dy - target_dy).abs()
        if mask is None:
            return 0.5 * (diff_x.mean() + diff_y.mean())

        mask_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        mask_y = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        denom_x = mask_x.sum() * rendered.shape[1] + 1e-6
        denom_y = mask_y.sum() * rendered.shape[1] + 1e-6
        loss_x = (diff_x * mask_x).sum() / denom_x
        loss_y = (diff_y * mask_y).sum() / denom_y
        return 0.5 * (loss_x + loss_y)

    def _high_frequency_l1_loss(self, rendered, target, mask=None):
        """Compare local residuals so the decoder is penalized for over-smoothed detail."""
        losses = []
        for kernel_size in (3, 5):
            pad = kernel_size // 2
            rendered_low = F.avg_pool2d(rendered, kernel_size, stride=1, padding=pad)
            target_low = F.avg_pool2d(target, kernel_size, stride=1, padding=pad)
            diff = ((rendered - rendered_low) - (target - target_low)).abs()
            if mask is None:
                losses.append(diff.mean())
            else:
                denom = mask.sum() * rendered.shape[1] + 1e-6
                losses.append((diff * mask).sum() / denom)
        return sum(losses) / len(losses)

    def _domain_loss_scale(self, domain_ids, synthetic_weight, scan_weight=1.0):
        """Return a batch scalar. domain_id: 0=scan/w2c, 1=synthetic/ndc."""
        if domain_ids is None:
            return torch.tensor(float(scan_weight), device=self.device)
        domain_ids = domain_ids.to(self.device).float().view(-1)
        scan = torch.full_like(domain_ids, float(scan_weight))
        synthetic = torch.full_like(domain_ids, float(synthetic_weight))
        return torch.where(domain_ids > 0.5, synthetic, scan).mean()

    def _masked_l1_loss(self, rendered, target, mask):
        diff = (rendered - target).abs()
        denom = mask.sum() * rendered.shape[1] + 1e-6
        return (diff * mask).sum() / denom

    def _prepare_flat_mask(self, masks, target_hw):
        if masks is None:
            return None
        flat_mask = rearrange(masks, 'b n h w c -> (b n) c h w').contiguous().float()
        if flat_mask.shape[-2:] != target_hw:
            flat_mask = F.interpolate(flat_mask, size=target_hw, mode='bilinear', align_corners=False)
        return (flat_mask > self.head_mask_threshold).float()

    def _crop_masked_regions(self, rendered, target, mask, crop_size):
        if mask is None:
            return None, None
        rendered_crops, target_crops = [], []
        _, _, height, width = rendered.shape
        for idx in range(rendered.shape[0]):
            mask_i = mask[idx:idx + 1]
            coords = (mask_i[0, 0] > self.head_mask_threshold).nonzero(as_tuple=False)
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

    def _identity_features(self, crops):
        self.identity_model = self.identity_model.to(crops.device)
        identity_input = F.interpolate(
            crops, size=(self.identity_crop_size, self.identity_crop_size),
            mode='bilinear', align_corners=False
        )
        identity_input = (identity_input - 0.5) / 0.5
        features = self.identity_model(identity_input)
        if isinstance(features, (tuple, list)):
            features = features[0]
        elif isinstance(features, dict):
            features = next(iter(features.values()))
        return F.normalize(features.float(), dim=1)

    def _identity_loss(self, rendered_crops, target_crops):
        if self.identity_model is None or rendered_crops is None:
            return None
        rendered_features = self._identity_features(rendered_crops)
        with torch.no_grad():
            target_features = self._identity_features(target_crops)
        return 1.0 - (rendered_features * target_features).sum(dim=1).mean()

    def _calculate_losses_and_metrics(
        self,
        rendered_img,
        target_img,
        raw_offsets,
        scale,
        sigma,
        face_masks=None,
        hand_masks=None,
        head_masks=None,
        domain_ids=None,
        prefix="",
        compute_perceptual_metrics=True,
    ):
        log_dict = {}
        total_loss = torch.tensor(0.0, device=self.device)

        # Reshape for metrics and loss (BNHWC -> B*N, C, H, W)
        # Assuming rendered_img, target_img are (B, N_views, H, W, C)
        rendered_reshaped = rearrange(rendered_img, 'b n h w c -> (b n) c h w').contiguous().clamp(0,1).float().contiguous()
        target_reshaped = rearrange(target_img, 'b n h w c -> (b n) c h w').contiguous().clamp(0,1).float()

        background_mask_target = target_reshaped.mean(dim=1, keepdim=True) > 0.98
        foreground_mask_target = ~background_mask_target
        background_mask_render = rendered_reshaped.mean(dim=1, keepdim=True) > 0.98

        foreground_mask_render = ~background_mask_render
        pixel_scale = self._domain_loss_scale(domain_ids, self.synthetic_pixel_loss_weight)
        perceptual_scale = self._domain_loss_scale(domain_ids, self.synthetic_perceptual_loss_weight)
        detail_scale = self._domain_loss_scale(domain_ids, self.synthetic_detail_loss_weight)
        regularization_scale = self._domain_loss_scale(domain_ids, self.synthetic_regularization_weight)
        if domain_ids is not None:
            log_dict[f'{prefix}synthetic_ratio'] = domain_ids.to(self.device).float().mean().detach()


        if self.psnr_metric:
            psnr_val = self.psnr_metric(rendered_reshaped, target_reshaped)
            log_dict[f'psnr'] = psnr_val.detach()

        if face_masks is not None and (self.lambda_face_l1 > 0 or self.lambda_face_grad > 0 or self.lambda_face_highfreq > 0):
            face_masks_reshaped = rearrange(face_masks, 'b n h w c -> (b n) c h w').contiguous()
            face_mask = (face_masks_reshaped > 0.1).float()
            if self.lambda_face_l1 > 0:
                loss_face_l1 = self._masked_l1_loss(rendered_reshaped, target_reshaped, face_mask)
                total_loss += self.lambda_face_l1 * self.face_loss_weight * pixel_scale * loss_face_l1
                log_dict[f'{prefix}face_l1_loss'] = loss_face_l1.detach()
            if self.lambda_face_grad > 0:
                loss_face_grad = self._gradient_l1_loss(rendered_reshaped, target_reshaped, face_mask)
                total_loss += self.lambda_face_grad * self.face_loss_weight * detail_scale * loss_face_grad
                log_dict[f'{prefix}face_grad_loss'] = loss_face_grad.detach()
            if self.lambda_face_highfreq > 0:
                loss_face_highfreq = self._high_frequency_l1_loss(rendered_reshaped, target_reshaped, face_mask)
                total_loss += self.lambda_face_highfreq * self.face_loss_weight * detail_scale * loss_face_highfreq
                log_dict[f'{prefix}face_highfreq_loss'] = loss_face_highfreq.detach()

        if hand_masks is not None and (self.lambda_hand_l1 > 0 or self.lambda_hand_grad > 0):
            hand_masks_reshaped = rearrange(hand_masks, 'b n h w c -> (b n) c h w').contiguous()
            hand_mask = (hand_masks_reshaped > 0.1).float()
            if self.lambda_hand_l1 > 0:
                loss_hand_l1 = self._masked_l1_loss(rendered_reshaped, target_reshaped, hand_mask)
                total_loss += self.lambda_hand_l1 * self.hand_loss_weight * pixel_scale * loss_hand_l1
                log_dict[f'{prefix}hand_l1_loss'] = loss_hand_l1.detach()
            if self.lambda_hand_grad > 0:
                loss_hand_grad = self._gradient_l1_loss(rendered_reshaped, target_reshaped, hand_mask)
                total_loss += self.lambda_hand_grad * self.hand_loss_weight * detail_scale * loss_hand_grad
                log_dict[f'{prefix}hand_grad_loss'] = loss_hand_grad.detach()

        if self.lambda_head_lpips > 0 or self.lambda_identity > 0 or self.lambda_head_highfreq > 0:
            head_region_mask = self._prepare_flat_mask(head_masks, rendered_reshaped.shape[-2:])
            if head_region_mask is not None and head_region_mask.sum() <= 0:
                head_region_mask = None
            if head_region_mask is None:
                head_region_mask = self._prepare_flat_mask(face_masks, rendered_reshaped.shape[-2:])
            rendered_head, target_head = self._crop_masked_regions(
                rendered_reshaped, target_reshaped, head_region_mask, self.head_crop_size
            )
            if rendered_head is not None:
                if self.lambda_head_lpips > 0 and self.lpips_metric is not None:
                    try:
                        lpips_rendered_head = rendered_head * 2.0 - 1.0 if self.lpips_requires_minus_one else rendered_head
                        lpips_target_head = target_head * 2.0 - 1.0 if self.lpips_requires_minus_one else target_head
                        loss_head_lpips = self.lpips_metric(lpips_rendered_head, lpips_target_head).mean()
                        total_loss += self.lambda_head_lpips * perceptual_scale * loss_head_lpips
                        log_dict[f'{prefix}head_lpips_loss'] = loss_head_lpips.detach()
                    except Exception as e: main_print(f"Head LPIPS error ({prefix}): {e}")
                if self.lambda_head_highfreq > 0:
                    loss_head_highfreq = self._high_frequency_l1_loss(rendered_head, target_head)
                    total_loss += self.lambda_head_highfreq * detail_scale * loss_head_highfreq
                    log_dict[f'{prefix}head_highfreq_loss'] = loss_head_highfreq.detach()
                if self.lambda_identity > 0 and self.identity_model is not None:
                    try:
                        loss_identity = self._identity_loss(rendered_head, target_head)
                        if loss_identity is not None:
                            total_loss += self.lambda_identity * perceptual_scale * loss_identity
                            log_dict[f'{prefix}identity_loss'] = loss_identity.detach()
                    except Exception as e: main_print(f"Identity loss error ({prefix}): {e}")

        
        
        if self.lambda_offset > 0 and raw_offsets is not None:
            loss_offset = raw_offsets
            if torch.is_tensor(loss_offset) and loss_offset.ndim > 0:
                loss_offset = torch.mean(loss_offset ** 2)
            total_loss += self.lambda_offset * regularization_scale * loss_offset
            log_dict[f'{prefix}offset_loss'] = (
                loss_offset.detach() if torch.is_tensor(loss_offset)
                else torch.tensor(loss_offset, device=self.device)
            )
        loss_scale = scale
        if self.lambda_scale > 0 and scale is not None:
            total_loss += self.lambda_scale * regularization_scale * loss_scale
            log_dict[f'{prefix}scale_loss'] = loss_scale.detach()
        loss_sigma = sigma
        if self.lambda_sigma > 0 and sigma is not None:
            total_loss += self.lambda_sigma * regularization_scale * loss_sigma
            log_dict[f'{prefix}sigma_loss'] = loss_sigma.detach()
        # Reconstruction Losses
        loss_mse = F.mse_loss(rendered_reshaped, target_reshaped)
        if self.lambda_mse > 0: 
            total_loss += self.lambda_mse * pixel_scale * loss_mse
        log_dict[f'{prefix}mse_loss'] = loss_mse.detach()
        
        loss_l1 = F.l1_loss(rendered_reshaped, target_reshaped)
        if self.lambda_l1 > 0: 
            total_loss += self.lambda_l1 * pixel_scale * loss_l1
        log_dict[f'{prefix}l1_loss'] = loss_l1.detach()

        if self.lambda_grad > 0:
            loss_grad = self._gradient_l1_loss(rendered_reshaped, target_reshaped)
            total_loss += self.lambda_grad * detail_scale * loss_grad
            log_dict[f'{prefix}grad_loss'] = loss_grad.detach()

        if self.lambda_highfreq > 0:
            loss_highfreq = self._high_frequency_l1_loss(rendered_reshaped, target_reshaped)
            total_loss += self.lambda_highfreq * detail_scale * loss_highfreq
            log_dict[f'{prefix}highfreq_loss'] = loss_highfreq.detach()

        
        if compute_perceptual_metrics and self.lambda_lpips > 0 and self.lpips_metric is not None:
            try:
                lpips_rendered = rendered_reshaped * 2.0 - 1.0 if self.lpips_requires_minus_one else rendered_reshaped
                lpips_target = target_reshaped * 2.0 - 1.0 if self.lpips_requires_minus_one else target_reshaped
                loss_lpips = self.lpips_metric(lpips_rendered, lpips_target).mean()
                total_loss += self.lambda_lpips * perceptual_scale * loss_lpips
                log_dict[f'{prefix}lpips_loss'] = loss_lpips.detach()
            except Exception as e: main_print(f"LPIPS error ({prefix}): {e}")
        
        if compute_perceptual_metrics and self.ssim_metric is not None:
            try:
                ssim_val = self.ssim_metric(rendered_reshaped, target_reshaped)
                loss_ssim = 1.0 - ssim_val
                if self.lambda_ssim > 0: 
                    total_loss += self.lambda_ssim * pixel_scale * loss_ssim
                # log_dict[f'{prefix}ssim_loss'] = loss_ssim.detach()
                log_dict[f'{prefix}ssim_metric'] = ssim_val.detach()
            except Exception as e: main_print(f"SSIM error ({prefix}): {e}")
        
        log_dict[f'{prefix}total_loss'] = total_loss.detach()

        # Metrics (not part of loss)
        return total_loss, log_dict, rendered_reshaped, target_reshaped

    def _should_sync_dist(self):
        return torch.distributed.is_available() and torch.distributed.is_initialized()
    
    def _render_normal_maps(self, vertices, faces, w2c, focal, h, w):
        'DiGS teacher model documentation.'
        B, N_verts, _ = vertices.shape
        _, N_views, _, _ = w2c.shape
        device = vertices.device

        # 1. Face Normals (World Space)
        v0 = vertices[:, faces[:, 0]]
        v1 = vertices[:, faces[:, 1]]
        v2 = vertices[:, faces[:, 2]]
        
        vec1 = v1 - v0
        vec2 = v2 - v0
        face_normals_world = torch.cross(vec1, vec2, dim=2) # (B, F, 3)
        face_normals_world = F.normalize(face_normals_world, dim=2)

        rendered_normals_list = []

        # 2.
        for v_idx in range(N_views):
            curr_w2c = w2c[:, v_idx] # (B, 4, 4)
            curr_focal = focal[:, v_idx] # (B, 2)
            
            # 2.1 Camera Space
            R = curr_w2c[:, :3, :3] 
            # (B, F, 3)
            face_normals_cam = torch.einsum('bij,bfj->bfi', R, face_normals_world).contiguous()
            
            # Implementation note.
            # PyTorch3D pix_to_face Packed Mesh
            # Pack: (B, F, 3) -> (B*F, 3)
            flat_normals = face_normals_cam.reshape(-1, 3) 

            # 2.2 pix_to_face
            # render_fragments (B, V, 3)
            # self.focal_length render_fragments
            # render_fragments focal_length graphics_utils.py
            with torch.autocast(device_type="cuda", enabled=False):
                with torch.no_grad():
                    pix_to_face, _ = self.projector.mapper.mesh_renderer.render_fragments(
                        vertices.float(), 
                        transform_matrix=curr_w2c.float(), 
                        focal_length=curr_focal.float() # graphics_utils.py
                    )
            
            # pix_to_face: (B, H, W, 1)
            # 1
            mask = pix_to_face >= 0
            
            # 1 0 (0)
            # mask 0
            safe_pix_to_face = pix_to_face.clone()
            safe_pix_to_face[~mask] = 0
            
            # 2.3
            # safe_pix_to_face (B, H, W, 1)
            # flat_normals (B*F, 3)
            # (B, H, W, 1, 3)
            
            # B broadcasting view
            # flat_normals[indices] indices feature
            # indices: (B, H, W, 1) -> output: (B, H, W, 1, 3)
            rendered_view = flat_normals[safe_pix_to_face.long()]
            
            # (B, H, W, 3)
            rendered_view = rendered_view.squeeze(-2)
            
            # 2.4 0
            # mask: (B, H, W, 1) -> (B, H, W)
            rendered_view[~mask.squeeze(-1)] = 0.0
            
            rendered_normals_list.append(rendered_view)

        # : (B, N, H, W, 3)
        all_normals = torch.stack(rendered_normals_list, dim=1)
        # Image: (B, N, 3, H, W)
        all_normals = all_normals.permute(0, 1, 4, 2, 3)
        return all_normals

    def on_train_epoch_start(self):
        # Set modules to train mode based on finetuning flags
        if self.hparams.finetune_vae_encoder:
            self.vae_encoder.eval() # Implementation note.
            self.vae_adaptor.train() # Implementation note.
        else:
            self.vae_encoder.eval()
            self.vae_adaptor.eval()
        if self.hparams.finetune_neck: self.neck.train()
        self._apply_decoder_trainable_state(verbose=False)

        if self.hparams.finetune_enhance: self.enhance.train()
        
        if self.hparams.finetune_dino_encoder: self.dino_encoder.train()
        self.smpl_param_encoder.train(bool(self.hparams.use_smpl_calibration))
        self.smpl_token_proj.train(bool(self.hparams.use_smpl_condition_token))
        self.smpl_calibration_head.train(bool(self.hparams.use_smpl_calibration))
    def training_step(self, batch, batch_idx):
        optimizers = self.optimizers()
        if not isinstance(optimizers, list): optimizers = [optimizers]
        self.on_train_epoch_start()         
        accumulate_grad_batches = self.trainer.accumulate_grad_batches
        
        # torch.autograd.set_detect_anomaly(True)


        output = self.forward(batch, is_train=True)
        loss_en, log_dict_enhance, _, _ = self._calculate_losses_and_metrics(
            output['rendered_image_enhance'], output['target_image'], 
            output['raw_offsets_enhance'], output['scale_enhance'],output['sigma_enhance'],
            prefix="train_enhance/", face_masks=output['face_mask'], hand_masks=output['hand_mask'],
            head_masks=output.get('head_mask', None), domain_ids=output.get('data_domain_id', None)
        )

        
        smpl_calibration_loss = output.get(
            'smpl_calibration_loss',
            torch.tensor(0.0, dtype=loss_en.dtype, device=loss_en.device),
        )
        smpl_geometry_loss = output.get(
            'smpl_geometry_loss',
            torch.tensor(0.0, dtype=loss_en.dtype, device=loss_en.device),
        )
        total_loss = loss_en + smpl_calibration_loss + smpl_geometry_loss #+ 0.2 * loss_no
        
        
        self.log_dict(log_dict_enhance, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=self._should_sync_dist())
        # self.log_dict(log_dict_noenhance, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        if bool(getattr(self.hparams, "log_teacher_dependency_stats", True)):
            self.log_dict(
                {
                    "train_teacher/enhance_scale": output["enhance_scale"],
                    "train_teacher/enhance_residual_abs": output["enhance_residual_abs"],
                    "train_teacher/refiner_scale": output["refiner_scale"],
                    "train_teacher/refiner_residual_abs": output["refiner_residual_abs"],
                    "train_teacher/projected_visibility_mean": output["projected_visibility_mean"],
                    "train_teacher/smpl_calibration_loss": smpl_calibration_loss.detach(),
                    "train_teacher/smpl_blend_weight": output["smpl_blend_weight"],
                    "train_teacher/smpl_delta_abs": output["smpl_delta_abs"],
                    "train_teacher/smpl_geometry_loss": smpl_geometry_loss.detach(),
                    "train_teacher/smpl_geometry_weight": output["smpl_geometry_logs"]["smpl_geometry_weight"],
                    "train_teacher/smpl_silhouette_bbox_loss": output["smpl_geometry_logs"]["smpl_silhouette_bbox_loss"],
                    "train_teacher/smpl_keypoint_2d_loss": output["smpl_geometry_logs"]["smpl_keypoint_2d_loss"],
                },
                prog_bar=False,
                logger=True,
                on_step=True,
                on_epoch=True,
                sync_dist=self._should_sync_dist(),
            )

        if self.global_step > 0 and self.global_step % self.hparams.vis_freq == 0 and self.global_rank == 0:
             try: self._log_train_images(   output['target_image'][0].detach(),
                                            output['rendered_image_enhance'][0].detach(),
                                            # output['rendered_image_noenhance'][0].detach(),
                                            None,
                                            uv_maps=None)
             except Exception as e: main_print(f"Logging train images failed: {e}")
        return total_loss
    def _log_train_images(self, target_views, rendered_views_enhance, rendered_views_noenhance, uv_maps=None):
            if self.logger and self.logdir:
                try:
                    rendered_views_enhance = rendered_views_enhance.clamp(0, 1).permute(0, 3, 1, 2)
                    # rendered_views_noenhance = rendered_views_noenhance.clamp(0, 1).permute(0, 3, 1, 2)
                    target_views = target_views.clamp(0, 1).permute(0, 3, 1, 2)
                    max_views_to_log = min(4, rendered_views_enhance.shape[0])
                    grid_rendered_enhance = torchvision.utils.make_grid(rendered_views_enhance[:max_views_to_log], nrow=max_views_to_log)
                    # grid_rendered_noenhance = torchvision.utils.make_grid(rendered_views_noenhance[:max_views_to_log], nrow=max_views_to_log)

                    grid_target = torchvision.utils.make_grid(target_views[:max_views_to_log], nrow=max_views_to_log)

                    images_to_combine = [grid_target]

                    # Implementation note.
                    images_to_combine.append(grid_rendered_enhance)

                    # Implementation note.
                    # images_to_combine.append(grid_rendered_noenhance)

                    grid_combined = torch.cat(images_to_combine, dim=-2)
                    log_path = os.path.join(self.logdir, 'train_vis', f'step_{self.global_step:08d}.png')
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    torchvision.utils.save_image(grid_combined, log_path)
                    # UV
                    if uv_maps:
                        self._save_uv_maps(uv_maps, "train", f"step_{self.global_step:06d}")
                except Exception as e: main_print(f"Error logging training image: {e}")
    
    def validation_step(self, batch, batch_idx):
        self.vae_encoder.eval()
        self.neck.eval()
        self.idol_decoder.eval()
        self.enhance.eval()
        self.dino_encoder.eval()
        self.smpl_param_encoder.eval()
        self.smpl_token_proj.eval()
        self.smpl_calibration_head.eval()
        debug_every = max(0, int(self.hparams.val_debug_every_n_batches))
        if self.global_rank == 0 and debug_every > 0 and batch_idx % debug_every == 0:
            scene_name = batch.get('scene_name', ['unknown'])
            if isinstance(scene_name, (list, tuple)):
                scene_name = scene_name[0]
            main_print(f"[val] batch {batch_idx} start, scene={scene_name}")

        start_time= time.time()
        with torch.no_grad(): output = self.forward(batch, is_train=False)
        end_time = time.time()
        inference_time = end_time - start_time
        self.validation_inference_times.append(inference_time)

        metric_interval = max(1, int(self.hparams.val_perceptual_metric_interval))
        compute_perceptual_metrics = batch_idx % metric_interval == 0

        _, log_dict_enhance, _, _ = self._calculate_losses_and_metrics(
            output['rendered_image_enhance'], output['target_image'], 
            output['raw_offsets_enhance'], output['scale_enhance'],output['sigma_enhance'],
            prefix="val_enhance/", face_masks=output.get('face_mask', None),
            hand_masks=output.get('hand_mask', None), head_masks=output.get('head_mask', None),
            domain_ids=output.get('data_domain_id', None),
            compute_perceptual_metrics=compute_perceptual_metrics,
        )
        # _, log_dict_noenhance, rendered_reshaped_for_fid_noenhance, target_reshaped_for_fid_noenhance, _, _ = self._calculate_losses_and_metrics(
        #     output['rendered_image_noenhance'], output['target_image'], 
        #     output['raw_offsets_noenhance'], output['scale_noenhance'],output['sigma_noenhance'],
        #     prefix="val_noenhance/"
        # )
        self.log_dict(log_dict_enhance, on_step=False, on_epoch=True, sync_dist=self._should_sync_dist())
        # self.log_dict(log_dict_noenhance, on_step=False, on_epoch=True, sync_dist=True)
        if bool(getattr(self.hparams, "log_teacher_dependency_stats", True)):
            self.log_dict(
                {
                    "val_teacher/enhance_scale": output["enhance_scale"],
                    "val_teacher/enhance_residual_abs": output["enhance_residual_abs"],
                    "val_teacher/refiner_scale": output["refiner_scale"],
                    "val_teacher/refiner_residual_abs": output["refiner_residual_abs"],
                    "val_teacher/projected_visibility_mean": output["projected_visibility_mean"],
                    "val_teacher/smpl_calibration_loss": output["smpl_calibration_loss"].detach(),
                    "val_teacher/smpl_blend_weight": output["smpl_blend_weight"],
                    "val_teacher/smpl_delta_abs": output["smpl_delta_abs"],
                    "val_teacher/smpl_geometry_loss": output["smpl_geometry_loss"].detach(),
                    "val_teacher/smpl_geometry_weight": output["smpl_geometry_logs"]["smpl_geometry_weight"],
                    "val_teacher/smpl_silhouette_bbox_loss": output["smpl_geometry_logs"]["smpl_silhouette_bbox_loss"],
                    "val_teacher/smpl_keypoint_2d_loss": output["smpl_geometry_logs"]["smpl_keypoint_2d_loss"],
                },
                on_step=False,
                on_epoch=True,
                sync_dist=self._should_sync_dist(),
            )

        # FID update is intentionally disabled here. Keeping the uint8 copies
        # around during validation wastes GPU memory at high resolution.
        # self.fid_metric.update(real_imgs_uint8, real=True)
        # self.fid_metric.update(fake_imgs_uint8, real=False)

        # self._save_high_psnr_images(output['rendered_image_enhance'].detach().cpu(), output['target_image'].detach().cpu(), batch, prefix='enhance_')
        # self._save_high_psnr_images_no(output['rendered_image_noenhance'].detach().cpu(), output['target_image'].detach().cpu(), batch, prefix='noenhance_')

        if batch_idx < 5 and self.global_rank == 0: 
            try: self._log_val_images(output['target_image'][0].detach(), output['rendered_image_enhance'][0].detach(), None, f"batch{batch_idx}",uv_maps=None )
            # try:    
            #     self._save_val_individual_views(
            #     target_views=output['target_image'][0],
            #     rendered_views=output['rendered_image_enhance'][0],
            #     batch=batch,
            #     batch_idx=batch_idx,
            #     target_indices=output.get('target_indices', None),
            #     prefix="render",
            #     )
            except Exception as e: main_print(f"Val image log error: {e}")

        if self.global_rank == 0 and debug_every > 0 and batch_idx % debug_every == 0:
            main_print(
                f"[val] batch {batch_idx} done in {inference_time:.3f}s, "
                f"perceptual_metrics={compute_perceptual_metrics}"
            )
    
    def on_validation_epoch_end(self):
        if self.global_rank == 0: # Only compute and log on rank 0
            try:
                # fid_score = self.fid_metric.compute()
                # self.log("val/fid_score_epoch", fid_score, on_epoch=True, prog_bar=True, sync_dist=False) # sync_dist=False as rank_zero ensures only one process logs
                # main_print(f"Epoch {self.current_epoch}: Validation FID = {fid_score.item()}")
                # #
                if self.validation_inference_times:
                    avg_time = sum(self.validation_inference_times) / len(self.validation_inference_times)
                    main_print(f"  - Average Inference Time: {avg_time:.4f} seconds")
                    self.validation_inference_times.clear() 
                    
            except Exception as e:
                main_print(f"Error computing FID: {e}")
                self.log("val/fid_score_epoch", float('nan'), on_epoch=True, prog_bar=True, sync_dist=False)
            finally:
                self.fid_metric.reset() # Reset metric for next epoch
                if self.hparams.empty_cache_after_validation and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    def _save_val_individual_views(
        self,
        target_views,
        rendered_views,
        batch,
        batch_idx,
        target_indices=None,
        prefix="enhance",
    ):
        'DiGS teacher model documentation.'
        if not self.logdir:
            return

        def to_nchw(x):
            x = x.detach().float().clamp(0, 1).cpu()
            if x.dim() == 4 and x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2).contiguous()
            return x

        target_views = to_nchw(target_views)
        rendered_views = to_nchw(rendered_views)

        scene_name = batch.get("scene_name", f"batch{batch_idx}")
        if isinstance(scene_name, (list, tuple)):
            scene_name = scene_name[0]
        if isinstance(scene_name, torch.Tensor):
            scene_name = str(scene_name.item())

        save_dir = os.path.join(
            self.logdir,
            "val_all_views",
            f"epoch_{self.current_epoch:04d}",
            f"batch_{batch_idx:04d}_{scene_name}",
        )
        os.makedirs(save_dir, exist_ok=True)

        num_views = rendered_views.shape[0]

        for i in range(num_views):
            if target_indices is not None:
                view_id = int(target_indices[i])
            else:
                view_id = i

            torchvision.utils.save_image(
                rendered_views[i],
                os.path.join(save_dir, f"{prefix}_view_{view_id:03d}.png"),
            )

            torchvision.utils.save_image(
                target_views[i],
                os.path.join(save_dir, f"target_view_{view_id:03d}.png"),
            )

        main_print(f"[val] Saved {num_views} individual views to: {save_dir}")
    def _log_val_images(self, target_views, rendered_views_enhance, rendered_views_noenhance,  suffix="", uv_maps=None):
        if self.logger and self.logdir:
            try:
                rendered_views_enhance = rendered_views_enhance.clamp(0,1).permute(0,3,1,2) 
                # rendered_views_noenhance = rendered_views_noenhance.clamp(0,1).permute(0,3,1,2)
                target_views = target_views.clamp(0,1).permute(0,3,1,2)   
                max_views_to_log = min(4, rendered_views_enhance.shape[0])
                grid = torchvision.utils.make_grid(torch.cat([target_views[:max_views_to_log], rendered_views_enhance[:max_views_to_log],], dim=0), nrow=max_views_to_log)
                # grid = torchvision.utils.make_grid(torch.cat([target_views[:max_views_to_log], rendered_views_enhance[:max_views_to_log],rendered_views_noenhance[:max_views_to_log]], dim=0), nrow=max_views_to_log)

                log_path = os.path.join(self.logdir, 'val_vis', f'epoch_{self.current_epoch:04d}_step_{self.global_step:08d}_{suffix}.png')
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                torchvision.utils.save_image(grid, log_path)
                # UV
                if uv_maps:
                    self._save_uv_maps(uv_maps, "val", suffix)
            except Exception as e: main_print(f"Error logging validation image: {e}")
    def _save_uv_maps(self, uv_maps, prefix, suffix):
        'DiGS teacher model documentation.'
        os.makedirs(os.path.join(self.logdir, 'uv_maps'), exist_ok=True)    
        
        for name, attr in uv_maps.items():
            if attr is None or name == 'output':
                continue
            
            # batch
            attr_np = attr[0].cpu().numpy()

            if name == 'rgbs':
                rgb_image = (attr_np.transpose(1, 2, 0).contiguous() * 255).astype(np.uint8)
                rgb_image = cv2.resize(rgb_image, (512, 512), interpolation=cv2.INTER_LINEAR)

                # rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(self.logdir, 'uv_maps', f'uv_{prefix}_{suffix}_{name}.png'), rgb_image)
            # else:
            # if len(attr_np.shape) > 2: #
            #         for i in range(attr_np.shape[0]):
            #             channel_img = attr_np[i]
            # # 0-255
            #             channel_img = cv2.normalize(channel_img, None, 255, 0, cv2.NORM_MINMAX, cv2.CV_8U)
            #             cv2.imwrite(os.path.join(self.logdir, 'uv_maps', f'uv_{prefix}_{suffix}_{name}_channel_{i}.png'), channel_img)
            # else: #
            #         channel_img = cv2.normalize(attr_np, None, 255, 0, cv2.NORM_MINMAX, cv2.CV_8U)
            #         cv2.imwrite(os.path.join(self.logdir, 'uv_maps', f'uv_{prefix}_{suffix}_{name}.png'), channel_img)
    def configure_optimizers(self):
        params_to_optimize = []
        main_print("Configuring optimizers...")

        # # --- DINO Encoder
        # if self.hparams.finetune_dino_encoder:
        #     params_to_optimize.append({
        # 'params': self.dino_encoder.parameters(), #
        #         'lr': self.hparams.dino_encoder_lr
        #     })
        if self.hparams.finetune_dino_encoder:
            params_to_optimize.append({'params': self.dino_encoder.parameters(), 'lr': self.hparams.dino_encoder_lr})
            main_print(f"DINO Encoder params added for fine-tuning with LR: {self.hparams.dino_encoder_lr}")
        else: 
            for param in self.dino_encoder.parameters(): param.requires_grad = False
            main_print("DINO Encoder FROZEN.")

        # VAE adaptor / encoder tail
        if self.hparams.finetune_vae_encoder:
            params_to_optimize.append({'params': self.vae_adaptor.parameters(), 'lr': self.hparams.vae_encoder_lr})
            main_print(f"VAE adaptor params added with LR: {self.hparams.vae_encoder_lr}")
        else:
            for param in self.vae_encoder.parameters():
                param.requires_grad = False
            for param in self.vae_adaptor.parameters():
                param.requires_grad = False
            main_print("VAE Encoder and adaptor FROZEN.")

        # Neck
        if self.hparams.finetune_neck:
            params_to_optimize.append({'params': self.neck.parameters(), 'lr': self.hparams.neck_lr})
            params_to_optimize.append({'params': self.neck_to_enhance_adapter.parameters(), 'lr': self.hparams.neck_lr})
            # params_to_optimize.append({'params': self.normal_encoder.parameters(), 'lr': self.hparams.neck_lr})
            # main_print(f"Normal Encoder params added with LR: {self.hparams.neck_lr}")
            main_print(f"Neck and neck-to-enhance adapter params added for fine-tuning with LR: {self.hparams.neck_lr}")
        else: 
            for param in self.neck.parameters(): param.requires_grad = False
            for param in self.neck_to_enhance_adapter.parameters(): param.requires_grad = False
            main_print("Neck FROZEN.")

        core_params, vithead, refiner = self._split_idol_decoder_parameters()

        if self.hparams.finetune_idol_decoder:
            params_to_optimize.append({'params': core_params, 'lr': self.hparams.idol_decoder_lr})
            main_print(f"IDOL Decoder core params added with LR: {self.hparams.idol_decoder_lr}")
        else:
            for param in core_params:
                param.requires_grad = False
            main_print("IDOL Decoder core FROZEN.")
        
        if vithead is not None:
            if self.hparams.finetune_idol_vithead:
                params_to_optimize.append({'params': vithead.parameters(), 'lr': self.hparams.idol_vithead_lr})
                main_print(f"IDOL Decoder VitHead params added with LR: {self.hparams.idol_vithead_lr}")
            else:
                for param in vithead.parameters():
                    param.requires_grad = False
                main_print("IDOL Decoder VitHead FROZEN.")

        if refiner is not None:
            if self.hparams.finetune_idol_refiner:
                params_to_optimize.append({'params': refiner.parameters(), 'lr': self.hparams.idol_refiner_lr})
                main_print(f"IDOL Decoder refiner params added with LR: {self.hparams.idol_refiner_lr}")
            else:
                for param in refiner.parameters():
                    param.requires_grad = False
                main_print("IDOL Decoder refiner FROZEN.")

        if self.decoder_texture_fusion is not None:
            if self.hparams.finetune_decoder_texture_fusion:
                params_to_optimize.append({
                    'params': self.decoder_texture_fusion.parameters(),
                    'lr': self.hparams.decoder_texture_fusion_lr,
                })
                main_print(
                    f"Decoder texture fusion params added with LR: "
                    f"{self.hparams.decoder_texture_fusion_lr}"
                )
            else:
                for param in self.decoder_texture_fusion.parameters():
                    param.requires_grad = False
                main_print("Decoder texture fusion FROZEN.")

        # Ensure we have at least one group to optimize
        if self.hparams.finetune_enhance:
            params_to_optimize.append({'params': self.enhance.parameters(), 'lr': self.hparams.enhance_lr})
            main_print(f"Enhance module params added for fine-tuning with LR: {self.hparams.enhance_lr}")
        else: 
            for param in self.enhance.parameters(): param.requires_grad = False
            main_print("Enhance module FROZEN.")

        smpl_params_to_optimize = []
        smpl_condition_trainable = bool(self.hparams.use_smpl_condition_token)
        smpl_calibration_trainable = bool(self.hparams.use_smpl_calibration)
        smpl_module_states = (
            (self.smpl_param_encoder, smpl_calibration_trainable),
            (self.smpl_token_proj, smpl_condition_trainable),
            (self.smpl_calibration_head, smpl_calibration_trainable),
        )
        for module, is_trainable in smpl_module_states:
            for param in module.parameters():
                param.requires_grad = is_trainable
                if is_trainable:
                    smpl_params_to_optimize.append(param)
            module.train(is_trainable)
        if smpl_params_to_optimize:
            params_to_optimize.append({
                'params': smpl_params_to_optimize,
                'lr': self.hparams.smpl_calibration_lr,
            })
            main_print(f"SMPL condition/calibration params added with LR: {self.hparams.smpl_calibration_lr}")
        else:
            main_print("SMPL condition/calibration modules FROZEN.")

        # Filter out groups with no grad required params
        actual_params_to_optimize = []
        for group in params_to_optimize:
            filtered_params = [p for p in group['params'] if p.requires_grad]
            if filtered_params:
                actual_params_to_optimize.append({'params': filtered_params, 'lr': group['lr']})
            else:
                main_print(f"Optimizer group for LR {group['lr']} had no params requiring grad, removing.")
        params_to_optimize = actual_params_to_optimize

        if not params_to_optimize:
             raise ValueError("No trainable parameters found. Check fine-tuning flags and requires_grad settings.")
        from lib.utils.train_util import get_obj_from_str
        optimizer_class = get_obj_from_str(self.hparams.optimizer_config.target)
        optimizer_kwargs = {k:v for k,v in self.hparams.optimizer_config.get('params', {}).items() if k != 'lr'}
        optimizer = optimizer_class(params_to_optimize, **optimizer_kwargs)
        main_print(f"Optimizer configured: {optimizer}")

        if self.hparams.scheduler_config and self.hparams.scheduler_config.get('target'):
            scheduler_class = get_obj_from_str(self.hparams.scheduler_config.target)
            scheduler_params = dict(self.hparams.scheduler_config.get('params', {}))
            if isinstance(scheduler_params.get("T_max"), str) and "${lightning.trainer.max_steps}" in scheduler_params["T_max"]:
                if self.trainer and hasattr(self.trainer, 'max_steps') and self.trainer.max_steps is not None:
                     scheduler_params["T_max"] = self.trainer.max_steps
                elif 'max_steps' in self.hparams.lightning.trainer: 
                     scheduler_params["T_max"] = self.hparams.lightning.trainer.max_steps
                else: 
                    main_print(f"Warning: Could not resolve scheduler T_max from trainer.max_steps.")
            scheduler = scheduler_class(optimizer, **scheduler_params)
            scheduler_interval = self.hparams.scheduler_config.get('interval', 'epoch')
            main_print(f"Scheduler configured: {scheduler_class} with interval {scheduler_interval}")
            return [optimizer], [{"scheduler": scheduler, "interval": scheduler_interval}]
        return optimizer
    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """
        This hook is called when saving a checkpoint.
        We use it to remove the frozen DINO backbone from the state_dict
        to reduce checkpoint file size.
        """
        # checkpoint['state_dict']
        state_dict = checkpoint['state_dict']
        keys_to_remove = []
        for k in state_dict.keys():
            if k.startswith("dino_encoder.dino_model."):
                keys_to_remove.append(k)
        
        if keys_to_remove:
            main_print(f"Removing {len(keys_to_remove)} keys from checkpoint state_dict (DINO backbone)...")
            for k in keys_to_remove:
                del state_dict[k]
    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # PTL checkpoint contains the full state dict, including VQVAE, Neck, and Decoder
        # We don't need to manually load sub-parts here if the PTL checkpoint is used.
        # However, we need to re-apply the finetuning logic for requires_grad and eval/train mode
        # because PTL's load_state_dict might overwrite these if they were part of the saved state.
        
        main_print("DiGSTeacherModel.on_load_checkpoint called. Re-applying finetuning grad requirements.")

        # --- Re-apply VAE adaptor finetuning logic ---
        if hasattr(self, 'vae_encoder'):
            is_train = self.hparams.finetune_vae_encoder
            main_print(f"  Setting VAE adaptor requires_grad to {is_train}.")
            for param in self.vae_encoder.parameters():
                param.requires_grad = False
            for param in self.vae_adaptor.parameters():
                param.requires_grad = is_train
            self.vae_encoder.eval()
            if is_train:
                self.vae_adaptor.train()
            else:
                self.vae_adaptor.eval()

        # --- Re-apply Neck finetuning logic ---
        if hasattr(self, 'neck'):
            is_train = self.hparams.finetune_neck
            main_print(f"  Setting Neck requires_grad to {is_train}.")
            for param in self.neck.parameters():
                param.requires_grad = is_train
            if hasattr(self, 'neck_to_enhance_adapter'):
                for param in self.neck_to_enhance_adapter.parameters():
                    param.requires_grad = is_train
                if is_train:
                    self.neck_to_enhance_adapter.train()
                else:
                    self.neck_to_enhance_adapter.eval()
            if is_train: self.neck.train()
            else: self.neck.eval()
        else:
            main_print("  Neck module not found during on_load_checkpoint.")

        # --- Re-apply IDOL Decoder finetuning logic ---
        if hasattr(self, 'idol_decoder'):
            self._apply_decoder_trainable_state(verbose=True)
        else:
            main_print("  IDOL Decoder module not found during on_load_checkpoint.")
        
        if hasattr(self, 'enhance'):
            is_train = self.hparams.finetune_enhance
            main_print(f"  Setting Enhance module requires_grad to {is_train}.")
            for param in self.enhance.parameters():
                param.requires_grad = is_train  
            if is_train: self.enhance.train()
            else: self.enhance.eval()
        else:
            main_print(" enhance module not found during on_load_checkpoint.")

        smpl_module_states = (
            ('smpl_param_encoder', bool(self.hparams.use_smpl_calibration)),
            ('smpl_token_proj', bool(self.hparams.use_smpl_condition_token)),
            ('smpl_calibration_head', bool(self.hparams.use_smpl_calibration)),
        )
        for module_name, is_trainable in smpl_module_states:
            module = getattr(self, module_name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = is_trainable
            module.train(is_trainable)

class SetupCallback(Callback):
    def __init__(self, resume, logdir, ckptdir, cfgdir, config):
        super().__init__()
        self.resume, self.logdir, self.ckptdir, self.cfgdir, self.config = resume, logdir, ckptdir, cfgdir, config
    
    def on_fit_start(self, trainer, pl_module):
        if getattr(trainer, "is_global_zero", True):
            for d in [self.logdir, self.ckptdir, self.cfgdir, os.path.join(self.logdir, 'train_vis'), os.path.join(self.logdir, 'val_vis')]:
                os.makedirs(d, exist_ok=True)
            main_print("Project config:")
            try:
                config_yaml = OmegaConf.to_yaml(self.config, resolve=True)
                main_print(config_yaml)
                with open(os.path.join(self.cfgdir, "project.yaml"), 'w') as f:
                    f.write(config_yaml)
            except Exception as e:
                main_print(f"Error saving config: {e}. Continuing without saving.")
            try:
                from lib.utils.sam2_head_mask_cache import prepare_sam2_head_mask_cache_for_datamodule
                prepare_sam2_head_mask_cache_for_datamodule(trainer.datamodule, log_fn=main_print)
            except Exception as e:
                main_print(f"[SAM2 head mask] Error while preparing head mask cache: {e}")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

class CodeSnapshot(Callback):
    def __init__(self, savedir, exclude_patterns=None):
        self.savedir = savedir
        self.exclude_patterns = exclude_patterns or ["*.mp4", "*.npy", "logs/*", "*.ckpt", ".git/*"]
        self.has_git = shutil.which('git') is not None

    @rank_zero_only
    def on_fit_start(self, trainer, pl_module):
        if not self.has_git:
            main_print("Code snapshot disabled (git not found).")
            return
        os.makedirs(self.savedir, exist_ok=True)
        main_print(f"Saving code snapshot to {self.savedir}...")
        try:
            # Using git to list all files, respecting .gitignore
            files = subprocess.check_output(
                ['git', 'ls-files', '.', ':!**/logs/*', ':!**/*.ckpt', ':!**/*.npy'],
                stderr=subprocess.PIPE, text=True
            ).splitlines()
            
            for f in files:
                target_path = os.path.join(self.savedir, f)
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                shutil.copy(f, target_path)
            main_print(f"Code snapshot saved ({len(files)} files).")
        except Exception as e:
            main_print(f"Error saving code snapshot: {e}")

class DynamicLRAdjuster(Callback):
    """
    A PyTorch Lightning callback that monitors the training loss for NaN or Inf values.
    If the loss becomes unstable for a specified number of consecutive steps (patience),
    it halves the learning rate of all optimizer parameter groups, saves an emergency
    recovery checkpoint, and stops the training by raising an exception.

    This helps to prevent training from failing completely and allows for graceful
    recovery by resuming from the saved checkpoint with a more stable learning rate.
    """
    def __init__(self, patience: int = 100, min_lr: float = 1e-8):
        """
        Args:
            patience (int): Number of consecutive unstable steps to wait before acting.
            min_lr (float): The minimum learning rate to reduce to.
        """
        super().__init__()
        self.patience = patience
        self.min_lr = min_lr
        self.patience_counter = 0

    def on_train_batch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs: dict, batch: any, batch_idx: int) -> None:
        loss = outputs.get('loss') if isinstance(outputs, dict) else outputs
        if loss is None:
            # The loss was not found in the outputs dict, can't check.
            return

        if not torch.isfinite(loss):
            self.patience_counter += 1
            main_print(f"\n[DynamicLRAdjuster] WARNING: Unstable loss (NaN or Inf) detected. Patience: {self.patience_counter}/{self.patience}")

            if self.patience_counter >= self.patience:
                main_print("\n" + "="*80)
                main_print("[DynamicLRAdjuster] ERROR: Patience exceeded for unstable loss.")
                main_print("Attempting recovery by reducing learning rates and saving a checkpoint.")
                
                # 1. Reduce Learning Rates
                optimizers = trainer.optimizers
                if not optimizers:
                    main_print("[DynamicLRAdjuster] No optimizers found to adjust.")
                
                for opt in optimizers:
                    for pg in opt.param_groups:
                        old_lr = pg.get('lr', 'N/A')
                        new_lr = max(old_lr * 0.5, self.min_lr)
                        pg['lr'] = new_lr
                        main_print(f"  - Param group LR reduced: {old_lr:.2e} -> {new_lr:.2e}")
                
                # 2. Save an emergency checkpoint
                if trainer.checkpoint_callback and hasattr(trainer.checkpoint_callback, 'dirpath'):
                    ckpt_dir = trainer.checkpoint_callback.dirpath
                    emergency_path = os.path.join(ckpt_dir, "emergency_nan_recovery.ckpt")
                    trainer.save_checkpoint(emergency_path)
                    
                    # 3. Raise an exception to stop training
                    raise RuntimeError(
                        f"Training stopped due to persistent unstable loss (NaN/Inf).\n"
                        f"An emergency checkpoint has been saved at:\n{emergency_path}\n"
                        f"This checkpoint contains the NEW, reduced learning rates.\n"
                        f"Please RESUME training from this emergency checkpoint."
                    )
                else:
                    raise RuntimeError(
                        f"Training stopped due to persistent unstable loss (NaN/Inf).\n"
                        f"Could not save an emergency checkpoint as the checkpoint callback was not found."
                    )
        else:
            # Reset counter if loss is stable
            if self.patience_counter > 0:
                main_print(f"[DynamicLRAdjuster] INFO: Loss has stabilized. Resetting patience counter.")
            self.patience_counter = 0

if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    parser = get_parser()
    opt, unknown = parser.parse_known_args()

    if not os.path.exists(opt.base):
         raise FileNotFoundError(f"Config file not found: {opt.base}")

    cfg_fname = os.path.basename(opt.base)
    cfg_name = os.path.splitext(cfg_fname)[0]
    exp_name = f"-{opt.name}" if opt.name else ""
    model_simple_name = "teacher_vae"

    logdir = os.path.join(opt.logdir, f"{model_simple_name}{exp_name}")

    config = OmegaConf.load(opt.base)
    lightning_config = config.get("lightning", OmegaConf.create())
    trainer_config = lightning_config.get("trainer", OmegaConf.create())

    if opt.is_debug:
        trainer_config['log_every_n_steps'] = 1
        logdir = os.path.join(opt.logdir, "debug", f"{model_simple_name}")
        config.dataset.params.batch_size = 2
        config.dataset.params.num_workers = 0
        main_print("--- RUNNING IN DEBUG MODE ---")

    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    codedir = os.path.join(logdir, "code")
    uv_maps_dir = os.path.join(logdir, "uv_maps")
    seed_everything(opt.seed, workers=True)

    main_print(f"Logging to {logdir}")
    main_print(f"Running on GPUs: {opt.gpus}")
    devices = [int(g) for g in opt.gpus.strip(",").split(',')] if isinstance(opt.gpus, str) else opt.gpus
    trainer_config['devices'] = devices
    trainer_config['num_nodes'] = opt.num_nodes

    config.model.params.logdir = logdir
    model = DiGSTeacherModel(**config.model.params)

    trainer_kwargs = dict()
    logger_name = f"{model_simple_name}{exp_name}"
    param_log = {'save_dir': opt.logdir, 'name': logger_name}
    trainer_kwargs["logger"] = [
        pl_loggers.TensorBoardLogger(**param_log),
        pl_loggers.CSVLogger(**param_log)
    ]
    
    default_ckpt_params = {
        "dirpath": ckptdir, "filename": "{epoch:02d}-{step:06d}",
        "verbose": True, "save_last": True, "every_n_train_steps": 5000, "save_top_k": -1
    }
    modelckpt_cfg = lightning_config.get("modelcheckpoint", OmegaConf.create())
    modelckpt_cfg = OmegaConf.merge(default_ckpt_params, modelckpt_cfg.get("params", {}))

    callbacks_cfg = {
        "setup_callback": {"target": "__main__.SetupCallback", "params": {"resume": opt.resume, "logdir": logdir, "ckptdir": ckptdir, "cfgdir": cfgdir, "config": config}},
        "checkpoint_callback": {"target": "pytorch_lightning.callbacks.ModelCheckpoint", "params": modelckpt_cfg},
        "learning_rate_logger": {"target": "pytorch_lightning.callbacks.LearningRateMonitor", "params": {"logging_interval": "step"}},
        "code_snapshot": {"target": "__main__.CodeSnapshot", "params": {"savedir": codedir}},
        "nan_adjuster": {"target": "__main__.DynamicLRAdjuster", "params": {"patience": 100}},
    }
    trainer_kwargs["callbacks"] = [instantiate_from_config(callbacks_cfg[cfg]) for cfg in callbacks_cfg]

    if len(devices) > 1 or opt.num_nodes > 1:
        trainer_kwargs["strategy"] = DDPStrategy(find_unused_parameters=True)
    
    trainer = Trainer(**trainer_config, **trainer_kwargs)
    trainer.logdir = logdir

    data = instantiate_from_config(config.dataset)

    main_print("Starting training...")
    ckpt_path = None
    if opt.resume and os.path.exists(opt.resume):
        ckpt_path = opt.resume
        main_print(f"Resuming training from checkpoint: {ckpt_path}")
    
    try:
        trainer.fit(model, datamodule=data, ckpt_path=ckpt_path)
    except Exception as e:
        main_print(f"\n !!! An error occurred during training: {e} !!! \n")
        import traceback
        traceback.print_exc()
        if trainer.global_rank == 0:
            emergency_ckpt_path = os.path.join(ckptdir, "emergency_ckpt_error.ckpt")
            trainer.save_checkpoint(emergency_ckpt_path)
            main_print(f"Saved emergency checkpoint to {emergency_ckpt_path}")
            raise e
    finally:
        main_print("Training finished.") 
