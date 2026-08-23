# Model Zoo

This repository does not ship pretrained weights.

Expected local paths used by the example configs:

| Asset | Example path | Notes |
| --- | --- | --- |
| Teacher checkpoint | `checkpoints/teacher.ckpt` | Trained with `configs/teacher.yaml` |
| Student checkpoint | `checkpoints/student.ckpt` | Trained with `configs/student_inpaint.yaml` |
| AutoencoderDC | `pretrained/vae_dc/` | Diffusers `from_pretrained` directory |
| SANA base checkpoint | `pretrained/Sana_Sprint_1.6B_1024px.pth` | Optional if training SANA backend from pretrained weights |
| DINOv3 repo | `pretrained/dinov3/` | Or set `DIGS_DINOV3_REPO` |
| DINOv3 weights | `pretrained/dinov3_vitb16.pth` | Or set `DIGS_DINOV3_WEIGHTS` |
| IDOL cache | `assets/idol_cache/cache_sub2/` | Gaussian initialization and UV assets such as `init_uv_smplx_newNeutral.npy`, `init_pcd_smplx_newNeutral.npy`, `init_lbsw_smplx_thu_newNeutral.npy`, and `smplx_uv.obj` |
| SMPL-X model | `lib/models/deformers/smplx/SMPLX/` | Download from the official SMPL-X license portal |
