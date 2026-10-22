# **DiGS-Avatar: Single-Image Animatable 3D Human Reconstruction via UV-Space Diffusion**

<p align="center">
  <b>Jiakun Li</b>, Li Fang, Hao Zhu, Fei Hu, Long Ye, Yuan Zhang, Jinyao Yan
</p>

<p align="center">
  <b>ECCV 2026</b>
</p>

<p align="center">
  <a href="https://github.com/KLMAV-CUC/DiGS-Avatar"><img src="https://img.shields.io/badge/Code-GitHub-black?logo=github"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
  <!-- Replace the link below when the paper/project page is available. -->
  <!-- <a href="YOUR_PAPER_URL"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b"></a> -->
  <!-- <a href="YOUR_PROJECT_PAGE"><img src="https://img.shields.io/badge/Project-Website-0073e6"></a> -->
</p>


---

## **Abstract**

Single-image 3D human reconstruction often suffers from over-smoothed textures and geometric inconsistencies. While diffusion models improve generative quality, their reliance on multi-view synthesis prior to 3D reconstruction is computationally expensive and prone to view inconsistency.

We propose **DiGS-Avatar**, which reformulates single-image 3D human reconstruction as an efficient **UV-latent completion** task. A multi-view teacher provides geometry-aligned pseudo-ground-truth UV latents to supervise a single-view diffusion student. We further introduce **Geometry-Aligned Semantic Aggregation (GASA)** to inject high-level appearance features into the geometry-consistent UV representation, which is finally decoded into canonical 3D Gaussian primitives.

DiGS-Avatar produces photorealistic and fully animatable 3D avatars from a single image in **0.71 seconds**, while achieving strong reconstruction quality and zero-shot generalization.

---

## 💻 **Code Release**

### Installation

```bash
git clone https://github.com/KLMAV-CUC/DiGS-Avatar.git
cd DiGS-Avatar

pip install -r requirements.txt
pip install -e .
```

Please additionally install the Gaussian rasterizer used by the renderer.

### Required Assets

The repository does **not** redistribute datasets or third-party licensed model files. Please prepare the following assets before training or inference:

- **SMPL-X** model files
- **DINOv3** weights
- **SANA VAE (AutoencoderDC)** checkpoint
- **SANA** diffusion checkpoint
- **IDOL Gaussian initialization cache**
- DiGS-Avatar teacher/student checkpoints, if using pretrained inference

We use the **VAE provided by SANA (AutoencoderDC)** as the latent encoder. Please download the corresponding SANA VAE checkpoint together with the SANA diffusion weights, and update the corresponding paths in `configs/` before running the code.

### Pretrained Checkpoints

- **Student checkpoint**: [Google Drive](https://drive.google.com/file/d/1r4S8JQgAT8ARrjG2VDjxxb6YS0CYwr0U/view?usp=sharing)

Download the student checkpoint and place it at `checkpoints/student.ckpt` before running inference.

### Data Preparation

```bash
bash data_processing/process_datasets.sh
```

### Train Teacher

```bash
python scripts/train_teacher.py \
  --config configs/teacher.yaml \
  --gpus 0, \
  --name teacher
```

### Export Teacher UV Features

```bash
python scripts/export_gt_uv.py \
  --config configs/teacher.yaml \
  --resume checkpoints/teacher.ckpt \
  --output_dir GT_uv/train \
  --split train \
  --gpus 0
```

### Train Student

```bash
python scripts/train_student.py \
  --config configs/student_inpaint.yaml \
  --gpus 0, \
  --name student
```

### Inference

```bash
python scripts/infer.py \
  --config configs/student_inpaint.yaml \
  --checkpoint checkpoints/student.ckpt \
  --sample data/examples/sample_batch.pt \
  --output_dir outputs/demo \
  --gpu 0
```

---

## 📝 **Citation**

If you find our work useful, please consider citing:

```bibtex
@inproceedings{li2026digsavatar,
  title     = {DiGS-Avatar: Single-Image Animatable 3D Human Reconstruction via UV-Space Diffusion},
  author    = {Li, Jiakun and Fang, Li and Zhu, Hao and Hu, Fei and Ye, Long and Zhang, Yuan and Yan, Jinyao},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

---

## 📚 **Acknowledgements**

This project is built upon several excellent open-source projects, including:

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [SMPL-X](https://smpl-x.is.tue.mpg.de/)
- [IDOL](https://github.com/yiyuzhuang/IDOL)
- [SANA](https://github.com/NVlabs/Sana) — diffusion backbone and VAE (AutoencoderDC)
- [DINOv3](https://github.com/facebookresearch/dinov3)

We thank the authors for their excellent work and contributions to the open-source community.


---

## **License**

This project is released under the **MIT License**. See [LICENSE](./LICENSE) for details.

Third-party models, datasets, and assets are subject to their own licenses and terms of use.
