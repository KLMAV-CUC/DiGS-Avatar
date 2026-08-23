"""Run DiGS student inference on a preprocessed sample batch.

The sample is expected to be a torch `.pt` dictionary using the same key names
as the training dataset. This keeps the public inference path deterministic and
avoids hiding dataset-specific preprocessing inside the model code.
"""

import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset


class SingleBatchDataset(Dataset):
    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self.batch


def add_batch_dim(sample):
    """Accept either one dataset item or an already-batched dictionary."""
    batched = {}
    for key, value in sample.items():
        if not torch.is_tensor(value):
            batched[key] = value
            continue
        if key in {"scene_id", "data_domain_id"}:
            batched[key] = value.reshape(1) if value.ndim == 0 else value
        elif value.ndim > 0:
            batched[key] = value.unsqueeze(0)
        else:
            batched[key] = value
    return batched


def parse_args():
    parser = argparse.ArgumentParser(description="Run DiGS inference on a preprocessed sample.")
    parser.add_argument("--config", default="configs/student_inpaint.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample", required=True, help="Path to a .pt dictionary produced by the dataset/preprocessor.")
    parser.add_argument("--output_dir", default="outputs/demo")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--already_batched", action="store_true")
    parser.add_argument("--precision", default="bf16-mixed")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    from student_inpaint_model import DiGSStudentInpaintModel

    config = OmegaConf.load(args.config)
    config.model.params.logdir = args.output_dir
    model = DiGSStudentInpaintModel(**config.model.params)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")

    sample = torch.load(args.sample, map_location="cpu", weights_only=False)
    if not isinstance(sample, dict):
        raise TypeError("Expected --sample to contain a dictionary batch.")
    batch = sample if args.already_batched else add_batch_dim(sample)

    loader = DataLoader(
        SingleBatchDataset(batch),
        batch_size=None,
        shuffle=False,
        num_workers=0,
    )

    accelerator = "gpu" if torch.cuda.is_available() and args.gpu.lower() != "cpu" else "cpu"
    devices = [int(args.gpu)] if accelerator == "gpu" else 1
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        precision=args.precision,
        logger=False,
        enable_checkpointing=False,
        limit_val_batches=1,
        num_sanity_val_steps=0,
    )
    trainer.validate(model, dataloaders=loader, verbose=False)
    print(f"Inference visualizations are saved under: {args.output_dir}")


if __name__ == "__main__":
    main()
