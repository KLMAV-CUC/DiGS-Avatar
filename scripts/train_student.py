"""Launch student UV-diffusion training."""

import argparse
import runpy
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Train the DiGS single-view diffusion student.")
    parser.add_argument("--config", default="configs/student_inpaint.yaml", help="Path to the student config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
    parser.add_argument("--gpus", default="0,", help="GPU ids in Lightning format, e.g. '0,' or '0,1,'.")
    parser.add_argument("--num_nodes", default="1", help="Number of distributed training nodes.")
    parser.add_argument("--name", default="", help="Experiment name suffix.")
    parser.add_argument("--logdir", default="logs", help="Logging directory.")
    parser.add_argument("--seed", default="42", help="Random seed.")
    parser.add_argument("--is_debug", action="store_true", help="Enable debug mode in the training entry.")
    return parser.parse_known_args()


def main():
    args, unknown = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    train_entry = repo_root / "student_inpaint_model.py"

    sys.path.insert(0, str(repo_root))
    argv = [
        str(train_entry),
        "-b",
        args.config,
        "--gpus",
        args.gpus,
        "--num_nodes",
        str(args.num_nodes),
        "--logdir",
        args.logdir,
        "--seed",
        str(args.seed),
    ]
    if args.resume:
        argv += ["--resume", args.resume]
    if args.name:
        argv += ["--name", args.name]
    if args.is_debug:
        argv += ["--is_debug"]
    argv += unknown

    sys.argv = argv
    runpy.run_path(str(train_entry), run_name="__main__")


if __name__ == "__main__":
    main()
