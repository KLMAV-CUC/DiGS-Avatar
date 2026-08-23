# Security And Release Checklist

Before publishing:

1. Run `python scripts/sanitize_check.py --root .`.
2. Confirm that no checkpoints, datasets, generated UV features, or SMPL-X model files are staged.
3. Keep all paths in configs relative or documented as user-provided placeholders.
4. Do not commit API tokens, private dataset URLs, private reviewer material, or personal machine paths.

The `.gitignore` excludes the expected large/private directories:

- `data/`
- `processed_data/`
- `GT_uv/`
- `assets/idol_cache/`
- `pretrained/`
- `checkpoints/`
- `logs/`
- `outputs/`
- `lib/models/deformers/smplx/SMPLX/`
