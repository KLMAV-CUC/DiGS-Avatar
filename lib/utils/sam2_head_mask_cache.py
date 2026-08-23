import hashlib
import os

import cv2
import numpy as np
import torch


def _log(log_fn, message):
    if log_fn is not None:
        log_fn(message)


def _normalize_source_id(source_id):
    source_id = str(source_id)
    if os.path.isabs(source_id):
        return os.path.normpath(source_id)
    return os.path.normpath(os.path.abspath(source_id))


def _safe_stem(source_id):
    stem = os.path.splitext(os.path.basename(str(source_id)))[0] or "frame"
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)
    return stem[:80]


def mask_cache_path(source_id, cache_dir):
    normalized = _normalize_source_id(source_id)
    digest = hashlib.sha1(normalized.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return os.path.join(cache_dir, f"{_safe_stem(source_id)}_{digest}.png")


def cached_mask_exists(source_id, cache_dir):
    return os.path.exists(mask_cache_path(source_id, cache_dir))


def _to_rgb_uint8(image):
    if image is None:
        return None
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.transpose(image, (1, 2, 0))
    if image.ndim != 3:
        return None
    if image.shape[-1] == 4:
        alpha = image[..., 3:4]
        image = image[..., :3]
        if alpha.dtype != np.float32 and alpha.dtype != np.float64:
            alpha = alpha.astype(np.float32) / 255.0
        image = image * np.clip(alpha, 0.0, 1.0) + 255.0 * (1.0 - np.clip(alpha, 0.0, 1.0))
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    else:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.max() <= 1.5:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(image)


def read_rgb_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[-1] == 4:
        alpha_zero = image[..., 3] == 0
        image[alpha_zero] = [255, 255, 255, 255]
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB)
    else:
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB)
    return image


def load_cached_head_mask(source_id, cache_dir, output_size=None):
    mask_path = mask_cache_path(source_id, cache_dir)
    if not os.path.exists(mask_path):
        return None
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if output_size is not None:
        height, width = int(output_size[0]), int(output_size[1])
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.float32)
    return torch.from_numpy(mask[..., None])


class Sam2HeadMaskGenerator:
    def __init__(
        self,
        checkpoint=None,
        model_cfg=None,
        device="cuda",
        prompt_box=(0.30, 0.02, 0.70, 0.36),
        multimask_output=True,
        mask_threshold=0.5,
        strict=False,
        log_fn=print,
    ):
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self.device = device
        if prompt_box is None:
            prompt_box = (0.30, 0.02, 0.70, 0.36)
        self.prompt_box = tuple(float(v) for v in prompt_box)
        if len(self.prompt_box) != 4:
            raise ValueError("prompt_box must contain four normalized values: [x0, y0, x1, y1].")
        self.multimask_output = bool(multimask_output)
        self.mask_threshold = float(mask_threshold)
        self.strict = bool(strict)
        self.log_fn = log_fn
        self._predictor = None
        self._load_error = None

    def _load_predictor(self):
        if self._predictor is not None or self._load_error is not None:
            return
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except Exception as exc:
            self._load_error = f"SAM2 import failed: {exc}"
            _log(self.log_fn, f"[SAM2 head mask] {self._load_error}")
            if self.strict:
                raise RuntimeError(self._load_error) from exc
            return

        try:
            device = self.device
            if str(device).startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"
                _log(self.log_fn, "[SAM2 head mask] CUDA is unavailable; using CPU for SAM2.")

            if self.model_cfg and self.checkpoint:
                sam2_model = build_sam2(self.model_cfg, self.checkpoint, device=device)
                self._predictor = SAM2ImagePredictor(sam2_model)
            elif self.checkpoint and hasattr(SAM2ImagePredictor, "from_pretrained"):
                try:
                    self._predictor = SAM2ImagePredictor.from_pretrained(self.checkpoint, device=device)
                except TypeError:
                    self._predictor = SAM2ImagePredictor.from_pretrained(self.checkpoint)
                    if hasattr(self._predictor, "model"):
                        self._predictor.model.to(device)
            else:
                raise RuntimeError(
                    "Please set sam2_model_cfg and sam2_checkpoint, or use a SAM2ImagePredictor.from_pretrained id."
                )
            _log(self.log_fn, "[SAM2 head mask] SAM2 predictor loaded.")
        except Exception as exc:
            self._load_error = f"SAM2 predictor init failed: {exc}"
            _log(self.log_fn, f"[SAM2 head mask] {self._load_error}")
            if self.strict:
                raise RuntimeError(self._load_error) from exc

    def is_available(self):
        self._load_predictor()
        return self._predictor is not None

    def _prompt_box_pixels(self, height, width):
        x0, y0, x1, y1 = self.prompt_box
        x0 = int(np.clip(x0, 0.0, 1.0) * width)
        y0 = int(np.clip(y0, 0.0, 1.0) * height)
        x1 = int(np.clip(x1, 0.0, 1.0) * width)
        y1 = int(np.clip(y1, 0.0, 1.0) * height)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        x1 = max(x1, x0 + 1)
        y1 = max(y1, y0 + 1)
        return np.array([x0, y0, x1, y1], dtype=np.float32)

    def __call__(self, image):
        image = _to_rgb_uint8(image)
        if image is None or not self.is_available():
            return None
        height, width = image.shape[:2]
        box = self._prompt_box_pixels(height, width)
        try:
            with torch.inference_mode():
                self._predictor.set_image(image)
                masks, scores, _ = self._predictor.predict(
                    box=box,
                    multimask_output=self.multimask_output,
                )
        except Exception as exc:
            _log(self.log_fn, f"[SAM2 head mask] SAM2 predict failed: {exc}")
            if self.strict:
                raise
            return None

        masks = np.asarray(masks)
        scores = np.asarray(scores).reshape(-1) if scores is not None else np.array([])
        while masks.ndim > 3:
            masks = masks[0]
        if masks.ndim == 2:
            mask = masks
        elif masks.ndim == 3:
            best_idx = int(np.argmax(scores)) if scores.size == masks.shape[0] else 0
            mask = masks[best_idx]
        else:
            return None
        mask = (mask > self.mask_threshold).astype(np.uint8) * 255
        if mask.sum() == 0:
            return None
        return mask


def ensure_sam2_head_mask(
    source_id,
    cache_dir,
    generator=None,
    image=None,
    overwrite=False,
):
    os.makedirs(cache_dir, exist_ok=True)
    target_path = mask_cache_path(source_id, cache_dir)
    if os.path.exists(target_path) and not overwrite:
        return target_path, "exists"
    if generator is None:
        return None, "missing_generator"
    if image is None:
        if not os.path.exists(str(source_id)):
            return None, "missing_source"
        image = read_rgb_image(source_id)
    else:
        image = _to_rgb_uint8(image)
    if image is None:
        return None, "missing_source"
    mask = generator(image)
    if mask is None:
        return None, "failed"
    cv2.imwrite(target_path, mask)
    return target_path, "generated"


def load_or_create_sam2_head_mask(
    source_id,
    cache_dir,
    output_size,
    generator=None,
    image=None,
    overwrite=False,
):
    if overwrite or not cached_mask_exists(source_id, cache_dir):
        ensure_sam2_head_mask(
            source_id,
            cache_dir,
            generator=generator,
            image=image,
            overwrite=overwrite,
        )
    return load_cached_head_mask(source_id, cache_dir, output_size=output_size)


def prepare_sam2_head_mask_cache_for_datamodule(datamodule, log_fn=print):
    if datamodule is None or not hasattr(datamodule, "datasets"):
        _log(log_fn, "[SAM2 head mask] Datamodule has no instantiated datasets yet; skip cache build.")
        return
    for split_name, dataset in datamodule.datasets.items():
        if hasattr(dataset, "build_sam2_head_mask_cache"):
            dataset.build_sam2_head_mask_cache(log_fn=log_fn, split_name=split_name)
