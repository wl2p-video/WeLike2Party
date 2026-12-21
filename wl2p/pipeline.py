"""WeLike2Party inference pipeline built on DiffSynth-Studio's WanVideoPipeline."""
import os

import torch
from diffsynth.core import load_state_dict
from diffsynth.core.data.operators import ImageCropAndResize
from diffsynth.pipelines.wan_video import ModelConfig, PipelineUnit, WanVideoPipeline

from . import model
from .config import WL2PConfig

_CROP = ImageCropAndResize()
# Native Wan2.1-I2V units replaced by the two units below.
_REPLACED_UNITS = ("WanVideoUnit_ImageEmbedderVAE", "WanVideoUnit_ImageEmbedderFused",
                   "WanVideoUnit_ImageEmbedderCLIP")


def fit(image, height, width):
    """Resize-to-cover and center-crop a PIL image to (height, width). No stretching."""
    return _CROP.crop_and_resize(image, height, width)


def target_size(src_w, src_h, max_pixels, div=32):
    """(height, width) of the generated video for a driving video of size (src_w, src_h)."""
    w, h = int(src_w), int(src_h)
    if w * h > max_pixels:
        s = (w * h / max_pixels) ** 0.5
        h, w = int(h / s), int(w / s)
    return max(div, h // div * div), max(div, w // div * div)


class EncodeReferenceImage(PipelineUnit):
    """Reference image -> VAE latent on the finer reference grid + CLIP image tokens."""

    def __init__(self, cfg):
        super().__init__(input_params=("input_image", "height", "width", "tiled", "tile_size", "tile_stride"),
                         output_params=("ref_image_latents", "clip_feature"),
                         onload_model_names=("vae", "image_encoder"))
        self.cfg = cfg

    def process(self, pipe, input_image, height, width, tiled, tile_size, tile_stride):
        if input_image is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        rw, rh = model.ref_image_size(width, height, self.cfg.ref_short_side)
        img = pipe.preprocess_image(fit(input_image, rh, rw)).transpose(0, 1)
        z = pipe.vae.encode([img], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        # CLIP sees the uncropped reference image.
        clip = pipe.image_encoder.encode_image([pipe.preprocess_image(input_image).to(pipe.device)])
        return {"ref_image_latents": z.to(dtype=pipe.torch_dtype, device=pipe.device),
                "clip_feature": clip.to(dtype=pipe.torch_dtype, device=pipe.device)}


class EncodeDrivingVideo(PipelineUnit):
    """Driving video -> VAE latent, plus the gray-video latent used as image-condition filler."""

    def __init__(self):
        super().__init__(input_params=("tiled", "tile_size", "tile_stride"),
                         output_params=("driving_latents", "gray_latents"),
                         onload_model_names=("vae",))
        self._gray_cache = {}

    def _gray_latents(self, pipe, Ft, h, w, tiled, tile_size, tile_stride):
        """Native Wan2.1-I2V fills the image-condition channels of unknown frames with the VAE latent
        of an all-zero (mid-gray) video. Encode Ft+1 latent frames and drop the first one, which is
        the VAE's special single-frame block."""
        key = (Ft, h, w)
        if key not in self._gray_cache:
            px = torch.zeros(3, 4 * Ft + 1, h * 8, w * 8, device=pipe.device, dtype=pipe.torch_dtype)
            with torch.no_grad():
                zg = pipe.vae.encode([px], device=pipe.device, tiled=tiled, tile_size=tile_size,
                                     tile_stride=tile_stride)
            self._gray_cache[key] = zg[:, :, 1:Ft + 1].to(dtype=pipe.torch_dtype, device=pipe.device).contiguous()
        return self._gray_cache[key]

    def process(self, pipe, tiled, tile_size, tile_stride):
        frames = getattr(pipe, "_wl2p_driving_frames", None)
        if frames is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        z = pipe.vae.encode(pipe.preprocess_video(frames), device=pipe.device, tiled=tiled,
                            tile_size=tile_size, tile_stride=tile_stride)
        z = z.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"driving_latents": z,
                "gray_latents": self._gray_latents(pipe, z.shape[2], z.shape[3], z.shape[4],
                                                   tiled, tile_size, tile_stride)}


class WL2PPipeline:
    """Reference image (who) + driving video (motion) -> video of the reference people performing the motion."""

    def __init__(self, base_model_dir, checkpoint, cfg=None, device="cuda", torch_dtype=torch.bfloat16):
        self.cfg = cfg = cfg or WL2PConfig()
        b = base_model_dir
        tokenizer = os.path.join(b, "google", "umt5-xxl")
        kwargs = {"tokenizer_config": ModelConfig(path=tokenizer)} if os.path.isdir(tokenizer) else {}
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch_dtype, device=device,
            model_configs=[
                ModelConfig(path=[f"{b}/diffusion_pytorch_model-0000{i}-of-00007.safetensors" for i in range(1, 8)]),
                ModelConfig(path=f"{b}/models_t5_umt5-xxl-enc-bf16.pth"),
                ModelConfig(path=f"{b}/Wan2.1_VAE.pth"),
                ModelConfig(path=f"{b}/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"),
            ], **kwargs)
        pipe.units = [u for u in pipe.units if type(u).__name__ not in _REPLACED_UNITS]
        pipe.units += [EncodeReferenceImage(cfg), EncodeDrivingVideo()]
        pipe.model_fn = self._model_fn

        sd = load_state_dict(checkpoint)
        missing, unexpected = pipe.dit.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"{checkpoint}: unexpected keys (wrong checkpoint?): {unexpected[:5]}")
        print(f"[wl2p] loaded {len(sd)} tensors from {checkpoint} ({len(missing)} kept from the base model)",
              flush=True)
        self.pipe = pipe

    def _model_fn(self, dit=None, latents=None, timestep=None, context=None, clip_feature=None,
                  ref_image_latents=None, driving_latents=None, gray_latents=None, **kwargs):
        if ref_image_latents is None or driving_latents is None:
            raise ValueError("both a reference image and a driving video are required")
        return model.forward(dit, latents, ref_image_latents, driving_latents, gray_latents,
                             timestep, context, clip_feature, w_offset=self.cfg.w_offset)

    @torch.no_grad()
    def __call__(self, ref_image, driving_frames, seed=0, num_inference_steps=None, cfg_scale=None,
                 prompt=None, negative_prompt=None, tiled=True):
        """ref_image: PIL image at its native resolution (do not pre-resize it).
        driving_frames: list of PIL images, 4k+1 frames, all the same size.
        Returns (frames, driving_fitted): the generated frames and the driving frames as the model saw them."""
        cfg = self.cfg
        n = len(driving_frames)
        if n % 4 != 1:
            raise ValueError(f"the number of driving frames must be 4k+1, got {n}")
        H, W = target_size(*driving_frames[0].size, cfg.max_pixels)
        driving = [fit(f, H, W) for f in driving_frames]
        self.pipe._wl2p_driving_frames = driving
        try:
            frames = self.pipe(
                prompt=cfg.prompt if prompt is None else prompt,
                negative_prompt=cfg.negative_prompt if negative_prompt is None else negative_prompt,
                input_image=ref_image, num_frames=n, height=H, width=W, seed=seed,
                cfg_scale=cfg.cfg_scale if cfg_scale is None else cfg_scale,
                num_inference_steps=cfg.num_inference_steps if num_inference_steps is None else num_inference_steps,
                tiled=tiled)
        finally:
            self.pipe._wl2p_driving_frames = None
        return frames, driving
