from dataclasses import dataclass


@dataclass(frozen=True)
class WL2PConfig:
    """Settings of the released WeLike2Party checkpoint. They are part of the model:
    the checkpoint was trained with these values, so change them only for experiments."""

    # Target video budget: the output keeps the driving video's aspect ratio, is resized so
    # that height * width <= max_pixels, and both sides are floored to a multiple of 32.
    max_pixels: int = 480 * 832
    # The reference image is encoded on its own, finer grid whose short side is this many pixels.
    ref_short_side: int = 720
    # Driving-video tokens share the time index of the target frame they control and are
    # shifted by this many positions on the RoPE width axis ("side by side" placement).
    w_offset: int = 120
    prompt: str = "People in the video are doing actions."
    negative_prompt: str = ""
    num_inference_steps: int = 40
    cfg_scale: float = 5.0
    max_frames: int = 81
