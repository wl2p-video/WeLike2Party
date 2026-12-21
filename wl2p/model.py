"""Token-sequence assembly and DiT forward pass of WeLike2Party on Wan2.1-I2V-14B.

One denoising step sees three segments in a single token sequence:

    [ reference image (1 frame, finer grid) | target video (Ft frames) | driving video (Fv frames) ]

Each latent frame uses the native Wan2.1-I2V 36-channel layout:

    ch  0-15  latent      reference image / driving video: clean,  target: current x_t
    ch 16-19  mask        1 on condition frames, 0 on target frames
    ch 20-35  image cond  clean latent on condition frames, VAE latent of a gray video on target frames

The timestep is global (one value for the whole sequence), as in the pretrained model.
Only the target frames of the prediction are returned.
"""
import torch
from einops import rearrange

CLIP_TOKENS = 257  # Wan2.1-I2V cross-attention splits the context at this index


def ref_image_size(target_w, target_h, short_side):
    """(width, height) of the reference-image grid: same aspect ratio as the target, short side
    snapped to `short_side`, both sides multiples of 16."""
    px, ar = 16, target_w / target_h
    s = int(round(short_side / px)) * px
    if ar >= 1:
        return int(round(s * ar / px)) * px, s
    return s, int(round(s / ar / px)) * px


def build_input_36ch(latent, clean, is_cond, filler=None):
    """[latent16 | mask4 | imgcond16] -> [b, 36, F, h, w].
    `filler` fills the image-condition channels of non-condition frames."""
    b, _, F, h, w = latent.shape
    m = is_cond.to(latent.dtype).view(1, 1, F, 1, 1)
    img = clean * m
    if filler is not None:
        img = img + filler.to(img.dtype) * (1.0 - m)
    return torch.cat([latent, m.expand(b, 4, F, h, w), img], dim=1)


def _ref_image_freqs(dit, hr, wr, h, w, dev):
    """RoPE for the reference image: frame index 0, and its (hr, wr) grid positions rescaled
    into the target's (h, w) coordinate range, so both grids cover the same spatial extent."""
    f0, f1, f2 = dit.freqs[0].to(dev), dit.freqs[1].to(dev), dit.freqs[2].to(dev)
    oh = torch.angle(f1[1].to(torch.complex64)).double()
    ow = torch.angle(f2[1].to(torch.complex64)).double()
    hidx = torch.arange(hr, device=dev, dtype=torch.float64) * (h / hr)
    widx = torch.arange(wr, device=dev, dtype=torch.float64) * (w / wr)
    hf = torch.polar(torch.ones(hr, oh.numel(), device=dev, dtype=torch.float64), hidx[:, None] * oh[None, :])
    wf = torch.polar(torch.ones(wr, ow.numel(), device=dev, dtype=torch.float64), widx[:, None] * ow[None, :])
    return torch.cat([f0[0].view(1, 1, -1).expand(hr, wr, -1),
                      hf.to(f1.dtype).view(hr, 1, -1).expand(hr, wr, -1),
                      wf.to(f2.dtype).view(1, wr, -1).expand(hr, wr, -1)], dim=-1).reshape(hr * wr, 1, -1)


def _video_freqs(dit, Ft, Fv, h, w, w_offset, dev):
    """RoPE for [target | driving]: both start at frame index 1 (index 0 is the reference image);
    driving frame i has the same time index as target frame i, shifted by `w_offset` on the width axis."""
    f0, f1, f2 = dit.freqs[0].to(dev), dit.freqs[1].to(dev), dit.freqs[2].to(dev)
    if f2.shape[0] < w_offset + w:
        raise ValueError(f"w_offset {w_offset} + width {w} exceeds the RoPE table ({f2.shape[0]})")
    if f0.shape[0] < 1 + max(Ft, Fv):
        raise ValueError("video is too long for the RoPE table")
    head = torch.cat([f0[1:1 + Ft].view(Ft, 1, 1, -1).expand(Ft, h, w, -1),
                      f1[:h].view(1, h, 1, -1).expand(Ft, h, w, -1),
                      f2[:w].view(1, 1, w, -1).expand(Ft, h, w, -1)], dim=-1).reshape(Ft * h * w, 1, -1)
    vfr = torch.arange(Fv, device=dev) + 1
    tail = torch.cat([f0[vfr].view(Fv, 1, 1, -1).expand(Fv, h, w, -1),
                      f1[:h].view(1, h, 1, -1).expand(Fv, h, w, -1),
                      f2[w_offset:w_offset + w].view(1, 1, w, -1).expand(Fv, h, w, -1)], dim=-1).reshape(Fv * h * w, 1, -1)
    return torch.cat([head, tail], dim=0)


def forward(dit, x_t, ref_image_latents, driving_latents, gray_latents, timestep, context, clip_feature,
            w_offset):
    """Velocity prediction for the target frames.

    x_t                [b,16,Ft,H,W]   current noisy target latent
    ref_image_latents  [b,16,1,Hr,Wr]  clean, on the finer reference grid
    driving_latents    [b,16,Fv,H,W]   clean
    gray_latents       [1,16,Ft,H,W]   VAE latent of a gray video (image-condition filler)
    clip_feature       [b,257,1280]    CLIP embedding of the reference image
    """
    from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d

    if w_offset <= 0:
        raise ValueError("the released checkpoint requires w_offset > 0")
    Ft, Fv = x_t.shape[2], driving_latents.shape[2]
    if tuple(gray_latents.shape[2:]) != tuple(x_t.shape[2:]):
        raise ValueError(f"gray filler {tuple(gray_latents.shape)} does not match target {tuple(x_t.shape)}")
    dev = x_t.device
    gray_latents = gray_latents.to(device=dev, dtype=x_t.dtype)

    # 36-channel inputs. The reference image has its own spatial grid, so it is patchified
    # separately and joined with the video tokens at token level.
    video = torch.cat([x_t, driving_latents], dim=2)
    video_cond = torch.zeros(Ft + Fv, dtype=torch.bool, device=dev)
    video_cond[Ft:] = True
    filler = torch.zeros_like(video)
    filler[:, :, :Ft] = gray_latents
    x36_video = build_input_36ch(video, video, video_cond, filler=filler)
    x36_ref = build_input_36ch(ref_image_latents, ref_image_latents,
                               torch.ones(1, dtype=torch.bool, device=dev))

    tvec = timestep.flatten().to(dtype=x36_video.dtype, device=dev)
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, tvec))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    context = torch.cat([dit.img_emb(clip_feature), dit.text_embedding(context)], dim=1)

    xr = dit.patchify(x36_ref)      # [b,dim,1,hr,wr]
    xv = dit.patchify(x36_video)    # [b,dim,Ft+Fv,h,w]
    hr, wr = xr.shape[3], xr.shape[4]
    h, w = xv.shape[3], xv.shape[4]
    if abs(h / hr - w / wr) >= 0.05:
        raise ValueError(f"reference grid {hr}x{wr} and target grid {h}x{w} have different aspect ratios")
    x = torch.cat([rearrange(xr, "b c f hh ww -> b (f hh ww) c"),
                   rearrange(xv, "b c f hh ww -> b (f hh ww) c")], dim=1).contiguous()
    freqs = torch.cat([_ref_image_freqs(dit, hr, wr, h, w, dev),
                       _video_freqs(dit, Ft, Fv, h, w, w_offset, dev)], dim=0)

    for block in dit.blocks:
        x = block(x, context, t_mod, freqs)
    x = dit.head(x, t)
    start = hr * wr
    return dit.unpatchify(x[:, start:start + Ft * h * w], (Ft, h, w))
