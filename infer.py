"""WeLike2Party inference.

Single pair:
    python infer.py --base_model models/Wan2.1-I2V-14B-480P --ckpt checkpoints/wl2p.safetensors \
        --ref_image examples/ref.png --driving_video examples/driving.mp4 --output outputs/result.mp4

Many pairs (CSV with columns key,ref_image,driving_video and optional fps), optionally sharded over GPUs:
    CUDA_VISIBLE_DEVICES=0 python infer.py ... --pairs_csv pairs.csv --output_dir outputs --shard 0 --num_shards 4
"""
import argparse
import csv
import os

import imageio.v2 as imageio
from diffsynth.utils.data import save_video
from PIL import Image

from wl2p import WL2PConfig, WL2PPipeline
from wl2p.pipeline import fit


def read_image(path):
    return Image.fromarray(imageio.imread(path)[..., :3])


def read_video(path, max_frames, sample_fps=None):
    """Returns (frames, fps). Frames are trimmed to the largest 4k+1 count <= max_frames.
    With sample_fps, the video is first resampled to that frame rate by nearest-frame picking."""
    reader = imageio.get_reader(path)
    src_fps = float(reader.get_meta_data().get("fps", 24))
    frames = []
    try:
        for frame in reader:
            frames.append(Image.fromarray(frame))
            if sample_fps is None and len(frames) >= max_frames:
                break
    finally:
        reader.close()
    fps = src_fps
    if sample_fps is not None and abs(sample_fps - src_fps) > 1e-3:
        step = src_fps / sample_fps
        idx = [int(round(i * step)) for i in range(max_frames)]
        frames = [frames[i] for i in idx if i < len(frames)]
        fps = sample_fps
    n = min(len(frames), max_frames)
    n = (n - 1) // 4 * 4 + 1
    if n < 5:
        raise ValueError(f"{path}: need at least 5 frames, got {len(frames)}")
    return frames[:n], fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_model", required=True, help="directory of Wan-AI/Wan2.1-I2V-14B-480P")
    ap.add_argument("--ckpt", required=True, help="WeLike2Party checkpoint (.safetensors)")
    ap.add_argument("--ref_image", help="reference image: the people to animate")
    ap.add_argument("--driving_video", help="driving video: the motion to transfer")
    ap.add_argument("--output", default="outputs/result.mp4")
    ap.add_argument("--pairs_csv", help="batch mode: CSV with columns key,ref_image,driving_video[,fps]")
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=WL2PConfig.num_inference_steps)
    ap.add_argument("--cfg", type=float, default=WL2PConfig.cfg_scale)
    ap.add_argument("--max_frames", type=int, default=WL2PConfig.max_frames)
    ap.add_argument("--sample_fps", type=float, default=None,
                    help="resample the driving video to this frame rate before use (default: keep its frames)")
    ap.add_argument("--fps", type=float, default=None, help="frame rate of the saved video (default: driving video's)")
    ap.add_argument("--quality", type=int, default=8, help="imageio mp4 quality, 1-10")
    ap.add_argument("--save_inputs", action="store_true",
                    help="also save the driving video and reference image as the model saw them")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if a.pairs_csv:
        with open(a.pairs_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        jobs = [(r["ref_image"], r["driving_video"], os.path.join(a.output_dir, r["key"] + ".mp4"),
                 float(r["fps"]) if r.get("fps") else None) for r in rows]
        jobs = [j for i, j in enumerate(jobs) if i % a.num_shards == a.shard]
    else:
        if not (a.ref_image and a.driving_video):
            ap.error("give --ref_image and --driving_video, or --pairs_csv")
        jobs = [(a.ref_image, a.driving_video, a.output, None)]

    pipe = WL2PPipeline(a.base_model, a.ckpt)
    for ref_path, drv_path, out_path, row_fps in jobs:
        if os.path.exists(out_path) and not a.overwrite:
            print(f"[skip] {out_path} exists", flush=True)
            continue
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        ref = read_image(ref_path)
        driving, src_fps = read_video(drv_path, a.max_frames, a.sample_fps)
        frames, driving_fitted = pipe(ref, driving, seed=a.seed, num_inference_steps=a.steps, cfg_scale=a.cfg)
        fps = a.fps or row_fps or max(1, round(src_fps))
        save_video(frames, out_path, fps=fps, quality=a.quality)
        if a.save_inputs:
            stem = os.path.splitext(out_path)[0]
            save_video(driving_fitted, stem + "_driving.mp4", fps=fps, quality=a.quality)
            fit(ref, *driving_fitted[0].size[::-1]).save(stem + "_ref.png")
        print(f"[done] {out_path}  {frames[0].size[0]}x{frames[0].size[1]}  {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
