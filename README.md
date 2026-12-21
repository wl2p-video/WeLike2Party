# WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation

Inference code for WeLike2Party (WL2P). Given a **reference image** of one or more people and a
**driving video**, the model generates a video in which the people of the reference image perform
the motion of the driving video. No pose estimation, masks, or other preprocessing is needed:
the driving video is used as is.

[Project page](https://wl2p-video.github.io/) · [Paper](https://arxiv.org/abs/2609.36937) · [Model](https://huggingface.co/wl2p-video/WeLike2Party) · [MotionTwin dataset](https://huggingface.co/datasets/wl2p-video/MotionTwin)

## How it works

WL2P fine-tunes [Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P). At every
denoising step the DiT sees one token sequence:

```
[ reference image | target video | driving video ]
```

- The reference image is encoded on its own, finer grid (short side 720 px) and its positions are
  rescaled onto the target's coordinate range.
- Each driving frame shares the time index of the target frame it controls and is shifted on the
  width axis of the positional encoding, as if it were placed next to the target.
- Condition frames are marked with the mask channels of the native Wan2.1-I2V input, so the
  pretrained input layout is kept unchanged.

The code is in `wl2p/model.py` (sequence assembly and forward pass) and `wl2p/pipeline.py`
(encoding of the inputs and the sampling loop, built on
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)).

## Setup

```bash
conda create -n wl2p python=3.11 -y && conda activate wl2p
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Tested with Python 3.11, torch 2.7.0 (CUDA 12.8), and `diffsynth==2.0.14`.

Download the base model and the WL2P checkpoint:

```bash
huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir models/Wan2.1-I2V-14B-480P
huggingface-cli download wl2p-video/WeLike2Party wl2p.safetensors --local-dir checkpoints
```

## Inference

```bash
python infer.py \
  --base_model models/Wan2.1-I2V-14B-480P \
  --ckpt checkpoints/wl2p.safetensors \
  --ref_image path/to/reference.png \
  --driving_video path/to/driving.mp4 \
  --output outputs/result.mp4
```

Batch mode takes a CSV with the columns `key,ref_image,driving_video` (and optionally `fps`) and
writes `<output_dir>/<key>.mp4`. Use `--shard` and `--num_shards` to split the list over GPUs:

```bash
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python infer.py --base_model models/Wan2.1-I2V-14B-480P \
    --ckpt checkpoints/wl2p.safetensors --pairs_csv pairs.csv --output_dir outputs \
    --shard $g --num_shards 4 &
done; wait
```

### Inputs and outputs

| | |
|---|---|
| Reference image | Any resolution; pass the original file. It is cropped to the driving video's aspect ratio and encoded at a short side of 720 px. The number and left-to-right order of people should match the driving video. |
| Driving video | Up to 81 frames are used (the largest `4k+1` count). `--sample_fps` resamples the video first. |
| Output | Same aspect ratio as the driving video, at most 480×832 pixels in area, sides floored to multiples of 32. Saved at the driving video's frame rate unless `--fps` is given. |
| Sampling | 40 steps, classifier-free guidance 5.0, seed 0 (`--steps`, `--cfg`, `--seed`). |
| Video file | H.264 mp4, imageio quality 8 (`--quality`). |

The results on the project page use 81-frame driving clips at 16 fps.

### Reproducing the project-page results

The videos on the project page were generated with a FlashAttention-4 attention kernel, which
runs only on NVIDIA Blackwell GPUs. This repository uses DiffSynth-Studio's default attention, so
the same inputs and seed give the same content but not bit-identical frames (about 30 dB PSNR
against the published videos). With the default attention, the output is deterministic for a
fixed seed.

## Citation

```bibtex
@article{lee2026welike2party,
  title   = {WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation},
  author  = {Lee, Sangeyl and Shin, Seunghyun and Park, Seungho and Jeon, Wooseok and Jeon, Hae-Gon},
  journal = {arXiv preprint arXiv:2609.36937},
  year    = {2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). The model weights and the MotionTwin
dataset are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for
non-commercial research use.

## Acknowledgements

This code builds on [Wan2.1](https://github.com/Wan-Video/Wan2.1) and
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio).
