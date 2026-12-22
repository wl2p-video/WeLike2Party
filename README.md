<p align="center">
  <a href="https://wl2p-video.github.io/"><img src="assets/wordmark.png" width="385" alt="WeLike2Party!"></a>
  <br>
  <strong>In-Context Motion Transfer for Multi-Human Image Animation</strong>
  <br>
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://wl2p-video.github.io/"><strong>Project page</strong></a> &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2609.36937"><strong>Paper</strong></a> &nbsp;·&nbsp; <a href="https://huggingface.co/wl2p-video/WeLike2Party"><strong>Model weights</strong></a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/wl2p-video/MotionTwin"><strong>MotionTwin dataset</strong></a>
</p>

<p align="center">
  <a href="https://wl2p-video.github.io/#results"><img src="assets/transfer.webp" width="100%" alt="Five people in the reference image follow the dance in the driving video. The generated result is on the right."></a>
</p>

<p align="center">
<a href="https://scholar.google.com/citations?user=gA4sNvcAAAAJ&hl=en">Sangeyl Lee</a><sup>1</sup>,
<a href="https://www.seunghyunshin.com/index.html">Seunghyun Shin</a><sup>2</sup>,
<a href="https://shoxedqbbb.github.io/">Seungho Park</a><sup>1</sup>,
<a href="https://vvsjeon.github.io/">Wooseok Jeon</a><sup>1</sup>,
<a href="https://sites.google.com/site/hgjeoncv/team">Hae-Gon Jeon</a><sup>1&dagger;</sup>
<br>
<sup>1</sup>Department of Artificial Intelligence, Yonsei University
<sup>2</sup>AI Graduate School, GIST
<br>
<sup>&dagger;</sup>Corresponding author
</p>

---

## 📢 News

- **[2026-12]** Our paper was accepted at **ICLR 2027**.
- **[2026-12]** Inference code, the checkpoint, and the **MotionTwin** dataset are released.

---

## 🔍 Overview

**WeLike2Party!** (WL2P) animates the people of a reference image using the motion of a driving video. When two dancers cross paths, the model has to keep each person's appearance attached to the right movement. It learns this correspondence from pairs of videos that share the same motion and camera path.

<details>
<summary>More motion transfer examples from the paper</summary>
<p align="center">
  <img src="assets/teaser.png" width="100%" alt="WeLike2Party! examples with different numbers of people">
</p>
</details>

**Key contributions**

1. **In-context motion transfer**: the model reads the driving video directly, so inference needs no pose estimation, masks, or other preprocessing.
2. **Reference Asymmetric RoPE Conditioning (RARC)**: the reference image is encoded on a finer grid than the video, which preserves small details in faces and hands.
3. **Identity Binding Supervision (IBS)**: teaches the model which person of the reference image follows which person of the driving video.
4. **MotionTwin dataset**: 14,427 pairs of synthetic videos in which different people perform the same motion under the same camera path.

Built on top of [Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P).

<p align="center">
  <img src="assets/framework.png" width="100%" alt="WeLike2Party! training and inference architecture">
</p>

At every denoising step the DiT sees one token sequence:

```
[ reference image | target video | driving video ]
```

- The reference image is encoded on its own, finer grid (short side 720 px) and its positions are rescaled onto the target's coordinate range.
- Each driving frame shares the time index of the target frame it controls and is shifted on the width axis of the positional encoding, as if it were placed next to the target.
- Condition frames are marked with the mask channels of the native Wan2.1-I2V input, so the pretrained input layout is kept unchanged.

| File | Purpose |
|---|---|
| `infer.py` | Command-line inference (single pair or batch) |
| `wl2p/model.py` | Token-sequence assembly and DiT forward pass |
| `wl2p/pipeline.py` | Input encoding and the sampling loop, built on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) |
| `wl2p/config.py` | Default settings |

---

## ⚙️ Installation

```bash
git clone https://github.com/wl2p-video/WeLike2Party.git
cd WeLike2Party
conda create -n wl2p python=3.11 -y
conda activate wl2p

# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Tested with Python 3.11, torch 2.7.0 (CUDA 12.8), and `diffsynth==2.0.14`.

---

## 📦 Download Pretrained Weights

We use [Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) as the diffusion backbone.

```bash
# 1) Wan2.1-I2V-14B-480P (T5 text encoder, CLIP image encoder, VAE, DiT)
huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P \
    --local-dir models/Wan2.1-I2V-14B-480P

# 2) WeLike2Party checkpoint
huggingface-cli download wl2p-video/WeLike2Party wl2p.safetensors \
    --local-dir checkpoints
```

After downloading, the directories should look like:

```
models/
└── Wan2.1-I2V-14B-480P/
    ├── diffusion_pytorch_model-0000{1..7}-of-00007.safetensors
    ├── models_t5_umt5-xxl-enc-bf16.pth
    ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
    ├── Wan2.1_VAE.pth
    └── google/umt5-xxl/
checkpoints/
└── wl2p.safetensors
```

| File | Size | Description |
|---|---|---|
| `wl2p.safetensors` | 8.4 GB | Fine-tuned DiT tensors of WeLike2Party. It is loaded on top of Wan2.1-I2V-14B-480P and is not a standalone model. |

---

## 🚀 Inference

### 1️⃣ Single pair

`infer.py` takes a reference image (`--ref_image`) and a driving video (`--driving_video`).

```bash
python infer.py \
    --base_model    models/Wan2.1-I2V-14B-480P \
    --ckpt          checkpoints/wl2p.safetensors \
    --ref_image     path/to/reference.png \
    --driving_video path/to/driving.mp4 \
    --output        outputs/result.mp4
```

#### Inputs and outputs

| | |
|---|---|
| Reference image | Any resolution; pass the original file. It is cropped to the driving video's aspect ratio and encoded at a short side of 720 px. The number and left-to-right order of people should match the driving video. |
| Driving video | Up to 81 frames are used (the largest `4k+1` count). |
| Output | Same aspect ratio as the driving video, at most 480×832 pixels in area, sides floored to multiples of 32. |

#### Other options

- `--seed`, `--steps`, `--cfg`: standard diffusion controls (default `0` / `40` / `5.0`).
- `--max_frames`: maximum number of frames (default `81`).
- `--sample_fps`: resample the driving video to this frame rate before use.
- `--fps`: frame rate of the saved video (default: the driving video's frame rate).
- `--quality`: imageio quality of the H.264 mp4 (default `8`).
- `--save_inputs`: also save the fitted driving video and reference image next to the output.

### 🔀 Batch

Batch mode takes a CSV with the columns `key,ref_image,driving_video` (and optionally `fps`) and writes `<output_dir>/<key>.mp4`. Use `--shard` and `--num_shards` to split the list over GPUs:

```bash
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python infer.py \
      --base_model models/Wan2.1-I2V-14B-480P \
      --ckpt       checkpoints/wl2p.safetensors \
      --pairs_csv  pairs.csv \
      --output_dir outputs \
      --shard $g --num_shards 4 &
done; wait
```

> 💡 Existing outputs are skipped unless `--overwrite` is given, so an interrupted batch can be restarted with the same command.

### Reproducing the project-page results

The results on the project page use 81-frame driving clips at 16 fps. They were generated with a FlashAttention-4 attention kernel, which runs only on NVIDIA Blackwell GPUs. This repository uses DiffSynth-Studio's default attention, so the same inputs and seed give the same content but not bit-identical frames (about 30 dB PSNR against the published videos). With the default attention, the output is deterministic for a fixed seed.

---

## 🎬 MotionTwin Dataset

<p align="center">
  <a href="https://wl2p-video.github.io/#dataset"><img src="assets/twins.webp" width="100%" alt="Two groups of four dancers perform the same motion under the same camera trajectory."></a>
</p>

We release **MotionTwin**, the synthetic training set of WeLike2Party, on [Hugging Face](https://huggingface.co/datasets/wl2p-video/MotionTwin): 14,427 pairs (28,854 videos) at 1920×1080. The two videos of a pair show different people performing the same motion under the same camera path.

```bash
huggingface-cli download wl2p-video/MotionTwin --repo-type dataset --local-dir MotionTwin
```

| Subset | Pairs | People per video | Frame rate | Extra annotations |
|---|---|---|---|---|
| `stage1_clips_v1` | 4,058 | 1 | 30 | – |
| `stage1_clips_v1_phase2` | 1,846 | 1 | 30 | render metadata |
| `cross_id_native_v3` | 2,366 | 1 | 30 | render metadata |
| `cross_id_multiperson` | 3,280 | 2 | 30 | instance masks, reference images |
| `gdance` | 2,877 | 3–7 | 24 | instance masks, reference images |

**Directory structure**

```
MotionTwin/
└── <subset>/
    ├── gt/{key}.mp4               first video of the pair
    ├── reference/{key}.mp4        second video of the pair (same motion and camera, other people)
    ├── instance/{key}.mp4         per-person color mask (multi-person subsets)
    └── ref_images_*.tar           reference images of the people (multi-person subsets)
```

See the [dataset card](https://huggingface.co/datasets/wl2p-video/MotionTwin) for the full file list and formats.

---

## Acknowledgements

- [Wan2.1](https://github.com/Wan-Video/Wan2.1): diffusion backbone
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio): pipeline and model loading

---

## 📝 Citation

If you find WeLike2Party useful in your research, please cite our paper:

```bibtex
@article{lee2026welike2party,
  title   = {WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation},
  author  = {Lee, Sangeyl and Shin, Seunghyun and Park, Seungho and Jeon, Wooseok and Jeon, Hae-Gon},
  journal = {arXiv preprint arXiv:2609.36937},
  year    = {2026}
}
```

---

## License

The code is released under the [Apache License 2.0](LICENSE). The model weights and the MotionTwin dataset are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial research use.
