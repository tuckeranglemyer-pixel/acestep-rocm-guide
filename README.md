# ACE-Step 1.5 on AMD (ROCm) — Setup, Inference & Fine-Tuning Guide

Run and fine-tune ACE-Step 1.5 on AMD GPUs (RDNA3 / RX 7000 series) under ROCm on Windows. This covers the four fixes it needs to run at all, both training paths (LoRA and LoKr), and the LoKr `--lokr-factor 8` instability that isn't documented anywhere else. Everything here was tested on real AMD hardware.

ACE-Step 1.5 doesn't run out of the box on AMD + Windows — it assumes CUDA and pulls a few packages that aren't ROCm-compatible. Four fixes get it working, and from there generation goes from ~2.5 minutes on CPU to under a minute on GPU.

## Who this is for / what works

If you have an AMD GPU and want to run ACE-Step 1.5 locally on Windows instead of paying for cloud or settling for CPU speeds, this is for you. Confirmed working:

- **Inference / generation** — yes
- **Standard LoRA training** — yes
- **LoKr training** — yes, in full-matrix mode (see the LoKr section for the one config that crashes)

Hardware that's been confirmed is in the [compatibility table](#hardware-compatibility) near the bottom. Short version: RX 7000-series cards with 20GB are the sweet spot, an 8GB card should manage, integrated GPUs are rough (use CPU), and Windows 10 works as well as 11.

## Quick start (TL;DR)

ACE-Step 1.5 runs on AMD GPUs on Windows via ROCm 7.2. Four fixes needed:

1. Patch a `torch.distributed` import in `vector_quantize_pytorch`
2. Uninstall `torchao`
3. Launch directly with `py acestep\acestep_v15_pipeline.py` (skip the batch script)
4. Replace the audio loader in `preprocess_audio.py` with `soundfile` (needed for LoRA/LoKr training)

Generation goes from ~2.5 min on CPU to under 1 minute on GPU. RX 7000-series cards with 20GB hit `tier6a` (top tier config). Full steps below; the patched files live in [`/fixes`](./fixes) so you can download them instead of copy-pasting and fighting indentation.

## Inference setup (ROCm 7.2 + the 4 fixes)

### Hardware & environment (reference config)

This is the machine everything here was tested on:

- **GPU:** AMD Radeon RX 7900 XT (20 GB VRAM)
- **CPU:** AMD Ryzen 9 7900X3D
- **RAM:** 32 GB
- **OS:** Windows 11
- **Python:** 3.12.10
- **Detected tier:** `tier6a` (top tier — max batch size 4 with LM, 8 without)

### Installation

**1. Clone the repo**
```
git clone https://github.com/ACE-Step/ACE-Step-1.5.git
cd ACE-Step-1.5
```

**2. Install ROCm SDK components**
```
pip install --no-cache-dir ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm_sdk_core-7.2.0.dev0-py3-none-win_amd64.whl ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm_sdk_devel-7.2.0.dev0-py3-none-win_amd64.whl ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm_sdk_libraries_custom-7.2.0.dev0-py3-none-win_amd64.whl ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm-7.2.0.dev0.tar.gz
```

**3. Install PyTorch for ROCm**
```
pip install --no-cache-dir ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/torch-2.9.1+rocmsdk20260116-cp312-cp312-win_amd64.whl ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/torchaudio-2.9.1+rocmsdk20260116-cp312-cp312-win_amd64.whl ^
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2/torchvision-0.24.1+rocmsdk20260116-cp312-cp312-win_amd64.whl
```

**4. Install ROCm-compatible dependencies**
```
pip install -r requirements-rocm.txt
```

**5. Verify GPU detection**
```
py -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```
Expected output:
```
2.9.1+rocmsdk20260116
True
```

### The 4 fixes

#### Fix 1 — `vector_quantize_pytorch` distributed import error

ROCm on Windows doesn't ship `torch.distributed` with the full distributed-training backend. `vector_quantize_pytorch` imports it unconditionally and crashes.

**File:** `C:\Users\<USER>\AppData\Local\Programs\Python\Python312\Lib\site-packages\vector_quantize_pytorch\lookup_free_quantization.py`

Replace lines 14–15:
```python
import torch.distributed as dist
from torch.distributed import nn as dist_nn
```
with:
```python
try:
    import torch.distributed as dist
    from torch.distributed import nn as dist_nn
except (ImportError, AttributeError):
    import types
    dist = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_world_size=lambda: 1,
    )
    dist_nn = None
```

Indentation matters (4 spaces, not tabs). If you'd rather not hand-edit, the patch is in [`/fixes/vqp_distributed_patch.md`](./fixes/vqp_distributed_patch.md).

#### Fix 2 — uninstall `torchao`

`torchao` tries to register distributed ops (`_c10d_functional.all_gather_into_tensor`) that don't exist in the ROCm Windows build. `requirements-rocm.txt` already excludes it, but if you installed from `requirements.txt` first, it's still there.
```
pip uninstall torchao -y
```
This disables int8/int4 weight quantization. The model runs fine at full precision — you have the VRAM.

#### Fix 3 — launch directly, skip the batch script

`start_gradio_ui_rocm.bat` looks for a `venv_rocm` virtual environment that doesn't exist if you installed to system Python, and refuses to launch even though everything's correctly installed.

Instead of:
```
.\start_gradio_ui_rocm.bat
```
run:
```
py acestep\acestep_v15_pipeline.py
```

#### Fix 4 — replace the audio loader (`torchcodec` → `soundfile`)

`torchaudio` 2.9.1 defaults to `torchcodec` for all audio loading/saving, but `torchcodec`'s DLLs aren't compatible with the ROCm PyTorch build. This breaks both audio export and dataset preprocessing for training.

- **For audio export:** set output format to **WAV** in the Gradio UI audio settings. MP3/FLAC export through `torchcodec` will fail.
- **For training preprocessing:** replace the audio loader in `preprocess_audio.py` with a `soundfile`-based one.

**File:** `ACE-Step-1.5\acestep\training\dataset_builder_modules\preprocess_audio.py`

The full, correctly-indented file is in [`/fixes/preprocess_audio.py`](./fixes/preprocess_audio.py). Download it rather than copy-pasting, because GitHub markdown mangles Python indentation — that's the #1 thing people get stuck on.

### Performance numbers

| Metric | CPU (Ryzen 9 7900X3D) | GPU (RX 7900 XT, ROCm) |
|---|---|---|
| DiT diffusion (30s track) | ~62 s | 0.8–1.1 s |
| VAE decode (30s track) | ~80 s | 18–41 s |
| Total generation (30s, batch=1) | ~2.5 min | ~30–60 s |

The **first** generation is slow (~10–15 min) because MIOpen compiles and caches GPU kernels. Every generation after that uses the cached kernels and is dramatically faster.

### Notes

- The `ACESTEP_ROCM_DTYPE=float16` env var is supposed to reduce VRAM use, but the model still loads at float32 regardless.
- Batch size 1 is stable. Batch size 4 caused an OOM crash (`0xC0000005`) at float32.
- MIOpen workspace warnings (`IsEnoughWorkspace`) spam the terminal but are harmless — the computations still complete.
- The 5Hz LM works on the PyTorch backend (`nano-vllm` isn't installed but it falls back gracefully).
- GPU detects as `AMD Radeon RX 7900 XT (20.0 GB, HIP 7.2.26024-f6f897bd3d)`.

## LoRA training (standard)

Once inference is working, standard LoRA training works too — Fix 4 (the `soundfile` loader) is the AMD-specific piece that makes preprocessing run. Standard LoRA is slower than LoKr, roughly an hour on a 7900 XT versus ~16 minutes for LoKr.

**1. Preprocess your audio** (same step LoKr uses):
```
python -m acestep.training_v2.cli.train_fixed --preprocess --audio-dir YOUR_AUDIO_FOLDER --tensor-output preprocessed\my_dataset --checkpoint-dir checkpoints --model-variant turbo --max-duration 240 --device auto --precision fp32
```

**2. Train** using the same `train_fixed` CLI shown in the LoKr section below, without the `--adapter-type lokr` flags.

<!-- TODO: paste your exact standard-LoRA train command here. -->

## LoKr training (incl. the `factor=8` instability)

A full LoKr trained on the 7900 XT in **16 minutes** (vs ~1hr for a standard LoRA), but only with one specific config. The "correct" textbook LoKr config crashes on ROCm. Details below.

Setup is the same as inference + standard LoRA. The trainer is the standalone CLI (`acestep.training_v2.cli.train_fixed`).

**1. Install LyCORIS** (LoKr support isn't in the default install):
```
pip install lycoris-lora
```

**2. Preprocess** (same as standard LoRA):
```
python -m acestep.training_v2.cli.train_fixed --preprocess --audio-dir YOUR_AUDIO_FOLDER --tensor-output preprocessed\my_dataset --checkpoint-dir checkpoints --model-variant turbo --max-duration 240 --device auto --precision fp32
```
You'll get a wall of `MIOpen(HIP) Warning [IsEnoughWorkspace]` lines — harmless (MIOpen trying a fast conv kernel, not getting scratch memory, falling back to a slower one). The workspace numbers cycling up/down just mean it's hitting different track lengths. Look for `[OK] Preprocessing complete: Processed: N/N`. ~4 min/track.

**3. Train — the config that WORKS on AMD:**
```
python -m acestep.training_v2.cli.train_fixed --dataset-dir preprocessed\my_dataset --output-dir lora_output\my_lokr --checkpoint-dir checkpoints --model-variant turbo --device auto --precision fp32 --adapter-type lokr --lokr-linear-dim 64 --lokr-linear-alpha 128 --epochs 20 --batch-size 1 --gradient-accumulation 4 --offload-encoder --save-every 5 --sample-every-n-epochs 0 --yes
```
Result on the 7900 XT: loss 1.46 → 1.13, 16m33s, peak VRAM 8.9 GB, checkpoints at epochs 5/10/15/20 + final. Loads and generates fine.

**AMD-specific notes:**
- `--precision fp32` is the ROCm-safe one (same precision that works for inference on these cards). Even with fp32 passed, the trainer runs bf16-mixed under the hood — that's fine; bf16 has fp32's dynamic range, it's stable, not the NaN-prone fp16 kind.
- `--offload-encoder` moves the VAE/encoder to CPU after setup. Peak was under 9 GB, so an 8 GB card should manage.
- `--save-every 5` because the lowest-loss epoch isn't always the best-sounding. A/B them.

### THE GOTCHA: `--lokr-factor 8` (true Kronecker decomposition) crashes on ROCm

The config above uses the default `--lokr-factor -1`, and LyCORIS logs this at load:
```
[LyCORIS]-WARNING: lora_dim 64 is too large for dim=2048 and factor=-1, using full matrix mode.
```
So with the default you're not really getting the compact Kronecker-factored LoKr — it falls back to full matrix mode. It trains fine and works, but it's not the "true" lean LoKr.

Trying to force the real decomposition the way LyCORIS wants:
```
--lokr-factor 8 --lokr-linear-dim 10000 --lokr-linear-alpha 10000
```
(The huge dim numbers are intentional — that's how you let factor drive the decomposition instead of tripping the fallback. And it worked: the "full matrix mode" warning disappeared, confirming the real Kronecker path engaged.)

But it crashes every time, consistently at **epoch 5**:
```
[FAIL] Training failed: The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped.
```
Loss is totally healthy right up to the crash (1.00, 1.09, 1.11...), then a gradient goes non-finite (NaN/inf) at the clip step. The obvious fixes don't help:
- Halved the learning rate (`--lr 5e-5`) — same crash, same epoch 5.
- Tightened gradient clipping (`--max-grad-norm 0.5`) — same crash, same epoch 5.

So it's not a hyperparameter issue. It looks structural to running the true Kronecker-factored LoKr on the ROCm backprop path — the full-matrix fallback (`factor=-1`) is numerically stable; the real decomposition produces smaller/more sensitive update matrices and one blows up regardless of LR or clip threshold.

**Bottom line for AMD users:** use the default `--lokr-factor -1` (full matrix mode). It completes, loads, and generates. Avoid forcing `--lokr-factor 8` until someone figures out the instability.

### Open question for the community

Has anyone gotten the true Kronecker-factored LoKr (`--lokr-factor 8` or similar) to train stable on AMD ROCm? Curious if it's:
- a ROCm fp32/bf16 backward-pass thing,
- something fixable by patching `error_if_nonfinite=False` in the trainer (haven't tried — didn't want to silently scale by a non-finite norm),
- or just inherent to the decomposition on this backend.

If you're on a different AMD card (RDNA4 9070, integrated, etc.) and either config behaves differently, open an issue or drop a comment — trying to get all the AMD configs documented in one place.

## Troubleshooting

- **`IndentationError: unexpected indent` after editing a fix** — GitHub markdown strips Python indentation when you copy code out of it. Use 4 spaces per level, not tabs. Easiest fix: download the ready-made files from [`/fixes`](./fixes) instead of copy-pasting.
- **Output clipping / distortion (usually bass)** — in the audio output settings, turn on **Enable Normalization** and set **Target Peak** to about **-3.0 dB**. A small fade in/out (~0.5s each) catches spikes at the start/end. For training data, padding the clip (≈1.5s intro / 2.5s outro) also helps (credit: Myles-Croft).
- **MP3/FLAC export fails** — `torchcodec` can't find compatible ffmpeg DLLs in the ROCm build. Set output format to **WAV**.
- **OOM crash (`0xC0000005`)** — drop to `--batch-size 1`. Batch 4 OOMs at float32 on a 20GB card.
- **MIOpen workspace warnings flooding the terminal** — harmless, ignore them.
- **First generation takes 10–15 minutes** — MIOpen is compiling and caching kernels. Subsequent generations are fast.
- **Windows 10** — works. Same four fixes, just be on Python 3.12 (confirmed on an RX 7800XT).
- **Integrated GPU (e.g. Radeon 780M)** — ROCm on iGPUs is fragile and may not work. CPU PyTorch is slower but solid; that's the recommended fallback for iGPUs.

## Hardware compatibility

| GPU | OS | Status |
|---|---|---|
| RX 7900 XT (20GB, RDNA3) | Windows 11 | Working — `tier6a`. Inference + LoRA + LoKr. Reference config. |
| RX 7800 XT | Windows 10 | Working (moffye) |
| Strix Halo (Ryzen AI APU) | — | Working (Myles-Croft) with the padding tweak |
| Radeon 780M (iGPU) | Windows | Fragile on ROCm; CPU fallback recommended (aidanodr) |
| CPU (any) | — | Works, slower (~2.5 min / 30s track) |

On a different AMD card? Open an issue with your setup and results so it can go in the table.

## Credits

This started as a setup guide and grew with help from the community:

- **moffye** — confirmed the setup on Windows 10 / RX 7800XT.
- **Joydn90** — trained their first LoRA off the guide (RX 7900 XT).
- **Myles-Croft** — contributed `audio_utils.py` and `preprocess_audio.py` edits for Strix Halo systems, plus the intro/outro padding trick for clipping.
- **aidanodr** — surfaced the indentation issue and did a lot of useful workflow testing.
- The **ACE-Step** team for the model.

## Example output

**"The Nerve"** — a deep house instrumental, made entirely in ACE-Step off a custom LoKr trained with the working config in this repo:
https://soundcloud.com/tuckerq/the-nerve/s-FFnVaxRwXVE
