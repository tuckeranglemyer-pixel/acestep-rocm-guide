# Training commands (AMD / ROCm, Windows)

All commands use the standalone CLI trainer (`acestep.training_v2.cli.train_fixed`)
and `--precision fp32` (the ROCm-safe one). Tested on an RX 7900 XT.

## 1. Preprocess (required for both LoRA and LoKr)

```
python -m acestep.training_v2.cli.train_fixed --preprocess --audio-dir YOUR_AUDIO_FOLDER --tensor-output preprocessed\my_dataset --checkpoint-dir checkpoints --model-variant turbo --max-duration 240 --device auto --precision fp32
```

## 2. LoKr — the config that WORKS on AMD (full-matrix mode, default factor=-1)

```
python -m acestep.training_v2.cli.train_fixed --dataset-dir preprocessed\my_dataset --output-dir lora_output\my_lokr --checkpoint-dir checkpoints --model-variant turbo --device auto --precision fp32 --adapter-type lokr --lokr-linear-dim 64 --lokr-linear-alpha 128 --epochs 20 --batch-size 1 --gradient-accumulation 4 --offload-encoder --save-every 5 --sample-every-n-epochs 0 --yes
```

Result on a 7900 XT: loss 1.46 → 1.13, 16m33s, peak VRAM 8.9 GB.

## 3. LoKr — the config that CRASHES on ROCm (do NOT use)

Forcing the true Kronecker decomposition crashes at epoch 5 with a non-finite
gradient norm. Documented here so nobody else loses two runs to it:

```
--lokr-factor 8 --lokr-linear-dim 10000 --lokr-linear-alpha 10000
```

Use the default `--lokr-factor -1` (full matrix mode) instead. Full writeup in the README.

## 4. Standard LoRA

Same trainer, without the `--adapter-type lokr` flags. Slower (~1hr vs ~16min for LoKr).

<!-- TODO: paste your exact standard-LoRA train command here. -->
