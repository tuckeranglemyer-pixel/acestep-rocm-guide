# Drop-in replacement for:
#   ACE-Step-1.5/acestep/training/dataset_builder_modules/preprocess_audio.py
#
# Fix 4 for AMD / ROCm on Windows: uses soundfile instead of torchcodec/torchaudio
# for loading, since torchcodec's DLLs aren't compatible with the ROCm PyTorch build.
# Replace the entire contents of the file above with this.

import soundfile as sf
import torch
import numpy as np


def load_audio_stereo(audio_path, target_sample_rate=48000, max_duration=240.0):
    audio, sr = sf.read(audio_path, dtype='float32')
    audio = torch.from_numpy(audio)
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    else:
        audio = audio.T
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    if sr != target_sample_rate:
        import torchaudio.functional as F
        audio = F.resample(audio, sr, target_sample_rate)
    max_samples = int(max_duration * target_sample_rate)
    if audio.shape[1] > max_samples:
        audio = audio[:, :max_samples]
    return audio, target_sample_rate
