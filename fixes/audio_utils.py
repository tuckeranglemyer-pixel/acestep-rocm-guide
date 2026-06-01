# audio_utils.py — AMD / ROCm edit (Strix Halo and similar)
#
# PLACEHOLDER — replace this with the real file before shipping.
#
# This is Myles-Croft's contribution: _save_mp3() uses soundfile.write() directly
# instead of torchaudio.save(), to avoid torchcodec on ROCm / Windows. The actual
# file is attached to his comment on Discussion #404. Grab it from there, drop it
# in here, and keep the credit.
#
# (If you don't want to support Strix Halo systems in this repo yet, just delete
#  this file — it isn't needed for the RX 7900 XT path.)
