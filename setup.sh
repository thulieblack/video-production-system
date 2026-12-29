#!/usr/bin/env bash
# Installs what studio.py needs. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { (apt-get update && apt-get install -y ffmpeg) || { echo "Install ffmpeg first"; exit 1; }; }
pip install -q --root-user-action=ignore -r requirements.txt
mkdir -p models
get() { [ -s "models/$1" ] || { curl -sfL --retry 3 -o "models/$1.part" "$2" && mv "models/$1.part" "models/$1"; }; }
hf=https://huggingface.co
get yunet.onnx $hf/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
v=$hf/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium/en_US-ljspeech-medium
get en_US-ljspeech-medium.onnx $v.onnx
get en_US-ljspeech-medium.onnx.json $v.onnx.json
HF_HUB_DISABLE_XET=1 python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8', download_root='models/whisper')"
echo "Video studio is ready."
