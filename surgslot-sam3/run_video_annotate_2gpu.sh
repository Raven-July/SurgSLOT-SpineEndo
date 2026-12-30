#!/usr/bin/env bash
set -euo pipefail

# Run after conda activate surgslot-sam3. Resolve CLI paths from the caller's directory.
sam3_root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export PYTHONPATH="$sam3_root${PYTHONPATH:+:$PYTHONPATH}"
exec python -m video_annotate \
  --yolo-root "$sam3_root/../../spineendo-yolov11-seg-1.0.0" \
  --gpus 0,1 "$@"
