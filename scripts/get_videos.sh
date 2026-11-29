#!/usr/bin/env bash
# Download sample footage (Intel IoT DevKit sample-videos, CC-BY 4.0) into data/videos/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/videos
BASE="https://github.com/intel-iot-devkit/sample-videos/raw/master"
fetch() { # src dst
  if [ -s "data/videos/$2" ]; then echo "exists: $2"; return; fi
  curl -fsSL --retry 3 -o "data/videos/$2.part" "$BASE/$1" && mv "data/videos/$2.part" "data/videos/$2"
  echo "downloaded $1 -> $2"
}
fetch car-detection.mp4 traffic.mp4
fetch people-detection.mp4 street_b.mp4
fetch face-demographics-walking.mp4 street_c.mp4
for f in data/videos/*.mp4; do
  ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames -show_entries format=duration -of csv=p=0 "$f" | tr '\n' ' '; echo " $f"
done
