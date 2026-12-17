#!/usr/bin/env bash
# Download the handful of ESC-50 clips the pipeline uses (not the full 600 MB dataset).
# ESC-50: Piczak (2015), CC BY-NC 3.0. https://github.com/karolpiczak/ESC-50
# Usage:  bash download_clips.sh            # -> ~/Downloads/esc50_src/audio
#         ESC50_DIR=/path bash download_clips.sh
set -euo pipefail
DEST="${ESC50_DIR:-$HOME/Downloads/esc50_src/audio}"
BASE="https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio"
mkdir -p "$DEST"
for f in \
  1-101336-A-30 1-103995-A-30 1-103999-A-30 1-26188-A-30 1-52290-A-30 1-81001-A-30 \
  1-82817-A-30 2-114254-A-30 2-118624-A-30 2-118625-A-30 2-120218-A-30 2-133889-A-30 \
  2-134915-A-30 2-140841-A-30 3-144510-A-30 3-151089-A-30 3-152594-A-30 3-154378-A-30 \
  3-170574-A-30 3-180147-A-30 \
  1-118559-A-17 1-50625-A-17 1-50688-A-17 1-51433-A-17 1-51436-A-17 1-61221-A-17 \
  1-67152-A-17 1-79220-A-17 2-102414-A-17 2-126433-A-17 3-108451-A-17 3-127874-A-17 \
  3-142349-A-17 3-145719-A-17 3-149448-A-17 3-154439-A-17 3-161500-A-17 4-168868-A-17 \
  4-172377-A-17 4-180453-A-17 ; do
  curl -fsSL "$BASE/$f.wav" -o "$DEST/$f.wav"
done
echo "Downloaded 40 clips (20 knock + 20 water) to $DEST"
