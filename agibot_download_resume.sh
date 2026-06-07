#!/usr/bin/env bash
DLV=/workspace/agibot-data/dl-venv/bin
R=OpenDriveLab/AgiBot-World
T=/workspace/agibot-data/raw
for attempt in 1 2 3 4 5 6; do
  echo "### $(date '+%H:%M:%S') sample_dataset.tar attempt $attempt ###"
  timeout 2400 $DLV/openxlab dataset download -r "$R" -s "/raw/main/sample_dataset.tar" -t "$T" 2>&1 | tail -3
  if find "$T" -name "sample_dataset.tar" ! -path "*.cache*" | grep -q .; then
    echo "### $(date '+%H:%M:%S') SAMPLE DONE ###"; break
  fi
  echo "### $(date '+%H:%M:%S') attempt $attempt incomplete, retrying ###"; sleep 5
done
find "$T" -name "sample_dataset.tar" ! -path "*.cache*" -exec ls -lh {} \;
