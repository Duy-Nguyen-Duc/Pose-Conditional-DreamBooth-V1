#!/usr/bin/env bash
DLV=/workspace/agibot-data/dl-venv/bin
R=OpenDriveLab/AgiBot-World
T=/workspace/agibot-data/raw
echo "### $(date '+%H:%M:%S') downloading parameters.tar (426M) ###"
$DLV/openxlab dataset download -r $R -s "/raw/main/parameters/parameters.tar" -t "$T" 2>&1 | tail -2
echo "### $(date '+%H:%M:%S') downloading sample_dataset.tar (6.6G) ###"
$DLV/openxlab dataset download -r $R -s "/raw/main/sample_dataset.tar" -t "$T" 2>&1 | tail -2
echo "### $(date '+%H:%M:%S') DOWNLOADS DONE ###"
find "$T" -name "*.tar" -newermt "-60 min" -exec ls -lh {} \;
