# Identity Reference Images — data/unitree_v6/

This directory must contain real Unitree G1 photos used by IP-Adapter Plus
as an identity anchor. They are **not included in the repo** because they are
custom photographs (not publicly downloadable).

## Required files

| Filename   | Description                              |
|------------|------------------------------------------|
| `new_03.jpg` | Frontal G1, silver body, full height   |
| `v2_03.jpg`  | Frontal G1, clean studio background    |
| `v1_00.jpg`  | G1 with helmet visible, frontal        |
| `new_07.jpg` | G1, slightly angled, full body         |
| `v2_02.jpg`  | G1, side-facing (used by notebook)     |

Any subset works — the more images, the stronger the identity lock.
A single clear frontal photo is enough for a first test.

## What makes a good reference image

- **Frontal or near-frontal** shot of the complete robot
- **Clean / plain background** — avoids confusing IP-Adapter with scene context
- **Full body or upper body** — not a close-up of just the visor
- **1024×1024** or crops to that ratio work best (the pipeline resizes automatically)

## If you have no images yet

Download official Unitree G1 product photos from:
  - https://www.unitree.com/g1/

You can also use any of the generated images from `outputs/unitree_identity_v8/`
as approximate identity refs. They won't be as sharp as real photos but still
improve consistency over running with no refs at all.

## How they're used

The five images are passed together as `ip_adapter_image` to the
IP-Adapter Plus (ViT-H Perceiver Resampler). The resampler averages 16 learned
query tokens from 257 patch embeddings across all reference images, producing
a single visual embedding that represents "what the G1 looks like."

This embedding is injected into SDXL cross-attention independently of the text
prompt and the ControlNet pose signal — so identity, pose, and text content
are all controlled orthogonally.
