#!/usr/bin/env python
"""Phase 0 — held-out novel-action benchmark for AgiBot egocentric generation.

Builds a tiered benchmark grounded in the REAL skill/object vocabulary of the
extracted episodes, so novelty is genuine at the *action* level (not just the seed):

  Tier 1  known skill  + novel object   (upper bound: identity must hold, object swaps)
  Tier 2  novel skill  + known object   (does identity survive a novel pose?)
  Tier 3  novel skill  + novel object   (hardest: novel pose AND novel object)

Held-out skills are declared here (and excluded when we later retrain a genuinely
held-out LoRA in Phase 1). Each benchmark item carries:
  - a real conditioning frame (depth = structure; rgb = identity/structure reference),
    drawn from a segment whose skill matches the item's skill,
  - the action text + full generation prompt,
  - tier / skill / object / known-flags metadata.

Run:  python bench/build_benchmark.py        # -> bench/benchmark.json (+ sanity montage)
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path("/workspace/agibot-data")
ROOT = DATA / "sample_extracted" / "sample_dataset"

# ── held-out split (genuine action novelty) ───────────────────────────────────
KNOWN_SKILLS = ["Pick", "Place", "Hold", "Pull", "Push"]
NOVEL_SKILLS = ["Pour", "Brush", "HandOver", "Fold"]      # held out at train time

KNOWN_OBJECTS = {"bottle": "a plastic bottle", "plate": "a white plate",
                 "bowl": "a ceramic bowl", "brush": "a cup brush"}
NOVEL_OBJECTS = {"onion": "a fresh round brown onion", "apple": "a red apple",
                 "lemon": "a bright yellow lemon", "mug": "a ceramic coffee mug",
                 "sponge": "a yellow kitchen sponge"}

# skill -> action phrase template ({o} = object description)
ACTION = {
    "Pick": "picking up {o}", "Place": "placing {o} down", "Hold": "holding {o}",
    "Pull": "pulling {o}", "Push": "pushing {o}", "Pour": "pouring liquid from {o}",
    "Brush": "scrubbing {o} with a brush", "HandOver": "handing over {o}",
    "Fold": "folding {o}",
}
PROMPT_TMPL = (
    "egocentric top-down head-camera view from a humanoid robot, two black robotic grippers "
    "with white forearms {action}, kitchen workspace, photorealistic, sharp focus, highly detailed"
)
NEG = ("text, watermark, signage, blurry, lowres, deformed, extra limbs, human hand, person, "
       "fingers, face, eyes")

# training-scene captions (for the scene-leakage metric) — what the model saw
TRAIN_SCENE_CAPTIONS = [
    "a stainless steel kitchen sink with a faucet and a window",
    "a dishwasher kitchen workspace with plates and bowls",
    "a pair of shorts laid flat on a bed in a bedroom",
    "a kitchen countertop with a bottle and a cup brush",
]
N_PER_CELL = 3   # conditioning frames per (tier, skill) cell


def frame_skill_map() -> dict[str, str]:
    """curated frame_path -> skill (via action_config segments)."""
    def segs(task):
        data = json.load(open(ROOT / "task_info" / f"task_{task}.json"))
        rec = (data if isinstance(data, list) else [data])[0]
        return [(int(a["start_frame"]), int(a["end_frame"]), a.get("skill", ""))
                for a in rec["label_info"]["action_config"]]
    out = {}
    for m in glob.glob(str(DATA / "cache" / "manifest_*.csv")):
        task = m.split("_t")[1].split("_")[0]
        S = segs(task)
        for row in csv.DictReader(open(m)):
            fi = int(row["frame_index"])
            sk = next((s for a, b, s in S if a <= fi < b), None)
            if sk:
                out[row["frame"]] = sk
    return out


def pick_frames(fmap: dict[str, str], skill: str, n: int) -> list[str]:
    """n frames for a skill, spread across the episode (deterministic)."""
    frames = sorted(f for f, s in fmap.items() if s == skill)
    if not frames:
        return []
    step = max(1, len(frames) // n)
    return frames[::step][:n]


def depth_for(frame: str) -> str:
    return frame.replace("/frames/", "/depth/").replace(".jpg", "_depth.png")


def build() -> list[dict]:
    fmap = frame_skill_map()
    items: list[dict] = []

    def add(tier, skills, objects, oknown):
        objs = list(objects.items())
        for si, skill in enumerate(skills):
            frames = pick_frames(fmap, skill, N_PER_CELL)
            for fi, frame in enumerate(frames):
                oname, odesc = objs[(si + fi) % len(objs)]      # rotate objects
                action = ACTION[skill].format(o=odesc)
                items.append(dict(
                    id=f"t{tier}_{skill}_{oname}_{fi}",
                    tier=tier, skill=skill, skill_known=skill in KNOWN_SKILLS,
                    object=oname, object_known=oknown,
                    action_text=action,
                    prompt=PROMPT_TMPL.format(action=action),
                    cond_depth=depth_for(frame), cond_frame=frame))

    add(1, KNOWN_SKILLS, NOVEL_OBJECTS, False)   # known skill + novel object
    add(2, NOVEL_SKILLS, KNOWN_OBJECTS, True)    # novel skill + known object
    add(3, NOVEL_SKILLS, NOVEL_OBJECTS, False)   # novel skill + novel object
    return items


def main() -> None:
    items = build()
    spec = dict(
        known_skills=KNOWN_SKILLS, novel_skills=NOVEL_SKILLS,
        train_scene_captions=TRAIN_SCENE_CAPTIONS, negative_prompt=NEG, items=items)
    outp = HERE / "benchmark.json"
    json.dump(spec, open(outp, "w"), indent=2)
    by_tier = {t: sum(1 for i in items if i["tier"] == t) for t in (1, 2, 3)}
    print(f"[benchmark] {len(items)} items -> {outp}")
    print(f"  tier1 (known skill+novel obj): {by_tier[1]}")
    print(f"  tier2 (novel skill+known obj): {by_tier[2]}")
    print(f"  tier3 (novel skill+novel obj): {by_tier[3]}")

    # sanity montage of conditioning frames per tier
    from PIL import Image, ImageDraw
    cols = max(by_tier.values())
    cell = 200
    canvas = Image.new("RGB", (cols * cell, 3 * cell + 20), (16, 16, 16))
    d = ImageDraw.Draw(canvas)
    for t in (1, 2, 3):
        row = [i for i in items if i["tier"] == t]
        for c, it in enumerate(row[:cols]):
            canvas.paste(Image.open(it["cond_frame"]).resize((cell, cell)), (c * cell, (t - 1) * cell + 20))
            d.text((c * cell + 3, (t - 1) * cell + 22), f"{it['skill'][:4]}/{it['object'][:5]}", fill=(255, 255, 0))
        d.text((4, (t - 1) * cell + 6), f"TIER {t}", fill=(0, 255, 255))
    canvas.save(HERE / "_benchmark_conditioning.png")
    print(f"[montage] {HERE / '_benchmark_conditioning.png'}")


if __name__ == "__main__":
    main()
