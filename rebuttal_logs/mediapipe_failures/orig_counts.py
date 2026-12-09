"""Count frames lost to landmark detection in the ORIGINAL preprocessing used for the paper.

Sampled frames = frames taken (every 5th) by the same preprocessing, per dataset and label (mp_miss_all.csv).
Used frames    = cropped_*.jpg.pt files left in the original preprocessed folders; frames whose
                 alignment or cropping failed were deleted there.
Lost frames    = sampled - used. A video is lost if its folder has no used frame left.
Writes orig_counts.csv (used frames per video folder) and prints a per-dataset summary.
"""
import csv
import os
import sys
from collections import defaultdict

BASE = sys.argv[1] if len(sys.argv) > 1 else "/media/hassan-hossein/B660FEE360FEA8EF"
DIRS = {"O": "oulu/preposess", "C": "casia-ds/preposess",
        "M": "MSU_MSFD_ds/MSU_MFSD/preposess", "I": "Replay_attack_dataset/preposess"}
NAMES = {"O": "OULU-NPU (O)", "C": "CASIA-FASD (C)", "M": "MSU-MFSD (M)", "I": "Replay-Attack (I)"}
LABELS = ("live", "spoof")
here = os.path.dirname(os.path.abspath(__file__))

sampled = defaultdict(int)
n_videos = defaultdict(int)
for r in csv.DictReader(open(os.path.join(here, "mp_miss_all.csv"))):
    sampled[(r["dataset"], r["label"])] += int(r["sampled"])
    n_videos[r["dataset"]] += 1

used = defaultdict(int)
n_folders = defaultdict(int)
empty = defaultdict(int)
rows = []
for k, d in DIRS.items():
    root = os.path.join(BASE, d)
    for v in sorted(os.listdir(root)):
        p = os.path.join(root, v)
        if not os.path.isdir(p):
            continue
        n = sum(f.startswith("cropped_") and f.endswith(".jpg.pt") for f in os.listdir(p))
        lab = "live" if "_live_" in v else "spoof"
        used[(k, lab)] += n
        n_folders[k] += 1
        empty[k] += n == 0
        rows.append([k, lab, v, n])

with open(os.path.join(here, "orig_counts.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "label", "folder", "used_frames"])
    w.writerows(rows)

print("| Dataset | Videos | Sampled frames | Lost frames (live / spoof) | Lost frames (%) | Lost videos |")
tot = defaultdict(int)
for k in "OCMI":
    assert n_folders[k] == n_videos[k], (k, n_folders[k], n_videos[k])
    s = sum(sampled[(k, lab)] for lab in LABELS)
    lost = {lab: sampled[(k, lab)] - used[(k, lab)] for lab in LABELS}
    total_lost = lost["live"] + lost["spoof"]
    for key, val in (("videos", n_videos[k]), ("sampled", s), ("lost", total_lost),
                     ("live", lost["live"]), ("spoof", lost["spoof"]), ("empty", empty[k])):
        tot[key] += val
    print(f"| {NAMES[k]} | {n_videos[k]} | {s:,} | {total_lost} ({lost['live']} / {lost['spoof']}) "
          f"| {100 * total_lost / s:.3f} | {empty[k]} |")
print(f"| All | {tot['videos']} | {tot['sampled']:,} | {tot['lost']} ({tot['live']} / {tot['spoof']}) "
      f"| {100 * tot['lost'] / tot['sampled']:.3f} | {tot['empty']} |")
