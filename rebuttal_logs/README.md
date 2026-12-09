# Run logs and code for the rebuttal results

Training and inference (target-set evaluation) logs of every run reported in [REBUTTAL.md](../REBUTTAL.md), with the code that produced them. All runs: OM→C (train on OULU-NPU + MSU-MFSD, test on CASIA-FASD), seeds 42, 2024 and 1378, 50 epochs.

## `node_vs_global/` — node- vs graph-level table (Q2), the full/global rows of the full ablation and the tessellation row of Q3

| Run | Discriminator | Seed |
|---|---|---|
| `C50_node_s42`, `C50_node_s2024`, `T3_full_node` | node-level | 42, 2024, 1378 |
| `C50_global_s42`, `C50_global_s2024`, `T3_global` | graph-level (global) | 42, 2024, 1378 |

Per run (`run_logs/<run>/`):
- `train.log` — full training log: configuration, per-epoch training losses and target-set evaluation.
- `metrics.csv` — per-epoch training losses and inference metrics on the target set (frame- and video-level HTER/AUC).
- `stdout.txt` — console output of the run.

Code (`code/`): `code_changes.patch` — changes to this repository used for these runs, relative to the commit in `patch_base_commit.txt`; `run_seeds.sh`, `run_queue.sh` — launch commands; `summ.py` — summary of the logs.

## `full_ablation/` — the other rows of the full ablation, and the kNN / no-edges rows of Q3
Same model, losses and hyperparameters as the full model; each variant changes one factor. The `knn` and `nograph` runs give the kNN and no-edges rows of Q3.

| Variant | Change from the full model |
|---|---|
| `advself` | no DropNode |
| `adv` | no L_Self, no DropNode |
| `cls` | classification loss only |
| `knn` | spatial kNN graph (k = 9) instead of the FaceMesh tessellation |
| `nograph` | no edges |
| `single` | classifier trained strictly single-frame |

Per run (`run_logs/<variant>_s<seed>/`):
- `config.txt` — configuration and parameter count.
- `metrics.csv` — per-epoch training losses and inference metrics on the target set.
- `video_scores.npz` — inference output: per-epoch score of each of the 600 test videos (`video_e<epoch>`); video order and labels in `test_C_videos.csv`.

Training logs (`train_logs/`): console output of the runs, with the launch commands in `launch_*.txt`.

Code (`code/`): `rf_model.py`, `rf_train.py` (training and evaluation), `rf_extract.py` (patch features), `prep_and_launch.sh` (launch), `grid_agg.py` (3-seed table). Usage: `python grid_agg.py full_ablation/run_logs`.

## `mediapipe_failures/` — landmark-detection failures (Q6)
`orig_counts.py` compares, for every video, the sampled frames with the frames left after landmark detection in the preprocessed data used for all results, and gives the Q6 table; `orig_counts.csv` per-video used frames. `mp_miss.py` lists the sampled frames per video (`mp_miss_all.csv`); `mp_sum.py` summarises; `run.log` the console output.
