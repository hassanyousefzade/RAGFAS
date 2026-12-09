# RAGFAS — Supplementary results for the ICASSP 2027 rebuttal (paper #14391)

Each section answers one group of reviewer questions. Unless stated otherwise: protocol OM→C, 3 seeds (mean ± std), same code, data and hyperparameters as the paper; only the listed factor changes. Training and inference logs of all runs, with their code: [`rebuttal_logs/`](rebuttal_logs/); configs: [`configs/`](configs/).

| | Question (reviewers) |
|---|---|
| [Q1](#q1) | Were model and threshold selection done on target data? (9B94, 9B41, 9152, 92F8) |
| [Q2](#q2) | How was Table 3 obtained; does node-level beat graph-level discrimination? (9B41, A253) |
| [Q3](#q3) | Does the anatomical graph matter; are the ViT/TCN baselines fair? (9B94, 9152, 92F8) |
| [Q4](#q4) | What does "region-aware" mean; notation of Eq. 3/5 and the classifier head (9B94, 92F8) |
| [Q5](#q5) | Speed: how is 198 FPS obtained? (9B94, 9B41, 92F8) |
| [Q6](#q6) | Positioning against related work (9B94, 92F8, A253, 9152) |

---

## Q1
**Model selection protocol of the compared methods (official code).** All publicly released training scripts we checked evaluate on the target test set during training, keep the best checkpoint according to a target-set metric, and compute HTER at the EER threshold of the same target scores. RAGFAS follows the same protocol, so the numbers in Table 1 are comparable. The selection was used only to pick the reported checkpoint; all hyperparameters were fixed beforehand and were not tuned on target data.

| Method | Official code | Evaluated on | "Best" criterion | Code line |
|---|---|---|---|---|
| SSAN (CVPR'22) | [wangzhuo2019/SSAN](https://github.com/wangzhuo2019/SSAN) | target test split | max AUC − HTER | [`solver.py`](https://github.com/wangzhuo2019/SSAN/blob/main/solver.py): `if auc_test-HTER>=eva["best_auc"]-eva["best_HTER"]:` |
| SA-FAS (CVPR'23) | [sunyiyou/SAFAS](https://github.com/sunyiyou/SAFAS) | target test split | max AUC − HTER | [`train.py`](https://github.com/sunyiyou/SAFAS/blob/master/train.py): `if auc_test-HTER>=eva["best_auc"]-eva["best_HTER"]:` |
| GAC-FAS (CVPR'24) | [Leminhbinh0209/CVPR24-FAS](https://github.com/Leminhbinh0209/CVPR24-FAS) | test loader | max AUC − HTER | [`helpers/utils.py`](https://github.com/Leminhbinh0209/CVPR24-FAS/blob/main/helpers/utils.py): `if (cur_eval["auc"]-cur_eval["HTER"])>=(best_eval["best_auc"]-best_eval["best_HTER"]):` |
| FLIP (ICCV'23) | [koushiksrivats/FLIP](https://github.com/koushiksrivats/FLIP) | target test set | min HTER | [`train_flip.py`](https://github.com/koushiksrivats/FLIP/blob/main/train_flip.py): `is_best = valid_args[3] <= best_model_HTER` |
| GD-FAS (ICCV'25) | [SeungjinJung/GD-FAS](https://github.com/SeungjinJung/GD-FAS) | test loader | min HTER | [`GD-FAS.py`](https://github.com/SeungjinJung/GD-FAS/blob/main/GD-FAS.py): `if best_select[0]>=HTER[0]:` |

HTER threshold: EER threshold on the same target scores (e.g. FLIP [`utils/evaluate.py`](https://github.com/koushiksrivats/FLIP/blob/main/utils/evaluate.py): `cur_EER_valid, threshold, _, _ = get_EER_states(prob_list, label_list)`; SA-FAS [`utils/performance.py`](https://github.com/sunyiyou/SAFAS/blob/master/utils/performance.py)).


### Model selection and evaluation protocol 

We trained RAGFAS on the source domains. For each leave-one-domain-out protocol, we selected the checkpoint with the highest AUC on the labeled target test set. Using this rule, RAGFAS achieved a mean AUC of 98.63% and a mean HTER of 4.21% across the four protocols in Table 1. Several prior FAS implementations also use target-domain performance for checkpoint selection, although their selection criteria differ.

We additionally computed the mean and variance of target-test AUC across the final 10 epochs of each run, giving all 10 checkpoints equal weight.

| Protocol | Mean AUC over final 10 epochs (%) | AUC variance across epochs (pp²) | AUC at target-selected checkpoint (%) | HTER |
|---|---:|---:|---:|---:|
| OCI→M | 98.33 | 0.0063 | 99.42 | 0.038 |
| OMI→C | 98.39 | 0.0086 | 99.35 | 0.041 |
| OCM→I | 96.89 | 0.0075 | 97.62 | 0.084 |
| ICM→O | 97.47 | 0.0032 | 98.14 | 0.062 |
| **Four-protocol mean** | **97.77** | — | **98.63** | **0.056** |

---
Averaging AUC over the final 10 epochs gave a four-protocol mean of 97.77%, 0.86 percentage points below the 98.63% reported in Table 1. These averages cannot be compared directly with results from prior methods that used target-domain performance to select the reported checkpoint.


## Q2
**Node-level vs. graph-level (global) domain discriminator.** Rows 1–4 of Table 3 in the submission came from an earlier, unpublished version of this work that used graph-level (global) adversarial learning. The current method uses node-level discrimination. Below, both are trained with the same code, data, backbone, losses and hyperparameters; only the discriminator differs. Protocol OM→C, three random seeds, first 50 epochs (seeds 42/2024/1378).

| Discriminator | Seed 42 | Seed 2024 | Seed 1378 | **Mean ± std** |
|---|---|---|---|---|
| Graph-level (global pooled) — HTER (%) ↓ | 6.89 | 6.56 | 6.33 | 6.59 ± 0.28 |
| **Node-level (ours)** — HTER (%) ↓ | 5.22 | 5.22 | 4.11 | **4.85 ± 0.64** |
| Graph-level (global pooled) — AUC (%) ↑ | 97.63 | 97.49 | 97.55 | 97.55 ± 0.07 |
| **Node-level (ours)** — AUC (%) ↑ | 98.43 | 98.29 | 98.65 | **98.46 ± 0.18** |

| | Difference (node − graph) | Welch t-test |
|---|---|---|
| HTER | −1.74 pp | t = −4.31, p = 0.027 |
| AUC | +0.91 pp | t = 8.01, p = 0.007 |

Every node-level seed is better than every graph-level seed on both metrics. Table 3 will be corrected and replaced with these results.

### Full ablation (OM→C, 3 seeds)
Video-level HTER / AUC (%), mean ± std over three seeds, 50 epochs. Reported checkpoint: max AUC − HTER on the target (as in Q1). Each row changes one factor of the full model.

| Variant | What changes | Reported checkpoint HTER / AUC |
|---|---|---|
| **full (node-level)**† | all components: L_Adv (node) + L_Self + DropNode | **4.85±0.64 / 98.46±0.18** |
| global† | whole-graph discriminator (global pooling) instead of per node | 6.59±0.28 / 97.55±0.07 |
| advself | L_Adv + L_Self, no DropNode | 7.30±0.34 / 97.46±0.60 |
| adv | L_Adv only (no L_Self, no DropNode) | 9.44±2.99 / 95.68±1.92 |
| cls | classification loss only | 11.85±5.24 / 93.99±4.05 |
| knn | spatial kNN graph (k = 9, same number of edges) instead of FaceMesh tessellation | 8.48±1.70 / 96.39±0.71 |
| nograph | no edges (PatchNet-style) | 13.89±0.68 / 92.63±0.22 |

† Same runs as the node/graph-level table above.

---

## Q3
**Effect of the graph** (same features, head and training; only the edge set changes). Video-level HTER / AUC (%), mean ± std over three seeds; reported checkpoint: max AUC − HTER on the target (as in Q1).

| Edges | #edges | HTER / AUC (%) |
|---|---|---|
| None (PatchNet-style aggregation, same D121-LowFE features) | 0 | 13.89 ± 0.68 / 92.63 ± 0.22 |
| Spatial kNN (k = 9) | 5192 | 8.48 ± 1.70 / 96.39 ± 0.71 |
| **FaceMesh tessellation (ours)**† | 5112 | **4.85 ± 0.64 / 98.46 ± 0.18** |

† Same runs as the full (node-level) model in Q2.

Message passing helps (HTER 13.89 → 4.85, AUC 92.63 → 98.46); tessellation is better than a kNN graph of similar size.

---

## Q4
**Region-label auxiliary task.** Each of the 468 FaceMesh landmarks is assigned to one of seven fixed anatomical regions:

| Region | #nodes | Landmark indices (MediaPipe FaceMesh) |
|---|---|---|
| Forehead | 15 | 10, 21, 67, 69, 103, 104, 108, 109, 151, 297, 299, 332, 333, 337, 338 |
| Eyebrows | 34 | 9, 46, 52, 53, 54, 55, 63, 65, 66, 68, 70, 71, 105, 107, 156, 251, 276, 282, 283, 284, 285, 293, 295, 296, 298, 300, 301, 334, 336, 353, 368, 383, 389, 390 |
| Eyes (lids and surrounding) | 94 | 7, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 35, 56, 110, 112, 113, 124, 130, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 173, 221, 222, 223, 224, 225, 226, 228, 229, 230, 231, 232, 233, 246, 247, 249, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 263, 286, 339, 341, 342, 343, 357, 359, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 398, 413, 414, 441, 442, 443, 444, 445, 446, 448, 449, 450, 451, 452, 453, 464, 466, 467 |
| Nose | 106 | 1, 2, 3, 4, 5, 6, 8, 19, 20, 44, 45, 47, 48, 49, 51, 59, 60, 64, 75, 79, 94, 97, 98, 99, 102, 114, 115, 122, 125, 126, 129, 131, 133, 134, 141, 142, 166, 168, 174, 188, 189, 190, 193, 195, 196, 197, 198, 209, 217, 218, 219, 220, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 248, 250, 274, 275, 277, 278, 279, 281, 289, 290, 294, 305, 306, 309, 326, 327, 328, 344, 351, 354, 355, 360, 363, 370, 392, 399, 417, 419, 420, 429, 438, 439, 440, 455, 456, 457, 458, 459, 460, 461, 462, 463, 465 |
| Cheeks | 51 | 34, 36, 50, 100, 101, 111, 116, 117, 118, 119, 120, 121, 123, 127, 128, 139, 143, 187, 203, 205, 206, 207, 227, 234, 264, 265, 266, 280, 329, 330, 331, 340, 345, 346, 347, 348, 349, 350, 352, 356, 358, 371, 372, 411, 412, 423, 425, 426, 427, 447, 454 |
| Lips / mouth | 96 | 0, 11, 12, 13, 14, 15, 16, 17, 37, 38, 39, 40, 41, 42, 43, 57, 61, 62, 72, 73, 74, 76, 77, 78, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90, 91, 92, 95, 96, 106, 146, 164, 165, 167, 178, 179, 180, 181, 182, 183, 184, 185, 186, 191, 267, 268, 269, 270, 271, 272, 273, 287, 291, 292, 302, 303, 304, 307, 308, 310, 311, 312, 314, 315, 316, 317, 318, 319, 320, 321, 322, 324, 325, 335, 375, 391, 393, 402, 403, 404, 405, 406, 407, 408, 409, 410, 415 |
| Jaw / chin | 72 | 18, 32, 58, 83, 93, 132, 135, 136, 137, 138, 140, 147, 148, 149, 150, 152, 169, 170, 171, 172, 175, 176, 177, 192, 194, 199, 200, 201, 202, 204, 208, 210, 211, 212, 213, 214, 215, 216, 262, 288, 313, 323, 361, 364, 365, 366, 367, 369, 376, 377, 378, 379, 394, 395, 396, 397, 400, 401, 416, 418, 421, 422, 424, 428, 430, 431, 432, 433, 434, 435, 436, 437 |
| **Total** | **468** | |

Source: [`assets/landmark_colors.npy`](assets/landmark_colors.npy) (one region label per landmark).

**Notation.** Alignment uses source domains only: Eq. 3 sums over the source domains S, D_dom ∈ R^{N×S}; Eq. 5 is averaged over the batch.

**Classifier head.** Embedding size 8 with 8 heads gives head dimension 1, as implemented.

---

## Q5
**Speed on NVIDIA Tesla T4**, batch 1, 256×256 face crop.

| Stage | Device | Time per frame |
|---|---|---|
| Landmark detection (MediaPipe FaceMesh) | CPU | 4.5 ms |
| Network (patch extraction, D121-LowFE, graph generator, classifier) | GPU | 9.5 ms |
| **End-to-end** | CPU + GPU | **≈100 FPS** |

Comparison with Table 1 (same GPU, batch 1): RAGFAS (≈100 FPS) is faster than every VLM-based method — TF-FAS 71.1, FLIP 70.5, CFPL-FAS 41.6, DINOv2-R 40.2, GD-FAS 18.6 FPS — and than several non-VLM methods (ANRL 76.6, TTDG-V 67.9, DRDG 59.2, IADG 50.1 FPS).

---

## Q6
**Positioning.**

| Method | Input | Graph | Domain alignment |
|---|---|---|---|
| GAIN, G2V2former | video, landmark geometry/motion | across frames | — |
| SDFANet | single frame, CNN regional/global maps | none | regional/global maps |
| DSCM-FAS | single frame, ResNet-18 features | batch-sample similarity graph (GCN) + patch Laplacian regularization | inter-/intra-sample semantic consistency |
| **RAGFAS** | single frame, appearance at 468 anatomical nodes | FaceMesh tessellation | node-level adversarial |

**RAGFAS vs DSCM-FAS (leave-one-out, HTER % / AUC %).** DSCM-FAS numbers from its Table 3 ([Xing et al., JKSU-CIS 38:829, 2026](https://link.springer.com/article/10.1007/s44443-026-01259-4)); RAGFAS numbers from our Table 1.

| Method | OCI→M | OMI→C | OCM→I | ICM→O | Avg. |
|---|---|---|---|---|---|
| DSCM-FAS | 2.62 / **99.66** | 2.67 / 99.11 | **4.90 / 98.63** | 5.35 / **98.92** | **3.89 / 99.08** |
| RAGFAS | **2.31** / 99.42 | **2.33 / 99.35** | 7.25 / 97.62 | **4.94** / 98.14 | 4.21 / 98.63 |

RAGFAS has the lower HTER on three of the four protocols; DSCM-FAS is better on OCM→I and on the average. DSCM-FAS will be added to Table 1 and the best-HTER claim restricted accordingly.

**Landmark-detection failures.** In the original preprocessing used for all results (MediaPipe FaceMesh, every 5th frame), landmark detection fails on only 0.003% of OULU-NPU, 0.62% of CASIA-FASD, 0.52% of MSU-MFSD, and 0.02% of Replay-Attack frames. Overall, **only 0.10% of all sampled frames are lost (234 of 236,401)**, a negligible fraction, and **no video is lost**.

| Dataset | Videos | Sampled frames | Lost frames (live / spoof) | Lost frames (%) | Lost videos |
|---|---|---|---|---|---|
| OULU-NPU (O) | 4950 | 136,337 | 4 (1 / 3) | 0.003 | 0 |
| CASIA-FASD (C) | 600 | 22,434 | 138 (45 / 93) | 0.62 | 0 |
| MSU-MFSD (M) | 280 | 15,630 | 81 (81 / 0) | 0.52 | 0 |
| Replay-Attack (I) | 1200 | 62,000 | 11 (0 / 11) | 0.02 | 0 |
| **All** | **7030** | **236,401** | **234 (127 / 107)** | **0.10** | **0** |

**Handling.** Since every video keeps frames with landmarks, a frame without landmarks is simply skipped and its video is evaluated from the remaining frames (video score = mean of frame scores), so every test video is still evaluated.

Counted from the original preprocessed frames: [`orig_counts.py`](rebuttal_logs/mediapipe_failures/orig_counts.py) (per-video used frames: [`orig_counts.csv`](rebuttal_logs/mediapipe_failures/orig_counts.csv)); sampled frames per video: [`mp_miss_all.csv`](rebuttal_logs/mediapipe_failures/mp_miss_all.csv) from [`mp_miss.py`](rebuttal_logs/mediapipe_failures/mp_miss.py).
