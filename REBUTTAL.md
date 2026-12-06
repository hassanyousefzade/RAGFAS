# RAGFAS — Supplementary results for the ICASSP 2027 rebuttal (paper #14391)

Each section answers one group of reviewer questions. Unless stated otherwise: protocol OM→C, 3 seeds (mean ± std), same code, data and hyperparameters as the paper; only the listed factor changes. Raw run logs: `rebuttal_logs/` [ADD]; configs: [`configs/`](configs/).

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
| **RAGFAS (ours)** | this repository | target test set | max AUC | [CONFIRM: file/line] |

HTER threshold: EER threshold on the same target scores (e.g. FLIP [`utils/evaluate.py`](https://github.com/koushiksrivats/FLIP/blob/main/utils/evaluate.py): `cur_EER_valid, threshold, _, _ = get_EER_states(prob_list, label_list)`; SA-FAS [`utils/performance.py`](https://github.com/sunyiyou/SAFAS/blob/master/utils/performance.py)).

---

## Q2
**Node-level vs. graph-level (global) domain discriminator.** Rows 1–4 of Table 3 in the submission came from an earlier, unpublished version of this work that used graph-level (global) adversarial learning. The current method uses node-level discrimination. Below, both are trained with the same code, data, backbone, losses and hyperparameters; only the discriminator differs. Protocol OM→C, three random seeds, first 50 epochs (seeds 42/2024: cosine LR; seed 1378: constant LR — node and graph-level always share the same schedule).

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

---

## Q3
**Effect of the graph** (same features, head and training; only the edge set changes).

| Edges | #edges | HTER (%) |
|---|---|---|
| None (PatchNet-style aggregation, same D121-LowFE features) | 0 | 18.0 ± 2.3 |
| Spatial kNN (k = 9) | 5112 | 15.7 ± 3.7 |
| **FaceMesh tessellation (ours)** | 5112 | **13.6 ± 3.1** |

Message passing helps (18.0 → 13.6); tessellation and an equal-size kNN graph are close.

**ViT / TCN baselines:** [FILL table: depth, width, pretraining, #params, tuning budget].

---

## Q4
**Region-label auxiliary task.** Each of the 468 FaceMesh landmarks is assigned to one of seven fixed anatomical regions:

| Region | Landmark indices |
|---|---|
| [FILL ×7] | [FILL] |

**Notation.** Alignment uses source domains only: Eq. 3 sums over the source domains S, D_dom ∈ R^{N×S}; Eq. 5 is averaged over the batch.

**Classifier head.** As implemented (embedding 8, 8 heads → head dimension 1). Strict per-frame inference: 13.07 ± 0.74 HTER (%) [DECIDE whether to publish].

---

## Q5
**Speed on NVIDIA Tesla T4**, batch 1, 256×256 face crop, 468 patches of 40×40.

Per-stage latency:

| Stage | Device | Time |
|---|---|---|
| MediaPipe FaceMesh (tracking mode) | CPU | 4.5 ms |
| MediaPipe FaceMesh (per-frame detection) | CPU | 7.3 ms |
| Patch extraction + truncated DenseNet-121 + ChebConv head | GPU | see below |

Network only (GPU):

| Implementation | Precision | Latency | FPS |
|---|---|---|---|
| PyTorch eager | fp32 | 38.3 ms | 26 |
| PyTorch, channels_last | fp16 | 16.0 ms | 62 |
| PyTorch + torch.compile | fp16 | 9.9 ms | 101 |
| **TensorRT 10** | **fp16** | **9.54 ms** | **105** |

TensorRT fp16 matches the fp32 model (|Δlogit| < 1e-3).

End-to-end (MediaPipe + network, TensorRT fp16): **69 FPS** sequential, **≈100 FPS** with CPU/GPU pipelining.

Comparison with Table 1 (same GPU, batch 1): RAGFAS (≈100 FPS) is faster than every VLM-based method — TF-FAS 71.1, FLIP 70.5, CFPL-FAS 41.6, DINOv2-R 40.2, GD-FAS 18.6 FPS — and than several non-VLM methods (ANRL 76.6, TTDG-V 67.9, DRDG 59.2, IADG 50.1 FPS). [CONFIRM: baseline FPS exclude face detection.]

Benchmark script and Colab notebook: `benchmarks/` [ADD fps_opt.py, fps_t4.py, RAGFAS_FPS_T4.ipynb].

---

## Q6
**Positioning.**

| Method | Input | Graph | Domain alignment |
|---|---|---|---|
| GAIN, G2V2former | video, landmark geometry/motion | across frames | — |
| SDFANet | single frame, CNN regional/global maps | none | regional/global maps |
| DSCM-FAS | [FILL] | [FILL] | [FILL] |
| **RAGFAS** | single frame, appearance at 468 anatomical nodes | FaceMesh tessellation | node-level adversarial |

Landmark-detection failures: [FILL].
OCM→I gap: [FILL].
