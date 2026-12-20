# BIG-Net-cattle-growth

**BIG-Net** (Biology-Informed Growth Network) is a multimodal deep network for forecasting the
next-month growth of individual cattle from farm records and four-view smartphone photographs.
This repository holds the code, data and results of the study:

> **BIG-Net: a biology-informed multimodal network for individual cattle growth forecasting with
> calibrated uncertainty and a noise-ceiling benchmark** (manuscript under review).

Repository: https://github.com/MoradSiddique/BIG-Net-cattle-growth

![BIG-Net pipeline](outputs/bignet/figures/manuscript/Fig1_bignet_pipeline.png)

*BIG-Net as built: records and masked four-view photos up to the forecast origin (1) feed a DINOv2 encoder adapted by LoRA and self-supervised objectives inside each training fold (2); a multimodal transformer (3) sets the parameters of a time-warped Brody growth curve anchored at the last weighing (4), pretrained on 100,000 simulated calves; five inner-fold ensemble members give out-of-bag shrinkage toward the herd-mean gain and conformal intervals (5).*

## Main result: BIG-Net is statistically equivalent to the mean-gain baseline

On 98 calves (Central Cattle Breeding and Dairy Farm, Savar, Bangladesh; weighed and photographed
on 9 April, 9 May and 9 June 2026), under animal-level 5-fold cross-validation repeated ten times,
BIG-Net forecast average daily gain (ADG) **exactly as well as the training-mean gain (B1), and
formally equivalent to it** (two one-sided tests, margin ±0.01 kg/d, p < 0.001 at every origin).
It did **not** beat the baseline.

| Forecast origin | BIG-Net MAE ADG (kg/d) | B1 mean gain | Paired difference | Equivalent (TOST) |
|---|---|---|---|---|
| May → June | 0.1165 | 0.1164 | −0.0001 | yes, p < 0.001 |
| April → May | 0.0891 | 0.0893 | −0.0004 | yes, p < 0.001 |
| April → June | 0.0782 | 0.0780 | +0.0005 | yes, p < 0.001 |

Why: out-of-bag calibration on the training animals gave the network's own forecast increment a
mean weight of only 0.15 (May), 0.01 (April) and 0.05 (two months); before this shrinkage the raw
network was worse than the herd mean at every origin. None of the components (photos,
self-supervision, identity/state split, growth curve, ODE residual, simulation pretraining) improved
accuracy in ablations. Conformal intervals covered 80–81% and 94–98% of outcomes at nominal 80% and
95%. Consecutive monthly gains of the same animals correlate at only r = 0.093, so most of the
variation in one month's gain is weighing and short-term noise.

Three components were added after inspecting the first cross-validation repeat (forecast anchoring
at the last weighing, the anchored BCS head and out-of-bag shrinkage); results excluding that repeat
are the same. See `bignet/README_bignet.md` for every departure from the planned design.

## Repository layout

```
bignet/                 BIG-Net code (run in this folder)
  bn_common.py          paths, constants, DINOv2 loader
  bn_encoder.py         DINOv2 ViT-S/14 + LoRA encoder, self-supervised losses, encoder checks
  bn_model.py           multimodal transformer, time-warped Brody growth head, losses
  bn_data.py            real and simulated batches
  bn_train.py           simulation pretraining, inner-fold ensemble, OOB shrinkage, conformal
  bn_baselines.py       new baselines: LSTM, GRU, M7 MobileNetV3 fusion (TabPFN v2 if installed)
  s20_bn_tokens.py      step 1: frozen DINOv2 token cache (about 740 MB, not in the repo)
  s22_bn_pretrain.py    step 2: pretraining on 100,000 simulated calves
  s21_bn_cv.py          step 3: repeated cross-validation, ablations, data efficiency
  s23_bn_baselines.py   step 4: new baselines
  s24_bn_evaluate.py    step 5: tables BN1-BN6
  s25_bn_explain.py     Shapley values, attention, saliency maps (BN7, BN8, figures)
  s26_bn_manuscript_stats.py, s27_bn_figures.py   manuscript statistics (BN9, BN10) and figures
  s28_bn_build_docx.*   manuscript builder (needs the manuscript source, not included)
  run_bignet.ps1        runs steps 1-5 in order (resumable)
  tests/                smoke and speed checks used during development
code/                   LGS-MV pipeline modules reused by BIG-Net: config, data loading, identical
                        cross-validation folds (seed 20260509), baselines B0-B9 and E1-E6, metrics,
                        Diebold-Mariano / TOST / bootstrap
data/processed/         wide.csv (one row per animal), visits_long.csv, animals.csv, image_index.csv,
                        images/M1-M3 (98 animals x 4 views per visit)
outputs/cv/             saved cross-validation forecasts of the comparison methods (B0-B9, E1-E6,
                        B4, B5, LGS-MV), read for the paired tests
outputs/features/       Mask R-CNN masks, image features and quality flags, MobileNetV3-Small
                        embedding cache used by the M7 baseline
outputs/bignet/cv/      BIG-Net, ablation, data-efficiency and new-baseline forecasts
outputs/bignet/tables/  BN1-BN10 (BN_all_tables.md collects BN1-BN6)
outputs/bignet/figures/ manuscript figures and saliency maps
outputs/bignet/encoders/  per-fold identity/state photo embeddings (not model weights)
outputs/bignet/logs/    run logs and per-fold encoder checks
```

Not included: the Python environment (`.venv`), the DINOv2 download (`.cache`), the frozen token
cache (`outputs/bignet/tokens`, about 740 MB) and the pretrained network weights
(`outputs/bignet/sim/*.pt`). All are rebuilt by the setup and run scripts. The raw Excel workbooks
and the LGS-MV model itself are in https://github.com/MoradSiddique/LGS-MV-cattle-growth.

## Setup (Windows, CPU only)

Install Python 3.10 (64-bit, "Add python.exe to PATH"), then from the repository root:

```
powershell -ExecutionPolicy Bypass -File setup_pc.ps1
```

This creates `.venv` with the pinned versions in `requirements-run.txt` and
`requirements-torch-cpu.txt` (PyTorch CPU build), and downloads the DINOv2 ViT-S/14 code and
weights into `.cache\torch`. No GPU is needed.

## Reproducing the results

**Rebuild the tables from the saved forecasts (minutes):**

```
cd bignet
..\.venv\Scripts\python.exe s24_bn_evaluate.py           # tables BN1-BN6
..\.venv\Scripts\python.exe s26_bn_manuscript_stats.py   # BN9 shrinkage and raw-network stats, BN10 ablations
..\.venv\Scripts\python.exe s27_bn_figures.py            # manuscript figures
```

**Re-run the whole study (about 10-15 hours on a 4-core laptop CPU):**

```
cd bignet
powershell -ExecutionPolicy Bypass -File run_bignet.ps1
..\.venv\Scripts\python.exe s25_bn_explain.py            # Shapley, attention, saliency (BN7, BN8)
```

`run_bignet.ps1` builds the token cache, pretrains on simulated calves, runs BIG-Net at the May,
April, April→June and transfer origins (10 × 5-fold), the new baselines, the ablations and the
data-efficiency runs (2 × 5-fold), then writes the tables. Every step is resumable. To force a
fresh run, delete the files in `outputs/bignet/cv` first; otherwise finished folds are skipped.
The folds are those of the comparison methods in `outputs/cv`, so every comparison is paired
animal by animal.

| Table | Content |
|---|---|
| BN1_main_{May,April,Apr2m} | accuracy of all methods (MAE, R²Δ, CRPS, coverage, AUROC) |
| BN2_tests_{...} | Diebold-Mariano (Holm) and TOST tests of BIG-Net against every method |
| BN3_ablation | ablations, May origin |
| BN4_transfer | trained on April→May, tested on May→June |
| BN5_data_efficiency | 20, 40, 60 and 78 training animals |
| BN6_representation | re-identification and BCS probe of the encoder |
| BN7_shapley, BN8_attention | explanations (one fold) |
| BN9_manuscript_stats, BN10_ablation_raw | shrinkage weights, raw-network accuracy, curve parameters |

## Data

98 growing cattle (50 female, 48 male) recorded on three visits about 30 days apart: scale weight,
body length, leg length, visual body condition score (1-5), and front, back, side and upper
photographs; birth date, birth weight, sex and breed fractions from farm records. Data collection
was permitted by the Department of Livestock Services, Bangladesh, and approved by the Ethical
Review Committee, Faculty of Biological Science and Technology, Jashore University of Science and
Technology (ERC/FBST/JUST/2025-210). June records are used only as forecast targets and June
photographs are never read by any model.

## Citation

F. Chowdhury, M.M. Siddique, S.M. Galib, M.N. Adnan, M.N.A. Sheikh, BIG-Net: a biology-informed multimodal network for individual cattle growth forecasting with calibrated uncertainty and a noise-ceiling benchmark (under review). Code and data: https://github.com/MoradSiddique/BIG-Net-cattle-growth. Companion repository (LGS-MV pipeline, comparison methods, raw workbooks): https://github.com/MoradSiddique/LGS-MV-cattle-growth.

## Licence

Code: MIT (see `LICENSE`). Data and derived outputs: shared for research and reproduction; please
cite the article.
