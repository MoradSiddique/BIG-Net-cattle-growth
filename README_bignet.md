# BIG-Net (proposed study 2): biology-informed AI network for cattle growth forecasting

Implements `Proposed Methodoloy/BIG-Net_study_methodology.pdf` on the 98-animal dataset.
Reuses the LGS-MV pipeline in `Code/code` for data, folds (same seeds, so identical animal-level
splits), predictive summaries, metrics and the DM / TOST / bootstrap code. LGS-MV results in
`outputs/cv` are read, never written. Everything BIG-Net writes goes to `outputs/bignet/`.

## Run (from `Code\bignet`)
```
powershell -ExecutionPolicy Bypass -File run_bignet.ps1
```
Every step is resumable (per-fold partial files, cached encoders and pretrained models).

| Script | What it does | Outputs |
|---|---|---|
| `s20_bn_tokens.py` | Masked, background-removed crops of all visit-1/2 photos (June photos never read); frozen DINOv2 ViT-S/14 blocks 0-7; 1 clean + 4 augmented copies | `tokens/` |
| `s22_bn_pretrain.py` | Simulation pretraining on 100,000 synthetic animals for each model configuration | `sim/` |
| `s21_bn_cv.py` | Per fold: SSL encoder (LoRA) on training animals, 5-member ensemble fine-tuning, conformal predictive distribution; origins May, April, Apr2m, Transfer; ablations; data efficiency | `cv/`, `encoders/`, `logs/encoder_checks.csv` |
| `s23_bn_baselines.py` | New baselines: LSTM, GRU, M7 MobileNet fusion, TabPFN v2 (if installed) | `cv/` |
| `s24_bn_evaluate.py` | Tables BN1-BN6 (metrics, DM/TOST/Holm, ablations, transfer, data efficiency, representation checks) | `tables/` |
| `s25_bn_explain.py` | Shapley values of input groups, record-view attention, patch saliency maps | `tables/BN7*, BN8*`, `figures/` |

Modules: `bn_common` (paths/constants), `bn_encoder` (LoRA encoder + SSL losses + checks),
`bn_model` (transformer + growth head + losses), `bn_data` (real and simulated batches),
`bn_train` (pretraining, ensemble, conformal), `bn_baselines`.

## Design as built, and where it departs from the figure (to disclose in the paper)
1. **LoRA placement.** Rank-8 LoRA on q/k/v and output projections of the last 4 of 12 ViT
   blocks (73,728 parameters, 0.33 % of ViT-S) instead of all blocks (~1 %): blocks 0-7 are frozen
   and cached, which makes 50 per-fold SSL fits feasible on a 4-core laptop CPU (~3 min per fold).
   SSL training also drops 160 of 256 patch tokens per photo (FLIP-style); inference uses all.
2. **Growth curve.** 88 of 98 calves grew faster from April to May than from birth to April
   (convex early growth), which the plain Brody curve through birth weight cannot represent
   (its growth rate only falls with age). The head therefore uses Brody growth in physiological
   time, `u(a) = 365 (a/365)^gamma`, `gamma` in [1, 4] per animal; `gamma = 1` is the design's
   curve. It still passes through birth weight and is monotone; the ODE residual becomes
   `dW/da - k u'(a) (A - W)`. The plain curve is the ablation **BIG-Net -warp**.
3. **Anchoring.** Forecasts after the last input visit are the last scale weight plus the curve's
   increment (the curve supplies growth, the scale supplies the level), and the ordinal BCS head is
   anchored at the last observed score. Without anchoring, the curve's misfit at the last weighing
   enters ADG directly (one-fold test: MAE ADG 0.22 vs 0.13 kg/d).
4. **ODE residual** uses the closed-form derivative of the curve at random collocation ages
   (identical value to autograd, without double back-propagation).
5. **Conformal intervals.** The 5 ensemble members are trained on the 5 inner folds of the
   training animals, so each training animal has one out-of-bag forecast; the OOB standardised
   residuals form a conformal predictive distribution (CV+ style) for test animals.
6. **Simulated visual tokens** are a fixed random projection of simulated state (weight, BCS,
   length) plus noise; the real z_state projection is re-initialised before fine-tuning.
7. **Simulation priors** are broad ranges (mature weight 170-400 kg by breed, Brody k
   LogNormal(log 0.0015, 0.6) per day, 2-4 % weighing CV, OU growth deviations). They are not
   fitted to this herd. The author should check them against the cited Local x Friesian literature.
8. **TabPFN v2** runs only if the `tabpfn` package and its weights are installed (needs internet once).
9. **Out-of-bag shrinkage (added after the repeat-0 check).** The ensemble's forecast increment is
   shrunk toward the training-mean gain, `W = W_last + lam (W_model - W_last) + (1 - lam) mean_ADG x days`,
   with `lam` in [0, 1] fitted by least squares on the out-of-bag forecasts of the training animals
   (same for BCS change). Conformal residuals are taken after shrinkage. `lam` is saved per fold
   (`lam`, `lam_bcs` columns) and is itself a result: it measures how much individual signal the
   model carries beyond the herd mean (repeat-0 check: lam 0.05-0.16).
10. **Disclosure.** Points 3 and 9, and the BCS head (population change by horizon + bounded
    per-animal deviation), were added after inspecting repeat-0 CV results (5 folds). Before
    them BIG-Net was ~10 % worse than mean gain on ADG and biased on BCS. No other tuning was done;
    all other settings were fixed before any real-data run. Report this as LGS-MV's v1 -> v2 revision is reported.
