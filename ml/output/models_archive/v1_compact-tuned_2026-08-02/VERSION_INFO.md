# Model Version: v1 (compact-tuned baseline)

- **Date:** 2026-08-02
- **Data:** 162 clips, 26 classes (5-9 clips/class), from `output/features.npz`
- **Feature set:** `"compact"` (264 features/frame) — hand position (x,y,z, no visibility) + hand velocity
  (left+right hands only) + hand-to-face distance (6) + hand-to-hand distance (2) + hand angle sin/cos (4)
- **Architecture:**
  - **1D-CNN** (best model): 2× [Conv1d → BatchNorm → ReLU → (MaxPool) → Dropout], channels 48/96,
    kernel_size=3, dropout_conv=0.2, dropout_fc=0.3, Global Average Pooling → Linear
  - **LightGBM**: statistical features (mean/std/min/max/median over time) of the same 264-dim feature set

## Results (Stratified 5-Fold CV, out-of-fold predictions)

| Model | Accuracy | F1-macro | F1-weighted |
|---|---|---|---|
| **1D-CNN** | **44.4% ± 12.3%** | 35.1% ± 12.3% | 37.6% ± 12.8% |
| LightGBM | 30.2% ± 8.0% | 21.1% ± 8.6% | 23.9% ± 9.9% |

## How this version was reached

Starting point (very first baseline): plain 2-layer CNN on unengineered 572-feature set → 25.3% accuracy.
Improvements applied in order, each measured via the same 5-fold CV:
1. Feature engineering (hand-to-face/hand-to-hand distance, velocity, hand angle) → marginal gains
2. Tried CNN+Attention, CNN+BiLSTM — neither beat the plain CNN on this dataset size
3. **Compact feature set** (264 instead of 1013 features — dropped raw pose/face landmarks, kept only
   hands + relational features) → 37.5%
4. **Hyperparameter tuning** (lower dropout, larger channel counts, found via a 15-config sweep) → 44.4%

## Known limitations

- Not accurate enough for real/production use — wrong more than half the time, and live webcam accuracy
  is expected to be lower still than this CV number (measured on clean, pre-segmented clips).
- High variance across folds (±12.3%) reflects how little data each fold sees.
- The main lever left to meaningfully improve this is **more recordings per class**, not further
  architecture/hyperparameter tweaks.

## Files in this snapshot

- `final_lgbm_model.pkl` — trained LightGBM model (joblib)
- `final_cnn_model.pth` — trained CNN state_dict + `model_config` + `feature_set` + `t_frames` (torch)
- `final_cnn_scaler.pkl` — StandardScaler fit for the CNN's compact features (joblib)
- `class_mapping.json` — class id ↔ Thai class name mapping
- `model_comparison.csv`, `results_summary.json` — full per-fold metrics
- `model_training_evaluation.ipynb` — exact notebook (code + config) that produced this version
