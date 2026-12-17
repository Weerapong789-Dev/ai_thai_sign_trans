# ML pipeline (training)

Offline notebooks that build the dataset, extract keypoints, and train the model the backend serves.
Run them in order from `ml/notebooks/`. The notebooks use paths relative to `ml/notebooks/` (`../data`,
`../output`), i.e. the `data/` and `output/` folders next to it; the table below shows them relative to `ml/`.

| # | Notebook | Input → Output |
|---|---|---|
| 1 | `data_collection_tool.ipynb` | webcam → `data/<class>/N_WEBCAM <uuid>.mp4` (with an automatic quality check) |
| 2 | `feature_extraction_pipeline.ipynb` | `data/` → `output/features.npz`, `label_map.json`, `outlier_report.csv`, QA overlay videos |
| 3 | `data_preparation_pipeline.ipynb` | `features.npz` → `output/prepared/` (splits, K-fold indices, scaler, `class_mapping.json`) |
| 4 | `model_training_evaluation.ipynb` | → `output/models/` (1D-CNN + LightGBM, 5-fold CV results) |
| 5 | `webcam_inference.ipynb` | local real-time demo with an OpenCV window (optional) |

`output/models_archive/` keeps an earlier model snapshot (162 clips, 44% accuracy) for comparison.

**Known data quirk:** the webcam clips recorded before the fix in `data_collection_tool.ipynb` are stamped as
1 fps (the macOS camera reported 1 fps), although they were captured at roughly 15 fps. Training is unaffected,
because every clip is resampled to a fixed number of frames, but the `fps` and `duration_sec` columns of
`output/outlier_report.csv` are wrong for those clips, and the files play back too slowly.

## Setup

```bash
# from the repo root
python3.10 -m venv .venv
./.venv/bin/pip install -r ml/requirements.txt
./.venv/bin/jupyter lab ml/notebooks
```

Use a separate environment from `backend/`, because `opencv-python` and `opencv-python-headless` conflict.

## Ship a new model to the backend

```bash
cp ml/output/models/final_cnn_model.pth ml/output/models/final_cnn_scaler.pkl backend/models/
cp ml/output/prepared/class_mapping.json backend/models/
cd backend && ./.venv/bin/pytest          # the API test checks the class count; update it if you change classes
```

Then rebuild the backend image (`docker compose up --build`).

The raw videos in `data/` and the derived features aren't in the repository. See `../docs/DATA.md`.
