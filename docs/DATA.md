# Dataset

The video dataset used to train the models is **not included in this repository**:

- Most clips are webcam recordings of real people signing, so faces are visible and identifiable.
- Some reference clips came from public YouTube and TikTok videos by Thai Sign Language educators. Those
  videos belong to their creators and are not ours to redistribute.

Derived files that still contain people's appearance or landmarks (`ml/output/features.npz`,
`ml/output/prepared/*.npz`, and the skeleton-overlay QA videos) are excluded for the same reason.

## Expected layout

The notebooks expect one folder per class under `ml/data/`, where the folder name is the class label:

```
ml/data/
├── ขอบคุณ/                 # "thank you"
│   ├── 1_WEBCAM <uuid>.mp4
│   └── ...
├── สวัสดี ท่ามือนี้ใช้กับเพื่อน/   # "hello" (to friends)
└── ...                      # 26 classes in total, see backend/models/class_mapping.json
```

## Recording your own data

1. Create `ml/data/<class name>/` for each sign you want to recognise.
2. Run `ml/notebooks/data_collection_tool.ipynb`. It opens your webcam, records clips with the SPACE key, saves them as
   `N_WEBCAM <uuid>.mp4`, and checks right away whether both hands were detected in enough frames.
3. Run `feature_extraction_pipeline.ipynb` → `data_preparation_pipeline.ipynb` →
   `model_training_evaluation.ipynb`, then copy the exported files from `ml/output/models/` and
   `ml/output/prepared/class_mapping.json` into `backend/models/`.

Roughly 25–35 clips per class from several signers worked well in this project. Accuracy grew mainly with
the amount of data.

If you record other people, get their consent first, and don't publish their videos without it.

## Trained weights

The model files in `backend/models/` were trained on the dataset described above. They contain only learned
parameters and a feature scaler, not video or images. They are provided for demonstration and research.
