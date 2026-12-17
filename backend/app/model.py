"""Model definition and one-time loading of the trained artifacts (CNN checkpoint, scaler, class mapping)."""

import json

import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class SignLanguageCNN(nn.Module):
    """1D-CNN over time: 2 conv blocks + global average pooling + linear classifier.

    Must match the architecture in ml/notebooks/model_training_evaluation.ipynb exactly. The defaults here
    are only fallbacks: the real hyperparameters come from checkpoint["model_config"] in ModelArtifacts.
    """

    def __init__(self, in_channels, n_classes, conv1_channels=48, conv2_channels=96,
                 kernel_size=3, dropout_conv=0.2, dropout_fc=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, conv1_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(conv1_channels)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.drop1 = nn.Dropout(dropout_conv)

        self.conv2 = nn.Conv1d(conv1_channels, conv2_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(conv2_channels)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.drop2 = nn.Dropout(dropout_fc)

        self.fc = nn.Linear(conv2_channels, n_classes)

    def forward(self, x):
        x = self.drop1(self.pool1(F.relu(self.bn1(self.conv1(x)))))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.drop2(self.global_pool(x).squeeze(-1))
        return self.fc(x)


class ModelArtifacts:
    """Loads the checkpoint, scaler and class mapping once at process start.

    The objects are only read after initialisation, so all WebSocket sessions can share them safely.
    """

    def __init__(self):
        for p in (config.CLASS_MAPPING_PATH, config.CNN_MODEL_PATH, config.SCALER_PATH):
            if not p.exists():
                raise FileNotFoundError(
                    f"Model file not found: {p}. Copy final_cnn_model.pth and final_cnn_scaler.pkl from "
                    f"ml/output/models/, and class_mapping.json from ml/output/prepared/, into backend/models/."
                )

        with open(config.CLASS_MAPPING_PATH, "r", encoding="utf-8") as f:
            class_mapping = json.load(f)
        self.label_map = {int(k): v for k, v in class_mapping["id_to_class"].items()}
        self.n_classes = class_mapping["n_classes"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # weights_only=True: the checkpoint holds only tensors and plain values, so no arbitrary pickle code runs.
        checkpoint = torch.load(config.CNN_MODEL_PATH, map_location=self.device, weights_only=True)
        if checkpoint.get("n_classes", self.n_classes) != self.n_classes:
            raise ValueError(
                f"Checkpoint was trained for {checkpoint['n_classes']} classes but class_mapping.json has "
                f"{self.n_classes}. Copy both files from the same training run."
            )
        self.total_features = checkpoint["in_channels"]
        self.t_frames = checkpoint["t_frames"]
        self.feature_set = checkpoint.get("feature_set", "compact")
        model_config = checkpoint.get("model_config", {})

        self.model = SignLanguageCNN(self.total_features, self.n_classes, **model_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # The scaler is a scikit-learn StandardScaler saved with joblib (pickle): only load trusted files.
        self.scaler = joblib.load(config.SCALER_PATH)


artifacts = ModelArtifacts()
