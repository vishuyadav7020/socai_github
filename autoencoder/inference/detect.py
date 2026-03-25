# inference/detect.py

import torch

from models.autoencoder import Autoencoder
from utils.encoder import encode_log
from utils.anomaly import compute_anomaly
import config

def load_model():
    model = Autoencoder(config.INPUT_DIM, config.HIDDEN_DIM, config.LATENT_DIM)
    model.load_state_dict(torch.load(config.MODEL_PATH))
    model.eval()
    return model

def detect(log):
    model = load_model()

    encoded = torch.tensor([encode_log(log)], dtype=torch.float32)

    score = compute_anomaly(model, encoded)

    if score.item() > config.ANOMALY_THRESHOLD:
        return "⚠️ Anomaly", score.item()
    else:
        return "✅ Normal", score.item()