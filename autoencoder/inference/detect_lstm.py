# inference/detect_lstm.py

import torch
from models.lstm_model import LSTMDetector
from utils.encoder import encode_log

def load_model():
    model = LSTMDetector(input_dim=6)
    model.load_state_dict(torch.load("models/lstm.pth"))
    model.eval()
    return model

def detect_sequence(log_sequence):
    model = load_model()

    encoded = [encode_log(log) for log in log_sequence]
    tensor = torch.tensor([encoded], dtype=torch.float32)

    with torch.no_grad():
        score = model(tensor)

    if score.item() > 0.5:
        return "⚠️ Suspicious Sequence", score.item()
    else:
        return "✅ Normal Sequence", score.item()