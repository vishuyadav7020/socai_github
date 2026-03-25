import torch

from models.autoencoder import Autoencoder
from models.lstm_model import LSTMDetector

from utils.encoder import encode_log
from utils.sequence import create_sequences
from config import ANOMALY_THRESHOLD


class HybridDetector:
    def __init__(self):
        self.ae = Autoencoder(input_dim=10, hidden_dim=8, latent_dim=2)
        self.ae.load_state_dict(torch.load("models/autoencoder.pth"))
        self.ae.eval()

        self.lstm = LSTMDetector(input_dim=10)
        self.lstm.load_state_dict(torch.load("models/lstm.pth"))
        self.lstm.eval()

        self.threshold_ae = ANOMALY_THRESHOLD

    def detect(self, logs):
        encoded = [encode_log(log) for log in logs]

        # 🔹 AE
        ae_scores = []
        for vec in encoded:
            x = torch.tensor([vec], dtype=torch.float32)

            with torch.no_grad():
                recon = self.ae(x)
                error = torch.mean((x - recon) ** 2).item()

            ae_scores.append(error)

        # 🔹 LSTM
        sequences, _ = create_sequences(encoded, seq_len=5)

        lstm_scores = []
        for seq in sequences:
            x = torch.tensor([seq], dtype=torch.float32)

            with torch.no_grad():
                score = self.lstm(x).item()

            lstm_scores.append(score)

        # 🔹 Hybrid decision
        results = []
        offset = len(encoded) - len(lstm_scores)

        for i in range(len(lstm_scores)):
            ae_score = ae_scores[i + offset]
            lstm_score = lstm_scores[i]

            ae_norm = min(ae_score / self.threshold_ae, 1.0)

            final_score = (0.6 * ae_norm) + (0.4 * lstm_score)

            if final_score > 0.8:
                label = "🚨 HIGH RISK"
            elif final_score > 0.6:
                label = "⚠️ MEDIUM RISK"
            elif final_score > 0.4:
                label = "⚠️ SUSPICIOUS"
            else:
                label = "✅ NORMAL"

            results.append({
                "log": logs[i + offset],
                "ae_score": round(ae_score, 4),
                "lstm_score": round(lstm_score, 4),
                "final_score": round(final_score, 4),
                "label": label
            })

        return results